"""Phase 2b: diffusion residual nowcast — probabilistic cloud FORMATION.

Why: a deterministic model (SimVP) predicts the conditional MEAN, so a cloud
that "starts from a dot" gets smeared into faint haze — formation is exactly
the regime where the future is a distribution, not a value. Following the
DiffCast recipe, we keep the deterministic backbone for what it is good at
(advection, persistence structure) and train a conditional DDPM on its
RESIDUAL: r = truth - backbone. Sampling K residuals gives K plausible
futures; convective initiation shows up as members where the dot grows.
P(formation) = fraction of members crossing a cloudiness threshold.

Conditioning: the 4 input cloud-index frames + the backbone's 8-frame
forecast (surrounding cloud pattern and its motion — the "wind influence"
is implicit in those fields; NWP CAPE/winds can be appended later).

Usage:
    python diffusion_nowcast.py --train --epochs 8
    python diffusion_nowcast.py --evaluate --members 8
    python diffusion_nowcast.py --evaluate --members 8 --initiation-only
Checkpoint: models/diffusion_residual.pt   Metrics: results/diffusion_eval.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from ddp_utils import (all_reduce_sum, ddp_cleanup, ddp_setup, is_main, unwrap,
                       wrap_ddp)
from deep_nowcast import IN_FRAMES, OUT_FRAMES, SimVPLite, datasets, model_path
from nowcast_optical_flow import STEP_MIN, site_mean

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
COV_CSV = PROJECT_DIR / "data" / "weather_covariates.csv"
COV_DIM = 18  # GEOGRAPHY.md §2 feature vector (fetch_weather_covariates.FEATURES)


def ckpt_path(use_cov: bool) -> Path:
    name = "diffusion_residual_cov.pt" if use_cov else "diffusion_residual.pt"
    return PROJECT_DIR / "models" / name


class CovariateLookup:
    """Window start time -> normalized GEOGRAPHY.md feature vector."""

    def __init__(self):
        df = pd.read_csv(COV_CSV, parse_dates=["time_utc"])
        self.cols = [c for c in df.columns if c != "time_utc"]
        assert len(self.cols) == COV_DIM, f"expected {COV_DIM}, got {len(self.cols)}"
        self.table = df.set_index("time_utc").sort_index()

    def at(self, t: pd.Timestamp) -> np.ndarray:
        i = self.table.index.get_indexer([t], method="nearest")[0]
        return self.table.iloc[i].values.astype(np.float32)


class CovSeq(Dataset):
    """Wraps deep_nowcast's CloudSeq, adding the covariate vector at t0."""

    def __init__(self, base, lookup: CovariateLookup):
        self.base = base
        self.lookup = lookup

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        row = self.base.df.iloc[self.base.starts[i] + IN_FRAMES - 1]
        cov = torch.from_numpy(self.lookup.at(row.time_utc))
        return x, y, cov

T_STEPS = 200          # diffusion timesteps (training)
DDIM_STEPS = 25        # sampling steps
RES_SCALE = 0.2        # residuals are divided by this before diffusion
COND_CH = IN_FRAMES + OUT_FRAMES   # 4 inputs + 8 backbone frames


def beta_schedule() -> torch.Tensor:
    return torch.linspace(1e-4, 0.02, T_STEPS)


class TimeEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        ang = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([ang.sin(), ang.cos()], dim=1))


class Block(nn.Module):
    def __init__(self, cin, cout, emb_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, cout)
        self.norm2 = nn.GroupNorm(8, cout)
        self.emb = nn.Linear(emb_dim, cout * 2)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = nn.functional.silu(self.norm1(self.conv1(x)))
        scale, shift = self.emb(emb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(self.conv2(h)) * (1 + scale) + shift
        return nn.functional.silu(h) + self.skip(x)


class Denoiser(nn.Module):
    """Small conditional U-Net: predicts the noise in the noisy residual."""

    def __init__(self, base=48, emb_dim=128, use_cov=False):
        super().__init__()
        self.temb = TimeEmbed(emb_dim)
        # weather/geography conditioning (GEOGRAPHY.md §2): the covariate
        # vector joins the timestep embedding, so FiLM in every block sees it
        self.cov_mlp = (nn.Sequential(nn.Linear(COV_DIM, emb_dim * 2), nn.SiLU(),
                                      nn.Linear(emb_dim * 2, emb_dim))
                        if use_cov else None)
        cin = OUT_FRAMES + COND_CH
        self.in_conv = nn.Conv2d(cin, base, 3, padding=1)
        self.d1 = Block(base, base, emb_dim)
        self.down1 = nn.Conv2d(base, base * 2, 3, 2, 1)       # 128 -> 64
        self.d2 = Block(base * 2, base * 2, emb_dim)
        self.down2 = nn.Conv2d(base * 2, base * 4, 3, 2, 1)   # 64 -> 32
        self.mid = Block(base * 4, base * 4, emb_dim)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.u2 = Block(base * 4, base * 2, emb_dim)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.u1 = Block(base * 2, base, emb_dim)
        self.out = nn.Conv2d(base, OUT_FRAMES, 1)

    def forward(self, noisy_res, cond, t, cov=None):
        emb = self.temb(t)
        if self.cov_mlp is not None:
            emb = emb + self.cov_mlp(cov)
        x = self.in_conv(torch.cat([noisy_res, cond], dim=1))
        h1 = self.d1(x, emb)
        h2 = self.d2(self.down1(h1), emb)
        m = self.mid(self.down2(h2), emb)
        u2 = self.u2(torch.cat([self.up2(m), h2], dim=1), emb)
        u1 = self.u1(torch.cat([self.up1(u2), h1], dim=1), emb)
        return self.out(u1)


def load_backbone(dev: str) -> SimVPLite:
    bb = SimVPLite().to(dev)
    bb.load_state_dict(torch.load(model_path("mse"), map_location=dev))
    bb.eval()
    return bb


def train(epochs: int, batch: int, lr: float, use_cov: bool = False) -> None:
    rank, local_rank, world_size, dev, is_dist = ddp_setup()
    tr, _ = datasets()
    if use_cov:
        tr = CovSeq(tr, CovariateLookup())
    sampler = DistributedSampler(tr, shuffle=True) if is_dist else None
    dl = DataLoader(tr, batch_size=batch, shuffle=(sampler is None),
                    sampler=sampler, num_workers=0)
    backbone = load_backbone(dev)  # frozen, eval — no DDP wrap needed
    net = Denoiser(use_cov=use_cov).to(dev)
    net = wrap_ddp(net, local_rank, is_dist)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)

    betas = beta_schedule().to(dev)
    alphas_cum = torch.cumprod(1 - betas, dim=0)

    ckpt = ckpt_path(use_cov)
    if is_main(rank):
        print(f"train windows {len(tr)}, {world_size} GPU(s), device {dev}, "
              f"covariates {use_cov}, denoiser params "
              f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M")
        ckpt.parent.mkdir(exist_ok=True)
    for ep in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        total, nseen = 0.0, 0
        for item in dl:
            x, y = item[0].to(dev), item[1].to(dev)
            cov = item[2].to(dev) if use_cov else None
            with torch.no_grad():
                pred = backbone(x)
            res = ((y - pred) / RES_SCALE).clamp(-3, 3)
            cond = torch.cat([x, pred], dim=1)

            t = torch.randint(0, T_STEPS, (len(x),), device=dev)
            noise = torch.randn_like(res)
            ac = alphas_cum[t][:, None, None, None]
            noisy = ac.sqrt() * res + (1 - ac).sqrt() * noise

            opt.zero_grad()
            loss = nn.functional.mse_loss(net(noisy, cond, t, cov), noise)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            nseen += len(x)
        total, nseen = all_reduce_sum(dev, total, nseen)
        if is_main(rank):
            print(f"epoch {ep}/{epochs}  noise-pred MSE {total / nseen:.5f}")
            torch.save(unwrap(net).state_dict(), ckpt)
    if is_main(rank):
        print(f"saved {ckpt}")
    ddp_cleanup(is_dist)


@torch.no_grad()
def sample_members(net, backbone, x, members: int, dev: str,
                   cov=None) -> torch.Tensor:
    """Return (members, OUT_FRAMES, H, W) plausible futures for one window."""
    pred = backbone(x[None].to(dev))
    cond = torch.cat([x[None].to(dev), pred], dim=1).repeat(members, 1, 1, 1)
    if cov is not None:
        cov = cov[None].to(dev).repeat(members, 1)

    betas = beta_schedule().to(dev)
    alphas_cum = torch.cumprod(1 - betas, dim=0)
    times = torch.linspace(T_STEPS - 1, 0, DDIM_STEPS, device=dev).long()

    r = torch.randn(members, OUT_FRAMES, *x.shape[-2:], device=dev)
    for i, t in enumerate(times):
        ac = alphas_cum[t]
        eps = net(r, cond, t.repeat(members), cov)
        r0 = ((r - (1 - ac).sqrt() * eps) / ac.sqrt()).clamp(-3, 3)
        if i + 1 < len(times):
            ac_next = alphas_cum[times[i + 1]]
            r = ac_next.sqrt() * r0 + (1 - ac_next).sqrt() * eps  # DDIM eta=0
        else:
            r = r0
    return (pred + r * RES_SCALE).clamp(0, 1)


def evaluate(members: int, max_windows: int, initiation_only: bool,
             use_cov: bool = False) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, va = datasets()
    lookup = CovariateLookup() if use_cov else None
    if use_cov:
        va = CovSeq(va, lookup)
    backbone = load_backbone(dev)
    net = Denoiser(use_cov=use_cov).to(dev)
    net.load_state_dict(torch.load(ckpt_path(use_cov), map_location=dev))
    net.eval()

    picks = range(len(va))
    err_ens = np.zeros(OUT_FRAMES)
    err_det = np.zeros(OUT_FRAMES)
    spread = np.zeros(OUT_FRAMES)
    formation_hits = formation_events = 0
    det_formation_hits = 0
    n = 0
    for i in picks:
        item = va[i]
        x, y = item[0], item[1]
        cov = item[2] if use_cov else None
        in_site = max(site_mean(f.numpy()) for f in x)
        out_site = [site_mean(f.numpy()) for f in y]
        # "formation": mostly-clear site turns significantly cloudy within 2 h.
        # Thresholds are monsoon-friendly (fully-clear inputs barely exist in
        # late June); growth of +0.2 from a <0.15 base is a genuine initiation.
        is_formation = in_site < 0.15 and max(out_site) > in_site + 0.20
        if initiation_only and not is_formation:
            continue
        ens = sample_members(net, backbone, x, members, dev, cov).cpu().numpy()
        with torch.no_grad():
            det = backbone(x[None].to(dev))[0].cpu().numpy()
        ens_site = np.array([[site_mean(m[k]) for k in range(OUT_FRAMES)] for m in ens])
        for k in range(OUT_FRAMES):
            err_ens[k] += abs(ens_site[:, k].mean() - out_site[k])
            err_det[k] += abs(site_mean(det[k]) - out_site[k])
            spread[k] += ens_site[:, k].std()
        if is_formation:
            formation_events += 1
            if (ens_site.max(axis=1) > 0.25).mean() >= 0.25:  # >=25% of members grow the cloud
                formation_hits += 1
            if max(site_mean(det[k]) for k in range(OUT_FRAMES)) > 0.25:
                det_formation_hits += 1
        n += 1
        if n >= max_windows:
            break
    if n == 0:
        raise SystemExit("no qualifying windows (try without --initiation-only)")

    result = {
        "windows": n,
        "members": members,
        "covariates": use_cov,
        "formation_events_in_sample": formation_events,
        "formation_detected_by_ensemble": formation_hits,
        "formation_detected_by_deterministic": det_formation_hits,
        "leads_min": [(k + 1) * STEP_MIN for k in range(OUT_FRAMES)],
        "MAE_ensemble_mean": [round(float(e / n), 4) for e in err_ens],
        "MAE_deterministic": [round(float(e / n), 4) for e in err_det],
        "ensemble_spread": [round(float(s / n), 4) for s in spread],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    tag = ("_cov" if use_cov else "") + ("_initiation" if initiation_only else "")
    (RESULTS_DIR / f"diffusion_eval{tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--max-windows", type=int, default=120)
    ap.add_argument("--initiation-only", action="store_true",
                    help="score only clear->cloudy formation windows")
    ap.add_argument("--covariates", action="store_true",
                    help="condition on the GEOGRAPHY.md weather vector")
    args = ap.parse_args()

    if args.train:
        train(args.epochs, args.batch, args.lr, args.covariates)
    if args.evaluate:
        evaluate(args.members, args.max_windows, args.initiation_only,
                 args.covariates)
    if not (args.train or args.evaluate):
        print("nothing to do: pass --train and/or --evaluate")


if __name__ == "__main__":
    main()
