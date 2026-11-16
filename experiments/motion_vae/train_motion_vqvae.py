"""Motion VQ-VAE. A finer discrete code, kept separate from the continuous VAEs.

v1 is motion_vae.pt. v2 is the band-group continuous model. This file is
motion_vqvae.pt. Bands are still grouped, and flow identity is still required.
The latent is 64x64 instead of 32x32, then snapped to a codebook so cold edges
are not averaged away.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cloud_latent_dit.archive import load_manifest
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Normalization, atomic_json
from cloud_latent_dit.learning_data import RepresentationData, frozen_cases, make_reader, tensor_example
from train_motion_vae import cached_case
from train_motion_vae_v2 import SpectralStem

VERSION = "vqvae-v1"


class Quantizer(nn.Module):
    def __init__(self, codes=512, dim=32, decay=0.99):
        super().__init__()
        embedding = torch.empty(codes, dim)
        embedding.uniform_(-1 / codes, 1 / codes)
        self.register_buffer("embedding", embedding)
        self.register_buffer("cluster", torch.zeros(codes))
        self.register_buffer("average", embedding.clone())
        self.decay = decay

    def forward(self, z):
        batch, dim, height, width = z.shape
        flat = F.normalize(z.permute(0, 2, 3, 1).reshape(-1, dim), dim=1)
        embed = F.normalize(self.embedding, dim=1)
        index = (flat @ embed.t()).argmax(1)
        chosen = self.embedding[index]
        if self.training:
            one = F.one_hot(index, self.embedding.shape[0]).float()
            count = one.sum(0)
            summed = one.t() @ flat.detach()
            self.cluster.mul_(self.decay).add_(count, alpha=1 - self.decay)
            self.average.mul_(self.decay).add_(summed, alpha=1 - self.decay)
            alive = self.cluster > 1e-3
            updated = self.embedding.clone()
            updated[alive] = self.average[alive] / self.cluster[alive].unsqueeze(1)
            dead = ~alive
            if dead.any():
                pick = flat.detach()[torch.randint(0, flat.shape[0], (int(dead.sum()),), device=flat.device)]
                updated[dead] = pick
                self.cluster[dead] = 1
                self.average[dead] = pick
            self.embedding.copy_(updated)
        quant = chosen.view(batch, height, width, dim).permute(0, 3, 1, 2)
        straight = z + (quant - z).detach()
        commit = F.mse_loss(z, quant.detach())
        used = int(torch.unique(index).numel())
        return straight, commit, used


class MotionVQVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.version = VERSION
        self.window = SpectralStem(5, 16)
        self.vapour = SpectralStem(3, 16)
        self.fuse = nn.Conv2d(32, 32, 1)
        self.down = nn.Sequential(nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.SiLU(), nn.Conv2d(32, 32, 1))
        self.quantizer = Quantizer()
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 3, 1),
        )

    def residual(self, kelvin, valid, background, scale):
        return (torch.where(valid, kelvin, background) - background) / scale

    def encode(self, kelvin, valid, background, confidence, scale):
        res = self.residual(kelvin, valid, background, scale)
        window = torch.cat([res[:, :2], valid[:, :2].float(), confidence], 1)
        vapour = torch.cat([res[:, 2:3], valid[:, 2:3].float(), confidence], 1)
        fused = self.fuse(torch.cat([self.window(window), self.vapour(vapour)], 1))
        z = self.down(fused)
        quant, commit, used = self.quantizer(z)
        self._commit = commit
        self._used = used
        return quant

    def decode(self, code, background, scale):
        return background + scale * self.decoder(code)


def relative(a, b, mask):
    weight = mask.float()
    return ((a - b).abs() * weight).sum() / (a.abs() * weight).sum().clamp_min(1e-6)


def loss_for(model, batch, scale):
    code = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], scale)
    recon = model.decode(code, batch["background"], scale)
    observed = batch["valid"].bool() & torch.isfinite(batch["kelvin"])
    if not observed.any():
        return None
    err = (recon - batch["kelvin"]).abs() / scale
    cold = observed[:, :1] & (batch["kelvin"][:, :1] < 245)
    weights = torch.ones_like(err)
    weights[:, :1] = torch.where(cold, 4.0, 1.0)
    rec = (err * weights)[observed].mean()
    edge = (recon - batch["kelvin"]).diff(dim=-1).abs()
    edge = edge[observed[..., 1:]].mean() / scale.mean() if observed[..., 1:].any() else rec * 0
    conf = F.avg_pool2d(batch["pair_confidence"], 2) > 0.8
    aligned = model.encode(batch["aligned"], batch["aligned_valid"], batch["background"], batch["confidence"], scale)
    near = relative(code, aligned, conf) if conf.any() else code.sum() * 0
    scrambled = torch.roll(batch["kelvin"], 32, -1)
    scrambled_valid = torch.roll(batch["valid"], 32, -1)
    far_code = model.encode(scrambled, scrambled_valid, batch["background"], batch["confidence"], scale)
    far = relative(code, far_code, torch.ones_like(conf, dtype=torch.bool))
    total = rec + 0.3 * edge + near + F.relu(0.35 - far) + model._commit
    return total, near.detach(), far.detach()


def evaluate(model, data, scale, device, count=12):
    model.eval()
    near, far, cold = [], [], []
    with torch.no_grad():
        for index in range(min(count, len(data))):
            batch = tensor_example(data[index], device)
            code = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], scale)
            recon = model.decode(code, batch["background"], scale)
            conf = F.avg_pool2d(batch["pair_confidence"], 2) > 0.8
            if conf.any():
                other = model.encode(batch["aligned"], batch["aligned_valid"], batch["background"], batch["confidence"], scale)
                near.append(float(relative(code, other, conf)))
            scrambled = torch.roll(batch["kelvin"], 32, -1)
            far_code = model.encode(scrambled, torch.roll(batch["valid"], 32, -1), batch["background"], batch["confidence"], scale)
            far.append(float(relative(code, far_code, torch.ones_like(conf, dtype=torch.bool))))
            mask = batch["valid"][:, 0] & (batch["kelvin"][:, 0] < 245)
            if mask.any():
                cold.append(float((recon[:, 0] - batch["kelvin"][:, 0]).abs()[mask].mean()))
    model.train()
    return {
        "flow_aligned_latent_distance": None if not near else round(float(np.mean(near)), 3),
        "scrambled_latent_distance": round(float(np.mean(far)), 3),
        "cold_pixel_mae_k": None if not cold else round(float(np.mean(cold)), 2),
    }


def save_curve(points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
    ax.plot([p[0] for p in points], [p[1] for p in points], color="#6b3fa0", lw=2, marker="o", ms=3)
    ax.set_xlim(0, 400)
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Training loss")
    ax.set_title("Motion VQ-VAE loss, live")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary)
    plt.close(fig)
    temporary.replace(path)


def main():
    cfg = Config.load(ROOT / "configs" / "regional_latent_dit.json")
    run = Path(cfg.run_root) / "regional_training"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = Normalization(**json.loads((run / "normalization.json").read_text()))
    scale = torch.tensor(stats.scale, device=device).view(1, 3, 1, 1)
    manifest = load_manifest(Path(cfg.run_root) / "regional" / "manifest.json")
    reader = make_reader(manifest, cfg, {"train", "validation"})
    train_cases = [c for c in frozen_cases(manifest, cfg, run, "train", 1024, reader) if cached_case(reader.cache, cfg, stats, manifest.sha256, c)]
    val_cases = [c for c in frozen_cases(manifest, cfg, run, "validation", 64, reader, cfg.seed + 1) if cached_case(reader.cache, cfg, stats, manifest.sha256, c)]
    train = RepresentationData(train_cases, reader, cfg, stats)
    train.refresh = False
    val = RepresentationData(val_cases, reader, cfg, stats)
    model = MotionVQVAE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cap, position, points = 400, 0, []
    start = time.perf_counter()
    curve = run / "motion_vqvae_loss_curve.png"
    print(json.dumps({"event": "vqvae_start", "version": VERSION, "parameters": sum(p.numel() for p in model.parameters()), "codes": 512, "latent": "64x64", "ready_train": len(train_cases)}), flush=True)
    best = float("inf")
    for update in range(1, cap + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        total = 0
        for _ in range(8):
            batch = tensor_example(train[position % len(train)], device)
            position += 1
            out = loss_for(model, batch, scale)
            if out is None or not torch.isfinite(out[0]):
                continue
            (out[0] / 8).backward()
            total += float(out[0].detach())
        opt.step()
        row = {"phase": "motion_vqvae", "version": VERSION, "updates": update, "cap": cap, "loss": round(total / 8, 4), "seconds": round(time.perf_counter() - start, 1), "codes_used": model._used}
        if update % 100 == 0 or update == cap:
            row.update(evaluate(model, val, scale, device))
            score = row["cold_pixel_mae_k"] if row["cold_pixel_mae_k"] is not None else 99
            if score < best:
                best = score
                torch.save({"version": VERSION, "model": model.state_dict(), "update": update, "metrics": row}, run / "motion_vqvae_best.pt")
        points.append((update, row["loss"]))
        atomic_json(run / "status_motion_vqvae.json", row)
        try:
            save_curve(points, curve)
        except OSError:
            pass
        print(json.dumps(row), flush=True)
    torch.save({"version": VERSION, "model": model.state_dict(), "update": cap}, run / "motion_vqvae.pt")
    print(json.dumps({"vqvae_finished": True, "best_cold_pixel_mae_k": best, "saved": str(run / "motion_vqvae_best.pt")}), flush=True)


if __name__ == "__main__":
    main()
