"""Small cloud VAE whose code keeps identity through optical-flow warp.

Temperature is the scalar being reconstructed. Flow is not stacked in as
anonymous channels. The training target is the check the current encoder
failed: the latent of a flow-aligned earlier view stays near the current
latent, and a scrambled shift stays farther away.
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
from cloud_latent_dit.checkpoint import source_hash
from cloud_latent_dit.contracts import digest
from cloud_latent_dit.learning_data import LEGACY_REPRESENTATION_HASHES, RepresentationData, frozen_cases, make_reader, tensor_example


class MotionVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(7, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(96, 8, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(8, 96, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(96, 64, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
            nn.Conv2d(32, 3, 1),
        )

    def residual(self, kelvin, valid, background, scale):
        observed = torch.where(valid, kelvin, background)
        return (observed - background) / scale

    def encode(self, kelvin, valid, background, confidence, scale):
        x = torch.cat([self.residual(kelvin, valid, background, scale), valid.float(), confidence], 1)
        return self.encoder(x)

    def decode(self, code, background, scale):
        return background + scale * self.decoder(code)


def relative(a, b, mask):
    weight = mask.float()
    denom = (a.abs() * weight).sum().clamp_min(1e-6)
    return ((a - b).abs() * weight).sum() / denom


def step_loss(model, batch, scale):
    code = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], scale)
    recon = model.decode(code, batch["background"], scale)
    observed = batch["valid"].bool() & torch.isfinite(batch["kelvin"])
    if not observed.any():
        return None
    err = (recon - batch["kelvin"]).abs()
    cold = observed[:, :1] & (batch["kelvin"][:, :1] < 245)
    weights = torch.ones_like(err)
    weights[:, :1] = torch.where(cold, 4.0, 1.0)
    rec = (err * weights)[observed].mean() / scale.view(1, 3, 1, 1).expand_as(err)[observed].mean().clamp_min(1)
    # Keep the loss in Kelvin-normalized units without a second division surprise.
    rec = ((err / scale.view(1, 3, 1, 1)) * weights)[observed].mean()
    edge = (recon - batch["kelvin"]).diff(dim=-1).abs()
    edge = edge[observed[..., 1:]].mean() / scale.mean() if observed[..., 1:].any() else rec * 0
    conf = F.avg_pool2d(batch["pair_confidence"], 4)
    same = conf > 0.8
    aligned_code = model.encode(batch["aligned"], batch["aligned_valid"], batch["background"], batch["confidence"], scale)
    if same.any():
        near = relative(code, aligned_code, same)
    else:
        near = code.sum() * 0
    scrambled = torch.roll(batch["kelvin"], 32, -1)
    scrambled_valid = torch.roll(batch["valid"], 32, -1)
    far_code = model.encode(scrambled, scrambled_valid, batch["background"], batch["confidence"], scale)
    far = relative(code, far_code, torch.ones_like(conf, dtype=torch.bool))
    identity = near + F.relu(0.35 - far)
    return rec + 0.3 * edge + identity, near.detach(), far.detach(), rec.detach()


def evaluate(model, data, scale, device, count=12):
    model.eval()
    near, far, cold = [], [], []
    with torch.no_grad():
        for index in range(count):
            batch = tensor_example(data[index], device)
            code = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], scale)
            recon = model.decode(code, batch["background"], scale)
            conf = F.avg_pool2d(batch["pair_confidence"], 4) > 0.8
            if conf.any():
                other = model.encode(batch["aligned"], batch["aligned_valid"], batch["background"], batch["confidence"], scale)
                near.append(float(relative(code, other, conf)))
            scrambled = torch.roll(batch["kelvin"], 32, -1)
            scrambled_valid = torch.roll(batch["valid"], 32, -1)
            far_code = model.encode(scrambled, scrambled_valid, batch["background"], batch["confidence"], scale)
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


def cached_case(cache, cfg, stats, manifest_sha, case):
    key = {
        "kind": "representation_v3", "implementation": source_hash(), "case": case.id,
        "manifest": manifest_sha, "stats": vars(stats), "background": cfg.use_background,
        "flow": cfg.use_flow, "contrastive": cfg.contrastive_weight, "target": cfg.target_pixels, "encoder": None,
    }
    for impl in (source_hash(), *LEGACY_REPRESENTATION_HASHES):
        alt = dict(key)
        alt["implementation"] = impl
        dest = cache._path(digest(alt) + ".bin")
        if dest.is_file() and dest.stat().st_size < 1_000_000:
            return True
    return False


def save_curve(points, path, cap=400):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
    drawn = points
    if len(points) > 1000:
        step = max(1, len(points) // 800)
        drawn = points[::step]
        if drawn[-1] != points[-1]:
            drawn.append(points[-1])
    ax.plot([p[0] for p in drawn], [p[1] for p in drawn], color="#1f7a4d", lw=2, marker="o", ms=3)
    ax.axvline(100, color="#c47b2b", ls="--", lw=1, label="flow-identity check")
    ax.set_xlim(0, max(cap, 1))
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Motion VAE training loss")
    ax.set_title("Motion VAE v1 loss, live")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary)
    plt.close(fig)
    temporary.replace(path)


def v1_checkpoints(run):
    files = []
    for path in run.glob("motion_vae*.pt"):
        name = path.name.lower()
        if "v2" in name or "vq" in name:
            continue
        files.append(path)
    return files


def main(extra=0, tag="", cap_arg=0):
    cfg = Config.load(ROOT / "configs" / "regional_latent_dit.json")
    run = Path(cfg.run_root) / "regional_training"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stats = Normalization(**json.loads((run / "normalization.json").read_text()))
    scale = torch.tensor(stats.scale, device=device).view(1, 3, 1, 1)
    manifest = load_manifest(Path(cfg.run_root) / "regional" / "manifest.json")
    reader = make_reader(manifest, cfg, {"train", "validation"})
    train_cases = [case for case in frozen_cases(manifest, cfg, run, "train", 1024, reader) if cached_case(reader.cache, cfg, stats, manifest.sha256, case)]
    val_cases = [case for case in frozen_cases(manifest, cfg, run, "validation", 64, reader, cfg.seed + 1) if cached_case(reader.cache, cfg, stats, manifest.sha256, case)]
    if len(train_cases) < 32 or len(val_cases) < 4:
        raise RuntimeError(f"Not enough ready examples: train {len(train_cases)} validation {len(val_cases)}")
    train = RepresentationData(train_cases, reader, cfg, stats)
    train.refresh = False
    val = RepresentationData(val_cases, reader, cfg, stats)
    model = MotionVAE().to(device)
    start_update = 0
    cap = 400
    curve = run / "motion_vae_loss_curve.png"
    status_path = run / "status_motion_vae.json"
    weight_path = run / "motion_vae.pt"
    learning_rate = 1e-3
    if extra or cap_arg:
        cap = cap_arg if cap_arg else 400 + extra
        label = tag or "long"
        curve = run / f"motion_vae_{label}_loss_curve.png"
        status_path = run / f"status_motion_vae_{label}.json"
        weight_path = run / f"motion_vae_{label}.pt"
        learning_rate = 1e-4 if cap > 4000 else 3e-4
        pick, start_update, previous = run / "motion_vae.pt", 400, None
        for path in v1_checkpoints(run):
            saved = torch.load(path, map_location="cpu", weights_only=False)
            update_saved = int(saved.get("update", 400 if path.name == "motion_vae.pt" else 0))
            if update_saved >= start_update and "model" in saved:
                pick, start_update, previous = path, update_saved, saved
        if previous is None:
            previous = torch.load(pick, map_location="cpu", weights_only=False)
        model.load_state_dict(previous["model"])
        print(json.dumps({"event": "resume", "from": str(pick), "start_update": start_update, "cap": cap, "lr": learning_rate}), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    position = 0
    start = time.perf_counter()
    history_path = run / (f"motion_vae_{tag or 'long'}_history.jsonl" if (extra or cap_arg) else "motion_vae_history.jsonl")
    points = []
    seed_history = run / "motion_vae_u2000_history.jsonl"
    if not history_path.is_file() and seed_history.is_file() and history_path != seed_history:
        history_path.write_text(seed_history.read_text(encoding="utf-8"), encoding="utf-8")
    if history_path.is_file():
        for line in history_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("updates") and item.get("loss") is not None:
                points.append((int(item["updates"]), float(item["loss"])))
        points = [(u, l) for u, l in points if u <= start_update]
    best_cold = float("inf")
    for path in v1_checkpoints(run):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        cold = saved.get("cold_pixel_mae_k")
        if isinstance(cold, (int, float)) and cold < best_cold:
            best_cold = float(cold)
    print(json.dumps({
        "event": "motion_vae_start", "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "ready_train": len(train_cases), "ready_validation": len(val_cases),
        "skipped_uncached": True, "start_update": start_update, "cap": cap,
        "saved_as": str(weight_path),
    }), flush=True)
    for update in range(start_update + 1, cap + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        total = 0
        for _ in range(cfg.accumulation):
            batch = tensor_example(train[position % len(train)], device)
            position += 1
            out = step_loss(model, batch, scale)
            if out is None:
                continue
            loss, near, far, rec = out
            if not torch.isfinite(loss):
                continue
            (loss / cfg.accumulation).backward()
            total += float(loss.detach())
        opt.step()
        loss_value = round(total / max(cfg.accumulation, 1), 4)
        points.append((update, loss_value))
        row = {"phase": "motion_vae", "updates": update, "cap": cap, "loss": loss_value, "seconds": round(time.perf_counter() - start, 1), "ready_train": len(train_cases)}
        if update % 100 == 0 or update == cap:
            metrics = evaluate(model, val, scale, device)
            row.update(metrics)
            cold = metrics.get("cold_pixel_mae_k")
            if cold is not None and cold < best_cold:
                best_cold = cold
                torch.save({
                    "model": model.state_dict(),
                    "update": update,
                    "cold_pixel_mae_k": cold,
                    "normalization": stats.__dict__ if hasattr(stats, "__dict__") else None,
                    "note": "Best cold MAE so far. Flow-identity VAE. Not compatible with dit_best.pt.",
                }, weight_path.with_name(weight_path.stem + "_best.pt"))
            if update % 500 == 0:
                torch.save({
                    "model": model.state_dict(),
                    "update": update,
                    "metrics": metrics,
                    "note": "Motion VAE v1 snapshot. Original motion_vae.pt stays at 400.",
                }, weight_path.with_name(f"{weight_path.stem}_u{update}.pt"))
        atomic_json(status_path, row)
        with history_path.open("a", encoding="utf-8") as hist:
            hist.write(json.dumps(row) + "\n")
        if update % 100 == 0:
            torch.save({
                "model": model.state_dict(),
                "update": update,
                "normalization": stats.__dict__ if hasattr(stats, "__dict__") else None,
                "note": "Last 100-update save so a kill can resume.",
            }, weight_path)
        if update % 10 == 0 or update == cap:
            try:
                save_curve(points, curve, cap=cap)
            except OSError:
                pass
        print(json.dumps(row), flush=True)
    torch.save({
        "model": model.state_dict(),
        "update": cap,
        "normalization": stats.__dict__ if hasattr(stats, "__dict__") else None,
        "note": "Flow-identity VAE. Not compatible with dit_best.pt.",
    }, weight_path)
    final = evaluate(model, val, scale, device)
    final["saved"] = str(weight_path)
    final["best_cold"] = best_cold
    final["old_vae_flow_aligned"] = 0.985
    final["old_vae_scrambled"] = 0.805
    print(json.dumps({"motion_vae_finished": final}), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--more", type=int, default=0, help="Extra updates continued from motion_vae.pt (400)")
    parser.add_argument("--cap", type=int, default=0, help="Absolute optimizer-update cap (e.g. 15000)")
    parser.add_argument("--tag", default="", help="Filename tag so the 400-update checkpoint stays separate")
    args = parser.parse_args()
    main(extra=args.more, tag=args.tag, cap_arg=args.cap)
