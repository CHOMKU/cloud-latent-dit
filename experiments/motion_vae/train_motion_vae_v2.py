"""Motion VAE v2: spectral band grouping before the encoder.

Adapted from SWUNet (Hussain and Lall): group bands with similar spectral
response, run a shallow residual conv on each group, then fuse. This satellite
set has no visible band. TIR1 and TIR2 are the thermal-window group. WV is
its own group. Version v1 remains motion_vae.pt.
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cloud_latent_dit.archive import load_manifest
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Normalization, atomic_json
from train_motion_vae import cached_case, evaluate, step_loss
from cloud_latent_dit.learning_data import RepresentationData, frozen_cases, make_reader, tensor_example

VERSION = "v2-bandgroup"


class SpectralStem(nn.Module):
    """Shallow residual conv for one spectral group, as in SWUNet's IGN block."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.body(x) + self.skip(x)


class BandGroupMotionVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.version = VERSION
        self.window = SpectralStem(5, 16)
        self.vapour = SpectralStem(3, 16)
        self.fuse = nn.Conv2d(32, 16, 1)
        self.encoder = nn.Sequential(
            nn.Conv2d(16, 64, 3, stride=2, padding=1), nn.SiLU(),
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
        res = self.residual(kelvin, valid, background, scale)
        window = torch.cat([res[:, :2], valid[:, :2].float(), confidence], 1)
        vapour = torch.cat([res[:, 2:3], valid[:, 2:3].float(), confidence], 1)
        fused = self.fuse(torch.cat([self.window(window), self.vapour(vapour)], 1))
        return self.encoder(fused)

    def decode(self, code, background, scale):
        # No full-resolution skip. SWUNet skips a low-resolution input.
        # Copying our full-resolution residual would leak the answer.
        return background + scale * self.decoder(code)


def save_curve(points, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=120)
    ax.plot([p[0] for p in points], [p[1] for p in points], color="#1d4e89", lw=2, marker="o", ms=3.5)
    ax.set_xlim(0, 400)
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Training loss")
    ax.set_title("Motion VAE v2 band-group loss, live")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    temporary = path.with_suffix(".tmp.png")
    fig.savefig(temporary)
    plt.close(fig)
    temporary.replace(path)


def main(extra=0, tag=""):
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
    model = BandGroupMotionVAE().to(device)
    start_update = 0
    cap = 400
    curve = run / "motion_vae_v2_loss_curve.png"
    status_path = run / "status_motion_vae_v2.json"
    weight_path = run / "motion_vae_v2.pt"
    learning_rate = 1e-3
    if extra:
        previous = torch.load(run / "motion_vae_v2.pt", map_location=device, weights_only=False)
        model.load_state_dict(previous["model"])
        start_update = 400
        cap = 400 + extra
        label = tag or "long"
        curve = run / f"motion_vae_v2_{label}_loss_curve.png"
        status_path = run / f"status_motion_vae_v2_{label}.json"
        weight_path = run / f"motion_vae_v2_{label}.pt"
        learning_rate = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    position = 0
    start = time.perf_counter()
    points = []
    print(json.dumps({
        "event": "motion_vae_v2_start", "version": VERSION, "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "groups": ["TIR1+TIR2 thermal window", "WV water vapour"],
        "ready_train": len(train_cases), "compare_to": "motion_vae.pt",
    }), flush=True)
    for update in range(start_update + 1, cap + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        total = 0
        for _ in range(8):
            batch = tensor_example(train[position % len(train)], device)
            position += 1
            out = step_loss(model, batch, scale)
            if out is None or not torch.isfinite(out[0]):
                continue
            (out[0] / 8).backward()
            total += float(out[0].detach())
        opt.step()
        loss_value = round(total / 8, 4)
        points.append((update, loss_value))
        row = {"phase": "motion_vae_v2", "version": VERSION, "updates": update, "cap": cap, "loss": loss_value, "seconds": round(time.perf_counter() - start, 1)}
        if update % 200 == 0 or update == cap:
            row.update(evaluate(model, val, scale, device))
            row["v1_flow_aligned"] = 0.19
            row["v1_scrambled"] = 0.755
            row["v1_cold_pixel_mae_k"] = 8.05
        atomic_json(status_path, row)
        try:
            save_curve(points, curve)
        except OSError:
            pass
        print(json.dumps(row), flush=True)
    torch.save({
        "version": VERSION, "model": model.state_dict(),
        "note": "Band-grouped motion VAE. Compare with motion_vae.pt. Not compatible with dit_best.pt.",
    }, weight_path)
    print(json.dumps({"motion_vae_v2_finished": True, "saved": str(weight_path), "updates": cap}), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--more", type=int, default=0, help="Extra updates continued from motion_vae_v2.pt")
    parser.add_argument("--tag", default="", help="Filename tag so this checkpoint stays separate")
    args = parser.parse_args()
    main(extra=args.more, tag=args.tag)
