"""Fine-tune the existing VAE so cold clouds survive reconstruction.

Starts from vae_best.pt and trains the encoder and decoder together.
vae_best.pt and dit_best.pt are not overwritten. A changed encoder means the
current diffusion checkpoint no longer matches these codes.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cloud_latent_dit.archive import load_manifest
from cloud_latent_dit.checkpoint import load_checkpoint
from cloud_latent_dit.config import Config
from cloud_latent_dit.contracts import Normalization, atomic_json
from cloud_latent_dit.learning_data import RepresentationData, frozen_cases, make_reader, tensor_example
from cloud_latent_dit.representation_loss import EmptyObservationError, representation_loss
from cloud_latent_dit.train_vae import autocast_context, validate_vae
from cloud_latent_dit.vae import CloudVAE


def cold_loss(reconstruction, target, valid, scale):
    observed = valid[:, :1].bool() & torch.isfinite(target[:, :1])
    if not observed.any():
        return reconstruction.sum() * 0
    pred = reconstruction[:, :1]
    truth = target[:, :1]
    cold = observed & (truth < 245)
    extra = (pred - truth).abs()[cold].mean() / scale if cold.any() else pred.sum() * 0
    logits = (245 - pred) / 3
    bce = F.binary_cross_entropy_with_logits(logits[observed], (truth[observed] < 245).float())
    return extra + 0.25 * bce


def main():
    cfg = Config.load(ROOT / "configs" / "regional_latent_dit.json")
    run = Path(cfg.run_root) / "regional_training"
    log = open(run / "training_stdout-vae-fix.log", "a", encoding="utf-8", buffering=1)

    class Tee:
        def write(self, data):
            sys.__stdout__.write(data)
            sys.__stdout__.flush()
            log.write(data)
            log.flush()
        def flush(self):
            sys.__stdout__.flush()
            log.flush()

    sys.stdout = sys.stderr = Tee()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = load_checkpoint(run / "vae_best.pt")
    stats = Normalization(**saved["normalization"])
    model = CloudVAE(cfg, stats).to(device)
    model.load_state_dict(saved["model"])
    manifest = load_manifest(Path(cfg.run_root) / "regional" / "manifest.json")
    reader = make_reader(manifest, cfg, {"train", "validation"})
    train_cases = frozen_cases(manifest, cfg, run, "train", 1024, reader)
    val_cases = frozen_cases(manifest, cfg, run, "validation", 64, reader, cfg.seed + 1)
    train = RepresentationData(train_cases, reader, cfg, stats)
    train.refresh = False
    val = RepresentationData(val_cases, reader, cfg, stats)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    tir_scale = float(model.channel_scale.flatten()[0])
    cap, every = 1200, 300
    position = updates = skips = 0
    best = float("inf")
    best_gate = None
    start = time.perf_counter()
    print(json.dumps({"event": "vae_fix_start", "pid": os.getpid(), "device": str(device), "from": "vae_best.pt"}), flush=True)
    base = validate_vae(model, val, device)
    print(json.dumps({"phase": "baseline_gate", "mae_k": base["mae_k"], "object_recall": base["object_recall"], "passed": base["passed"]}), flush=True)
    while updates < cap:
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = taken = attempts = 0
        while taken < cfg.accumulation:
            if attempts > cfg.accumulation * 20:
                raise RuntimeError("No usable VAE batches")
            attempts += 1
            batch = tensor_example(train[position % len(train)], device)
            position += 1
            try:
                with autocast_context(device):
                    posterior = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], batch["geo"])
                    reconstruction = model.decode(posterior.sample(), batch["background"], batch["confidence"], batch["geo"], batch["sensor"])
                    losses = representation_loss(
                        reconstruction, batch["kelvin"], batch["valid"], posterior, None,
                        {"scale": model.channel_scale.flatten().tolist(), "kl": 1e-5, "contrastive": 0},
                    )
                    loss = losses["reconstruction"] + 0.5 * losses["edge"] + cold_loss(reconstruction, batch["kelvin"], batch["valid"], tir_scale)
            except EmptyObservationError:
                skips += 1
                continue
            if not torch.isfinite(loss):
                continue
            (loss / cfg.accumulation).backward()
            loss_sum += float(loss.detach())
            taken += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        updates += 1
        if updates % 10 == 0 or updates == cap:
            row = {"phase": "vae_fix", "updates": updates, "cap": cap, "loss": loss_sum / taken, "skipped_empty": skips, "seconds": round(time.perf_counter() - start, 1)}
            atomic_json(run / "status_vae_fix.json", row)
            print(json.dumps(row), flush=True)
        if updates % every == 0 or updates == cap:
            gate = validate_vae(model, val, device)
            score = max(gate["mae_k"]) - 0.5 * (gate["object_recall"] or 0)
            improved = score < best
            if improved:
                best = score
                best_gate = gate
            payload = {
                "model": model.state_dict(), "update": updates, "gate": gate,
                "base_checkpoint": "vae_best.pt", "normalization": saved["normalization"],
                "contract": saved["contract"], "config": saved["config"],
                "note": "Encoder and decoder fine-tuned for cold-cloud retention. Not compatible with dit_best.pt.",
            }
            torch.save(payload, run / "vae_fixed_last.pt")
            if improved:
                torch.save(payload, run / "vae_fixed_best.pt")
            print(json.dumps({"phase": "vae_fix_gate", "updates": updates, "mae_k": gate["mae_k"], "object_recall": gate["object_recall"], "passed": gate["passed"]}), flush=True)
    print(json.dumps({"vae_fix_finished": True, "best_gate": best_gate, "saved": str(run / "vae_fixed_best.pt")}), flush=True)


if __name__ == "__main__":
    main()
