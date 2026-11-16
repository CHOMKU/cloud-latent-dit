"""Train the VAE decoder only. The encoder and dit_best.pt stay untouched.

The diffusion model reads codes from vae_best.pt. This run freezes that encoder,
reconstructs Kelvin from its detached mean, and writes vae_decoder_best.pt.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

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


def freeze_encoder(model):
    for module in (model.encoder, model.contrastive_head, model.surface_prior):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    frozen = [parameter for parameter in model.parameters() if not parameter.requires_grad]
    return trainable, frozen


def encoder_signature(model):
    total = torch.zeros(())
    for parameter in model.encoder.parameters():
        total = total + parameter.detach().float().sum().cpu()
    return float(total)


def main():
    cfg = Config.load(ROOT / "configs" / "regional_latent_dit.json")
    run = Path(cfg.run_root) / "regional_training"
    log = open(run / "training_stdout-decoder.log", "a", encoding="utf-8", buffering=1)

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
    trainable, frozen = freeze_encoder(model)
    signature = encoder_signature(model)
    manifest = load_manifest(Path(cfg.run_root) / "regional" / "manifest.json")
    reader = make_reader(manifest, cfg, {"train", "validation"})
    train_cases = frozen_cases(manifest, cfg, run, "train", 1024, reader)
    val_cases = frozen_cases(manifest, cfg, run, "validation", 64, reader, cfg.seed + 1)
    train = RepresentationData(train_cases, reader, cfg, stats)
    train.refresh = False
    val = RepresentationData(val_cases, reader, cfg, stats)
    opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=1e-4)
    cap, every = 2000, 200
    position = accepted_updates = skips = 0
    best = float("inf")
    best_gate = None
    start = time.perf_counter()
    print(json.dumps({
        "event": "decoder_only_start", "pid": os.getpid(), "device": str(device),
        "trainable": len(trainable), "frozen": len(frozen), "encoder_signature": signature,
        "source": "vae_best.pt", "dit_checkpoint_unchanged": "dit_best.pt",
    }), flush=True)
    while accepted_updates < cap:
        model.train()
        freeze_encoder(model)
        opt.zero_grad(set_to_none=True)
        loss_sum = taken = attempts = 0
        while taken < cfg.accumulation:
            if attempts > cfg.accumulation * 20:
                raise RuntimeError("No usable decoder batches")
            attempts += 1
            batch = tensor_example(train[position % len(train)], device)
            position += 1
            try:
                with torch.no_grad():
                    posterior = model.encode(batch["kelvin"], batch["valid"], batch["background"], batch["confidence"], batch["geo"])
                    code = posterior.mean.detach()
                with autocast_context(device):
                    reconstruction = model.decode(code, batch["background"], batch["confidence"], batch["geo"], batch["sensor"])
                    losses = representation_loss(
                        reconstruction, batch["kelvin"], batch["valid"], posterior, None,
                        {"scale": model.channel_scale.flatten().tolist(), "kl": 0, "contrastive": 0},
                    )
                loss = losses["reconstruction"] + 0.1 * losses["edge"]
            except EmptyObservationError:
                skips += 1
                continue
            if not torch.isfinite(loss):
                continue
            (loss / cfg.accumulation).backward()
            loss_sum += float(loss.detach())
            taken += 1
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        accepted_updates += 1
        if encoder_signature(model) != signature:
            raise RuntimeError("Encoder weights changed during decoder-only training")
        if accepted_updates % 10 == 0 or accepted_updates == cap:
            row = {
                "phase": "decoder_only", "updates": accepted_updates, "cap": cap,
                "loss": loss_sum / taken, "skipped_empty": skips,
                "seconds": time.perf_counter() - start, "encoder_frozen": True,
            }
            atomic_json(run / "status_decoder.json", row)
            print(json.dumps(row), flush=True)
        if accepted_updates % every == 0 or accepted_updates == cap:
            gate = validate_vae(model, val, device)
            freeze_encoder(model)
            score = max(gate["mae_k"]) if gate["mae_k"][0] is not None else float("inf")
            improved = score < best
            if improved:
                best = score
                best_gate = gate
            payload = {
                "model": model.state_dict(), "update": accepted_updates, "gate": gate,
                "encoder_frozen": True, "encoder_signature": signature,
                "base_checkpoint": "vae_best.pt", "normalization": saved["normalization"],
                "contract": saved["contract"], "config": saved["config"],
            }
            torch.save(payload, run / "vae_decoder_last.pt")
            if improved:
                torch.save(payload, run / "vae_decoder_best.pt")
            print(json.dumps({"phase": "decoder_gate", "updates": accepted_updates, "mae_k": gate["mae_k"], "object_recall": gate["object_recall"], "passed": gate["passed"], "best_max_mae_k": best}), flush=True)
    print(json.dumps({"decoder_finished": True, "best_max_mae_k": best, "best_gate": best_gate, "saved": str(run / "vae_decoder_best.pt")}), flush=True)


if __name__ == "__main__":
    main()
