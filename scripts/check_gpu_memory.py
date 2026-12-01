"""Peak GPU memory of one training step per backbone (batch 16, mixed precision), measured BEFORE any
training (ANALYSIS_PLAN.md section 2, README 3.1).

    python scripts/check_gpu_memory.py [--models panderm ...] [--limit-gb 15]

For PanDerm the step is measured with full fine-tuning (mixed precision + gradient checkpointing). If
its peak is above the limit (15 GB on a 16 GB T4), run everything with
    --set panderm_trainable_blocks=4
(only the last 4 blocks, the final norm and the head are trained). The choice is made here, from
memory alone, and never from results. Memory does not depend on the weights, so the backbones are
built with random weights and no checkpoint is needed. Writes results/gpu_memory.json.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config, CLASSES, DEFAULT_MODELS, MODELS      # noqa: E402
from losses import Criterion                                    # noqa: E402
from models import build_model                                  # noqa: E402
from train import make_optimizer                                # noqa: E402


def peak_gb(name, cfg, steps=3):
    """Peak memory in GB (allocated, reserved) over a few training steps; (None, None) if out of memory."""
    dev = cfg.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model = build_model(name, len(CLASSES), pretrained=False, cfg=cfg).to(dev).train()
        opt = make_optimizer(model, 1e-5, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
        crit = Criterion("ce", None, 0, cfg, dev, 1)
        for _ in range(steps):
            x = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=dev)
            y = torch.randint(0, len(CLASSES), (cfg.batch_size,), device=dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=cfg.amp):
                logits = model(x)
            scaler.scale(crit(logits, y)).backward()
            scaler.step(opt)
            scaler.update()
        return torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.max_memory_reserved() / 2 ** 30
    except torch.cuda.OutOfMemoryError:
        return None, None
    finally:
        model = opt = None
        torch.cuda.empty_cache()


def main():
    cfg = Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=MODELS)
    ap.add_argument("--limit-gb", type=float, default=15.0)
    ap.add_argument("--out", default="results/gpu_memory.json")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: the memory check must run on the GPU that will train (e.g. a 16 GB T4)")
    cfg.device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    rows = []
    for name in a.models:
        variants = [0, 4] if name == "panderm" else [0]
        for blocks in variants:
            cfg.panderm_trainable_blocks = blocks
            alloc, reserved = peak_gb(name, cfg)
            fits = reserved is not None and reserved <= a.limit_gb
            label = name + (f" (last {blocks} blocks + head)" if blocks else "")
            print(f"{label:38s} " + ("out of memory" if reserved is None else
                                     f"peak allocated {alloc:5.2f} GB, reserved {reserved:5.2f} GB") +
                  f"  -> {'fits' if fits else 'DOES NOT FIT'} under {a.limit_gb:g} GB", flush=True)
            rows.append(dict(model=name, panderm_trainable_blocks=blocks, peak_allocated_gb=alloc,
                             peak_reserved_gb=reserved, fits=fits))
    full = next((r for r in rows if r["model"] == "panderm" and r["panderm_trainable_blocks"] == 0), None)
    decision = None
    if full is not None:
        decision = 0 if full["fits"] else 4
        print("PanDerm: " + ("full fine-tuning fits; keep panderm_trainable_blocks=0 (the default)." if full["fits"] else
                             "full fine-tuning does not fit; run every command with --set panderm_trainable_blocks=4."))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(gpu=gpu, gpu_total_gb=total, batch_size=cfg.batch_size, amp=cfg.amp, limit_gb=a.limit_gb,
                   panderm_grad_checkpointing=cfg.panderm_grad_checkpointing, torch=torch.__version__,
                   panderm_trainable_blocks_decision=decision, measurements=rows), open(a.out, "w"), indent=1)
    print("written:", a.out)


if __name__ == "__main__":
    main()
