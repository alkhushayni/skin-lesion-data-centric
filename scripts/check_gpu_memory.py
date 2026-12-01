"""Peak GPU memory of one training step per backbone (batch 16, mixed precision), measured BEFORE any
training (ANALYSIS_PLAN.md section 2, README 3.1).

    python scripts/check_gpu_memory.py [--models panderm ...] [--limit-gb 15]

For PanDerm the step is measured with full fine-tuning (mixed precision + gradient checkpointing). If
its peak is above the limit (15 GB on a 16 GB T4), the analysis plan says: run everything with
    --set panderm_trainable_blocks=4
(only the last 4 blocks, the final norm and the head are trained). The choice is made here, from
memory alone, and never from results. In that case the script also reports the LARGEST number of trainable
blocks that fits (11, 10, ... are tried in turn); that number is information, the plan's choice stays 4.
For the label-budget backbones the FixMatch step is measured too: its batch is 1 labelled + mu weak + mu
strong batches (16 x 5 = 80 images with the protocol values). Nothing is decided from it; a step that does
not fit is reported so that it is known before the label-budget stage starts.
Memory does not depend on the weights, so the backbones are built with random weights and no checkpoint
is needed. Writes results/gpu_memory.json.
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config, CLASSES, DEFAULT_BUDGET_MODELS, DEFAULT_MODELS, MODELS      # noqa: E402
from losses import Criterion                                    # noqa: E402
from models import build_model                                  # noqa: E402
from train import make_optimizer                                # noqa: E402


PANDERM_DEPTH = 12                                              # transformer blocks of PanDerm_Base (ViT-B/16)


def peak_gb(name, cfg, steps=3, batch=None):
    """Peak memory in GB (allocated, reserved) over a few training steps; (None, None) if out of memory.
    batch: images per step (default: the batch size of the protocol)."""
    batch = batch or cfg.batch_size
    dev = cfg.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model = build_model(name, len(CLASSES), pretrained=False, cfg=cfg).to(dev).train()
        opt = make_optimizer(model, 1e-5, cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
        crit = Criterion("ce", None, 0, cfg, dev, 1)
        for _ in range(steps):
            x = torch.randn(batch, 3, cfg.image_size, cfg.image_size, device=dev)
            y = torch.randint(0, len(CLASSES), (batch,), device=dev)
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


def largest_blocks_that_fit(fits, depth=PANDERM_DEPTH):
    """The largest number of trainable blocks below full fine-tuning for which fits(blocks) is true:
    depth - 1, depth - 2, ... are tried in turn. None if not even one block fits."""
    for blocks in range(depth - 1, 0, -1):
        if fits(blocks):
            return blocks
    return None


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

    def measure(name, blocks=0, batch=None, what=""):
        cfg.panderm_trainable_blocks = blocks
        alloc, reserved = peak_gb(name, cfg, batch=batch)
        fits = reserved is not None and reserved <= a.limit_gb
        label = name + (f" (last {blocks} blocks + head)" if blocks else "") + (f" [{what}]" if what else "")
        print(f"{label:46s} " + ("out of memory" if reserved is None else
                                 f"peak allocated {alloc:5.2f} GB, reserved {reserved:5.2f} GB") +
              f"  -> {'fits' if fits else 'DOES NOT FIT'} under {a.limit_gb:g} GB", flush=True)
        rows.append(dict(model=name, panderm_trainable_blocks=blocks, step=what or "training", batch=batch or cfg.batch_size,
                         peak_allocated_gb=alloc, peak_reserved_gb=reserved, fits=fits))
        return fits

    decision = largest = None
    for name in a.models:
        fits = measure(name)
        if name != "panderm":
            continue
        if fits:
            decision = largest = 0
            print("PanDerm: full fine-tuning fits; keep panderm_trainable_blocks=0 (the default).")
            continue
        seen = {}                                               # blocks -> fits (each number is measured once)
        fits_with = lambda b: seen[b] if b in seen else seen.setdefault(b, measure(name, b))
        decision = 4 if fits_with(4) else None
        largest = largest_blocks_that_fit(fits_with)
        print("PanDerm: full fine-tuning does not fit. " +
              ("Run every command with --set panderm_trainable_blocks=4 (analysis plan, section 2)." if decision else
               "Training the last 4 blocks does not fit either: PanDerm cannot be trained on this GPU as planned.") +
              (f" Largest number of trainable blocks that fits: {largest}." if largest else
               " No number of trainable blocks fits."))
    fixmatch_batch = cfg.batch_size * (1 + 2 * cfg.fixmatch_mu)
    for name in [m for m in a.models if m in DEFAULT_BUDGET_MODELS]:
        blocks = decision or 0 if name == "panderm" else 0
        if not measure(name, blocks, fixmatch_batch, f"FixMatch step, {fixmatch_batch} images"):
            print(f"  WARNING: the FixMatch step of {name} does not fit: fixmatch_da would stop with an out-of-memory "
                  f"error in the label-budget stage. Nothing is changed here; decide before that stage starts.")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(gpu=gpu, gpu_total_gb=total, batch_size=cfg.batch_size, amp=cfg.amp, limit_gb=a.limit_gb,
                   panderm_grad_checkpointing=cfg.panderm_grad_checkpointing, torch=torch.__version__,
                   panderm_trainable_blocks_decision=decision, largest_panderm_trainable_blocks_that_fits=largest,
                   fixmatch_batch=fixmatch_batch, measurements=rows), open(a.out, "w"), indent=1)
    print("written:", a.out)


if __name__ == "__main__":
    main()
