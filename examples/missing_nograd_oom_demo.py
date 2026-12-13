"""Intentional validation-loop missing `torch.no_grad()` demo for `gpudoc run`.

Run with:
    gpudoc run examples/missing_nograd_oom_demo.py
"""

import torch
import torch.nn as nn


def evaluate_model() -> None:
    torch.cuda.set_per_process_memory_fraction(0.18, 0)
    device = torch.device("cuda:0")
    model = nn.Sequential(nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 2048)).to(device)
    model.eval()
    val_batch = torch.randn(2048, 2048, device=device)

    preds = []
    # BUG: forgot `with torch.no_grad():` during validation!
    for step in range(200):
        out = model(val_batch)
        preds.append(out.mean())
        if step % 10 == 0:
            print(f"val step={step} allocated={torch.cuda.memory_allocated() / 1048576:.1f} MiB")


if __name__ == "__main__":
    evaluate_model()
