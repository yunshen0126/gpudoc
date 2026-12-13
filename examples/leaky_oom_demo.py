"""Intentional autograd-graph leak demo to showcase `vramdoc run` OOM Post-Mortem Coroner.

Run with:
    vramdoc run python examples/leaky_oom_demo.py
"""

import torch
import torch.nn as nn


def train_with_leak() -> None:
    # Cap fraction at 18% (~2.2 GB on 12 GB GPU) so OOM triggers cleanly in <2s
    # without spilling into Windows Shared RAM.
    torch.cuda.set_per_process_memory_fraction(0.18, 0)
    device = torch.device("cuda:0")
    model = nn.Sequential(nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 2048)).to(device)
    x = torch.randn(2048, 2048, device=device)

    loss_history = []
    for step in range(200):
        out = model(x)
        loss = (out ** 2).mean()
        # BUG: forgetting .item() retains the entire autograd graph in VRAM every step!
        loss_history.append(loss)
        if step % 5 == 0:
            print(f"step={step} allocated={torch.cuda.memory_allocated() / 1048576:.1f} MiB")


if __name__ == "__main__":
    train_with_leak()
