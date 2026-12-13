"""Minimal example showing how to diagnose any custom PyTorch model with vramdoc.

Run directly:
    python examples/custom_model_example.py

Or via CLI:
    vramdoc fit --target examples/custom_model_example.py:build_spec --max-batch 64
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import vramdoc


def build_spec() -> vramdoc.FitSpec:
    def make_model() -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 10),
        )

    def make_batch(batch_size: int, device: torch.device):
        x = torch.randn(batch_size, 3, 128, 128, device=device)
        y = torch.randint(0, 10, (batch_size,), device=device)
        return x, y

    return vramdoc.FitSpec(
        name="TinyConvNet (128x128)",
        model_fn=make_model,
        input_fn=make_batch,
        loss_fn=F.cross_entropy,
    )


if __name__ == "__main__":
    from vramdoc.i18n import detect_lang
    from vramdoc.render import make_console, render_diagnosis

    report = vramdoc.diagnose(build_spec(), target_effective_batch=64, max_batch_size=64)
    render_diagnosis(report, make_console(), lang=detect_lang())
