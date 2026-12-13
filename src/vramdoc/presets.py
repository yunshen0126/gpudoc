"""Built-in offline PyTorch presets and custom target loader for ``vramdoc fit``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vramdoc.profiler import FitSpec


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT2(nn.Module):
    """Pure-PyTorch GPT-2 Small (~124M params) with toggleable gradient checkpointing."""

    def __init__(
        self,
        vocab_size: int = 50257,
        seq_len: int = 512,
        d_model: int = 768,
        nhead: int = 12,
        num_layers: int = 12,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [_CausalBlock(d_model, nhead, d_model * 4) for _ in range(num_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.grad_checkpoint = False
        mask = torch.triu(torch.full((seq_len, seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.grad_checkpoint = bool(enabled)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        bs, seq = idx.shape
        pos = torch.arange(0, seq, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        mask = self.causal_mask[:seq, :seq]
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x = checkpoint(blk, x, mask, use_reentrant=False)
            else:
                x = blk(x, mask)
        x = self.ln_f(x)
        return self.head(x)


class MlpHeavy(nn.Module):
    """Fast synthetic MLP + Conv model for quick smoke tests."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.GELU(),
            nn.Linear(2048, 2048),
            nn.GELU(),
            nn.Linear(2048, 128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _resnet50_spec() -> FitSpec:
    import torchvision.models as models

    return FitSpec(
        name="resnet50 (224x224)",
        model_fn=lambda: models.resnet50(weights=None),
        input_fn=lambda bs, dev: (
            torch.randn(bs, 3, 224, 224, device=dev),
            torch.randint(0, 1000, (bs,), device=dev),
        ),
        loss_fn=F.cross_entropy,
    )


def _vit_b_16_spec() -> FitSpec:
    import torchvision.models as models

    return FitSpec(
        name="vit_b_16 (224x224)",
        model_fn=lambda: models.vit_b_16(weights=None),
        input_fn=lambda bs, dev: (
            torch.randn(bs, 3, 224, 224, device=dev),
            torch.randint(0, 1000, (bs,), device=dev),
        ),
        loss_fn=F.cross_entropy,
    )


def _gpt2_small_spec() -> FitSpec:
    seq_len = 512
    vocab = 50257

    return FitSpec(
        name="gpt2_small (~124M, seq=512)",
        model_fn=lambda: MiniGPT2(vocab_size=vocab, seq_len=seq_len),
        input_fn=lambda bs, dev: (
            torch.randint(0, vocab, (bs, seq_len), device=dev),
            torch.randint(0, vocab, (bs, seq_len), device=dev),
        ),
        loss_fn=lambda logits, target: F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), target.view(-1)
        ),
        enable_checkpointing_fn=lambda m: (m.set_gradient_checkpointing(True) or True),
    )


def _mlp_heavy_spec() -> FitSpec:
    return FitSpec(
        name="mlp_heavy",
        model_fn=MlpHeavy,
        input_fn=lambda bs, dev: (
            torch.randn(bs, 1024, device=dev),
            torch.randint(0, 128, (bs,), device=dev),
        ),
        loss_fn=F.cross_entropy,
    )


PRESETS: dict[str, Callable[[], FitSpec]] = {
    "resnet50": _resnet50_spec,
    "vit_b_16": _vit_b_16_spec,
    "gpt2_small": _gpt2_small_spec,
    "mlp_heavy": _mlp_heavy_spec,
}


def get_preset(name: str) -> FitSpec:
    key = name.strip().lower()
    if key not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {', '.join(PRESETS.keys())}")
    return PRESETS[key]()


def load_custom_target(target: str) -> FitSpec:
    """Load a custom ``FitSpec`` from ``path/to/file.py:func_name``."""
    if ":" not in target:
        raise ValueError("Target must be formatted as 'path/to/file.py:func_name'.")
    file_part, func_name = target.rsplit(":", 1)
    path = Path(file_part).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Target file not found: {path}")

    spec = importlib.util.spec_from_file_location("vramdoc_user_target", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise AttributeError(f"Function '{func_name}' not found or not callable in {path}")
    result = fn()
    if not isinstance(result, FitSpec):
        raise TypeError(f"{func_name}() must return a vramdoc.FitSpec instance, got {type(result)}")
    return result
