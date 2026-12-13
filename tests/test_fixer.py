"""Tests for `gpudoc fix` AST OOM/performance auto-surgeon."""

import ast
from pathlib import Path

from gpudoc.fixer import analyze_and_patch_source, fix_script


def test_analyze_detaches_loss_and_preserves_comments():
    src = (
        "import torch\n"
        "\n"
        "def train():\n"
        "    # 中文注释保留\n"
        "    losses = []\n"
        "    loss = torch.tensor(1.0)\n"
        "    losses.append(loss)\n"
        "    already_ok.append(loss.item())\n"
    )
    patched, fixes, diff = analyze_and_patch_source(src)
    ast.parse(patched)
    assert len(fixes) == 1
    assert fixes[0].rule_id == "DETACH_LOSS_APPEND"
    assert "losses.append(loss.item())" in patched
    assert "# 中文注释保留" in patched
    assert "already_ok.append(loss.item())" in patched
    assert "+    losses.append(loss.item())" in diff


def test_analyze_adds_inference_mode_zero_grad_and_pin_memory():
    src = (
        "import torch\n"
        "from torch.utils.data import DataLoader\n"
        "\n"
        "def evaluate_val(model, x):\n"
        "    model.eval()\n"
        "    return model(x)\n"
        "\n"
        "def train_step(opt, ds):\n"
        "    loader = DataLoader(ds, batch_size=32)\n"
        "    opt.zero_grad()\n"
        "    return loader\n"
    )
    patched, fixes, _diff = analyze_and_patch_source(src)
    ast.parse(patched)
    rule_ids = {f.rule_id for f in fixes}
    assert {"ADD_NO_GRAD_EVAL", "ZERO_GRAD_SET_TO_NONE", "DATALOADER_PIN_MEMORY"} <= rule_ids
    assert "@torch.inference_mode()" in patched
    assert "opt.zero_grad(set_to_none=True)" in patched
    assert "pin_memory=True" in patched


def test_fix_script_output_and_apply_backup(tmp_path: Path):
    src = (
        "import torch\n"
        "def evaluate(model, x):\n"
        "    model.eval()\n"
        "    out = model(x)\n"
        "    preds = []\n"
        "    preds.append(out.mean())\n"
    )
    target = tmp_path / "leaky.py"
    target.write_text(src, encoding="utf-8")

    # Dry preview does not mutate target
    dry = fix_script(str(target), apply=False)
    assert not dry.applied
    assert len(dry.fixes) >= 1
    assert target.read_text(encoding="utf-8") == src

    # Write to separate output file
    out_file = tmp_path / "fixed.py"
    out_rep = fix_script(str(target), output_path=str(out_file))
    assert out_rep.output_path == str(out_file.resolve())
    assert ".item()" in out_file.read_text(encoding="utf-8")
    assert target.read_text(encoding="utf-8") == src

    # In-place apply creates .bak
    app_rep = fix_script(str(target), apply=True)
    assert app_rep.applied is True
    bak = tmp_path / "leaky.py.bak"
    assert bak.is_file()
    assert bak.read_text(encoding="utf-8") == src
    assert ".item()" in target.read_text(encoding="utf-8")


def test_analyze_detaches_augassign_and_wraps_mixed_eval_loop():
    src = (
        "import torch\n"
        "\n"
        "def train_and_eval(model, loader, opt):\n"
        "    total_loss = 0.0\n"
        "    model.train()\n"
        "    for x in loader:\n"
        "        loss = model(x).mean()\n"
        "        loss.backward()\n"
        "        opt.step()\n"
        "        total_loss += loss\n"
        "    model.eval()\n"
        "    preds = []\n"
        "    for x in loader:\n"
        "        out = model(x)\n"
        "        preds.append(out.mean())\n"
    )
    patched, fixes, _diff = analyze_and_patch_source(src)
    ast.parse(patched)
    rule_ids = {f.rule_id for f in fixes}
    assert {"DETACH_LOSS_AUGASSIGN", "EVAL_LOOP_NO_GRAD", "DETACH_LOSS_APPEND"} <= rule_ids
    assert "total_loss += loss.item()" in patched
    assert "with torch.inference_mode():" in patched
    assert "preds.append(out.mean().item())" in patched
    assert "@torch.inference_mode()" not in patched


def test_new_v24_ast_rules_and_strict_idempotency():
    src = (
        "import torch\n"
        "from torch.utils.data import DataLoader\n"
        "\n"
        "def run_train(model, ds):\n"
        "    model.gradient_checkpointing_enable()\n"
        "    loader = DataLoader(ds, batch_size=8, num_workers=4)\n"
        "    preds = []\n"
        "    for batch in loader:\n"
        "        logits = model(batch)\n"
        "        preds.append(logits)\n"
        "        torch.cuda.empty_cache()\n"
        "    return preds\n"
    )
    patched, fixes, _diff = analyze_and_patch_source(src)
    ast.parse(patched)
    rule_ids = {f.rule_id for f in fixes}
    assert {
        "GRAD_CKPT_USE_CACHE",
        "DATALOADER_PIN_MEMORY",
        "DATALOADER_PERSISTENT_WORKERS",
        "DETACH_OUTPUT_APPEND",
        "EMPTY_CACHE_IN_LOOP",
    } <= rule_ids
    assert "model.config.use_cache = False" in patched
    assert "pin_memory=True" in patched
    assert "persistent_workers=True" in patched
    assert "preds.append(logits.detach().cpu())" in patched
    assert "# [gpudoc] removed per-step torch.cuda.empty_cache()" in patched

    # Second pass must be strictly idempotent (0 fixes)
    patched2, fixes2, _ = analyze_and_patch_source(patched)
    assert fixes2 == []
    assert patched2 == patched
