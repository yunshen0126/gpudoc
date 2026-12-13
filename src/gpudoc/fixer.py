"""AST-based OOM & GPU performance auto-surgeon for PyTorch scripts (`gpudoc fix`)."""

from __future__ import annotations

import ast
import difflib
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from gpudoc.i18n import t

_LOSS_OR_METRIC_HINTS = (
    "loss",
    "losses",
    "acc",
    "metric",
    "metrics",
    "pred",
    "preds",
    "out",
    "outs",
    "output",
    "outputs",
    "score",
    "scores",
    "err",
    "error",
    "errors",
    "hist",
    "history",
    "logit",
    "logits",
    "grad",
    "reward",
    "rewards",
    "stat",
    "stats",
    "log",
    "logs",
    "val",
    "eval",
)
_ALREADY_DETACHED_CALLS = {"item", "detach", "cpu", "numpy", "tolist", "clone"}
_SAFE_WRAPPER_NAMES = {"float", "int", "str", "bool", "len", "round", "repr", "dict", "list", "tuple", "set"}
_EVAL_FUNC_HINTS = ("eval", "val", "valid", "test", "infer", "predict", "sample", "generate", "validate")
_SCALAR_REDUCTION_CALLS = {"mean", "sum", "std", "var", "min", "max", "norm", "prod"}
_AUGASSIGN_TARGET_HINTS = ("loss", "err", "acc", "score", "metric", "total", "running", "sum", "val", "train")
_AUGASSIGN_VAL_HINTS = ("loss", "out", "err", "mean", "sum", "criterion", "pred", "logit")
_OUTPUT_CACHE_HINTS = (
    "pred",
    "preds",
    "out",
    "outs",
    "output",
    "outputs",
    "logit",
    "logits",
    "feat",
    "feats",
    "embed",
    "embeds",
    "embedding",
    "embeddings",
)


@dataclass
class CodeFix:
    rule_id: str
    line_no: int
    end_line_no: int
    before: str
    after: str
    explanation: str


@dataclass
class FixVerification:
    before_exit_code: int
    after_exit_code: int
    before_oom: bool
    after_oom: bool
    before_peak_mb: float
    after_peak_mb: float
    before_duration_s: float
    after_duration_s: float
    improved: bool


@dataclass
class FixReport:
    target_path: str
    fixes: list[CodeFix] = field(default_factory=list)
    original_source: str = ""
    patched_source: str = ""
    diff_text: str = ""
    applied: bool = False
    backup_path: Optional[str] = None
    output_path: Optional[str] = None
    verification: Optional[FixVerification] = None


@dataclass
class DirFixReport:
    root_path: str
    scanned_files: int = 0
    files_with_issues: int = 0
    total_fixes: int = 0
    applied: bool = False
    skipped_syntax_errors: list[tuple[str, str]] = field(default_factory=list)
    reports: list[FixReport] = field(default_factory=list)


@dataclass
class _SpanEdit:
    start: int
    end: int
    replacement: str
    fix: CodeFix


def _build_line_offsets(source: str) -> tuple[list[str], list[int]]:
    lines = source.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)
    return lines, offsets


def _ast_pos_to_index(lines: list[str], offsets: list[int], lineno: int, col_byte_offset: int) -> int:
    """Convert 1-based AST (lineno, UTF-8 byte col_offset) to 0-based str index."""
    idx = lineno - 1
    if idx < 0:
        return 0
    if idx >= len(lines):
        return sum(len(line_txt) for line_txt in lines)
    line_bytes = lines[idx].encode("utf-8")
    char_col = len(line_bytes[:col_byte_offset].decode("utf-8", errors="replace"))
    return offsets[idx] + char_col


def _extract_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.append(sub.id.lower())
        elif isinstance(sub, ast.Attribute):
            names.append(sub.attr.lower())
    return names


def _is_already_safe_append_arg(arg: ast.AST) -> bool:
    if isinstance(arg, (ast.Constant, ast.List, ast.Dict, ast.Tuple, ast.Set, ast.JoinedStr)):
        return True
    if isinstance(arg, ast.Call):
        if isinstance(arg.func, ast.Attribute) and arg.func.attr in _ALREADY_DETACHED_CALLS:
            return True
        if isinstance(arg.func, ast.Name):
            name = arg.func.id
            if name in _SAFE_WRAPPER_NAMES or (name and name[0].isupper()):
                return True
        # Skip nn.Linear(...) / torch.nn.Conv2d(...) module builders
        func_names = _extract_names(arg.func)
        if "nn" in func_names:
            return True
        if isinstance(arg.func, ast.Attribute) and arg.func.attr and arg.func.attr[0].isupper():
            return True
    return False


def _should_detach_append(call: ast.Call, has_torch: bool = True) -> Optional[tuple[str, str]]:
    """Return ``(suffix, rule_id)`` if `.append(arg)` looks like a tensor/loss/output leak."""
    if not isinstance(call.func, ast.Attribute) or call.func.attr != "append":
        return None
    if len(call.args) != 1 or call.keywords:
        return None
    arg = call.args[0]
    if _is_already_safe_append_arg(arg):
        return None

    container_names = _extract_names(call.func.value)
    arg_names = _extract_names(arg)
    combined = container_names + arg_names
    is_output_cache = has_torch and any(
        any(hint in tok for hint in _OUTPUT_CACHE_HINTS) for tok in combined
    )
    is_loss_or_metric = any(any(hint in tok for hint in _LOSS_OR_METRIC_HINTS) for tok in combined)
    if not is_loss_or_metric and not is_output_cache:
        return None

    # Scalar reduction or loss variable -> .item(); output/feature cache -> .detach().cpu()
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr in _SCALAR_REDUCTION_CALLS:
        return (".item()", "DETACH_LOSS_APPEND")
    if any("loss" in tok or "err" in tok or "acc" in tok or "score" in tok for tok in arg_names):
        if isinstance(arg, (ast.Name, ast.Attribute, ast.Call, ast.BinOp)):
            return (".item()", "DETACH_LOSS_APPEND")
    if is_output_cache and isinstance(arg, (ast.Name, ast.Attribute, ast.Call, ast.BinOp)):
        return (".detach().cpu()", "DETACH_OUTPUT_APPEND")
    return (".detach()", "DETACH_LOSS_APPEND")


def _scope_sets_use_cache_false(scope_node: ast.AST) -> bool:
    for sub in ast.walk(scope_node):
        if isinstance(sub, ast.Assign):
            if isinstance(sub.value, ast.Constant) and sub.value.value is False:
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Attribute) and tgt.attr == "use_cache":
                        return True
    return False


def _is_empty_cache_call(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    call = stmt.value
    if call.args or call.keywords:
        return False
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "empty_cache"
        and isinstance(call.func.value, ast.Attribute)
        and call.func.value.attr == "cuda"
    )


def _collect_empty_cache_in_loops(tree: ast.AST) -> list[ast.stmt]:
    seen_ids: set[int] = set()
    found: list[ast.stmt] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.stmt) and id(sub) not in seen_ids and _is_empty_cache_call(sub):
                    seen_ids.add(id(sub))
                    found.append(sub)
    return found


def _collect_grad_ckpt_stmts(tree: ast.AST) -> list[tuple[ast.stmt, ast.expr]]:
    results: list[tuple[ast.stmt, ast.expr]] = []
    seen_ids: set[int] = set()

    def _visit_scope(scope: ast.AST) -> None:
        if _scope_sets_use_cache_false(scope):
            return
        for sub in ast.walk(scope):
            if sub is not scope and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if (
                isinstance(sub, ast.Expr)
                and id(sub) not in seen_ids
                and isinstance(sub.value, ast.Call)
                and isinstance(sub.value.func, ast.Attribute)
                and sub.value.func.attr == "gradient_checkpointing_enable"
            ):
                seen_ids.add(id(sub))
                results.append((sub, sub.value.func.value))

    _visit_scope(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_scope(node)
    return results


def _needs_parens_for_method(node: ast.AST) -> bool:
    return isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Lambda))


def _function_has_training_ops(func: ast.AST) -> bool:
    for sub in ast.walk(func):
        if isinstance(sub, ast.Attribute) and sub.attr in {"backward", "step", "zero_grad"}:
            return True
    return False


def _body_has_no_grad(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.With):
            for item in sub.items:
                ctx_names = _extract_names(item.context_expr)
                if "no_grad" in ctx_names or "inference_mode" in ctx_names:
                    return True
    return False


def _function_has_no_grad(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in func.decorator_list:
        dec_names = _extract_names(dec)
        if "no_grad" in dec_names or "inference_mode" in dec_names:
            return True
    return _body_has_no_grad(func)


def _stmt_sets_mode(stmt: ast.AST) -> Optional[str]:
    """Return 'eval' or 'train' if stmt calls `.eval()` or `.train()`, else None."""
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in ("eval", "train") and not sub.args and not sub.keywords:
                return sub.func.attr
    return None


def _loop_uses_torch_inference(loop: ast.For) -> bool:
    if _function_has_training_ops(loop) or _body_has_no_grad(loop):
        return False
    for sub in ast.walk(loop):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and any(
                h in sub.func.id.lower() for h in ("model", "net", "backbone", "encoder", "decoder")
            ):
                return True
            if isinstance(sub.func, ast.Name) and sub.func.id == "torch":
                return True
            if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("forward", "generate"):
                return True
        if isinstance(sub, ast.Name) and sub.id == "torch":
            return True
    return False


def _collect_eval_loops_after_eval(stmts: list[ast.stmt]) -> list[ast.For]:
    found: list[ast.For] = []
    seen_eval = False
    for stmt in stmts:
        mode = _stmt_sets_mode(stmt)
        if mode == "eval":
            seen_eval = True
            continue
        if mode == "train":
            seen_eval = False
            continue
        if isinstance(stmt, ast.For):
            if seen_eval and _loop_uses_torch_inference(stmt):
                found.append(stmt)
                seen_eval = False
            else:
                # Recurse into outer epoch loops (`for epoch in ...: model.train(); ... model.eval(); for ...:`)
                found.extend(_collect_eval_loops_after_eval(stmt.body))
        elif _function_has_training_ops(stmt):
            seen_eval = False
    return found


def _apply_span_edits(text: str, edits: list[_SpanEdit]) -> tuple[str, list[CodeFix]]:
    if not edits:
        return text, []
    edits.sort(key=lambda e: (e.start, e.end), reverse=True)
    filtered: list[_SpanEdit] = []
    min_taken = len(text) + 1
    for edit in edits:
        if edit.end <= min_taken:
            filtered.append(edit)
            min_taken = edit.start
    out = text
    for edit in filtered:
        out = out[: edit.start] + edit.replacement + out[edit.end :]
    return out, [e.fix for e in filtered]


def _function_uses_torch_model(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for sub in ast.walk(func):
        if isinstance(sub, ast.Attribute) and sub.attr == "eval":
            return True
        if isinstance(sub, ast.Name) and sub.id == "torch":
            return True
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
            if any(h in sub.func.id.lower() for h in ("model", "net", "backbone", "encoder", "decoder")):
                return True
    return False


def _module_imports_torch(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(alias.name == "torch" for alias in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "torch":
            return True
    return False


def analyze_and_patch_source(
    source: str,
    file_label: str = "script.py",
    lang: str = "en",
) -> tuple[str, list[CodeFix], str]:
    """Analyze Python source via AST and return (patched_source, fixes, unified_diff)."""
    tree = ast.parse(source)
    lines, offsets = _build_line_offsets(source)
    has_torch = _module_imports_torch(tree)
    edits: list[_SpanEdit] = []
    extra_fixes: list[CodeFix] = []

    for node in ast.walk(tree):
        # 1. DETACH_LOSS_APPEND & DETACH_OUTPUT_APPEND
        if isinstance(node, ast.Call):
            detach_res = _should_detach_append(node, has_torch=has_torch)
            if detach_res is not None:
                suffix, rule_id = detach_res
                arg = node.args[0]
                if arg.end_lineno is not None and arg.end_col_offset is not None:
                    start = _ast_pos_to_index(lines, offsets, arg.lineno, arg.col_offset)
                    end = _ast_pos_to_index(lines, offsets, arg.end_lineno, arg.end_col_offset)
                    before_expr = source[start:end]
                    if _needs_parens_for_method(arg):
                        after_expr = f"({before_expr}){suffix}"
                    else:
                        after_expr = f"{before_expr}{suffix}"
                    edits.append(
                        _SpanEdit(
                            start=start,
                            end=end,
                            replacement=after_expr,
                            fix=CodeFix(
                                rule_id=rule_id,
                                line_no=arg.lineno,
                                end_line_no=arg.end_lineno,
                                before=before_expr,
                                after=after_expr,
                                explanation=t(f"fix_rule_{rule_id}", lang=lang),
                            ),
                        )
                    )

        # 2. ZERO_GRAD_SET_TO_NONE
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "zero_grad"
            and len(node.args) == 0
            and not any(kw.arg == "set_to_none" for kw in node.keywords)
            and node.end_lineno is not None
            and node.end_col_offset is not None
        ):
            call_start = _ast_pos_to_index(lines, offsets, node.lineno, node.col_offset)
            call_end = _ast_pos_to_index(lines, offsets, node.end_lineno, node.end_col_offset)
            before_call = source[call_start:call_end]
            if before_call.endswith(")"):
                if node.keywords:
                    after_call = before_call[:-1] + ", set_to_none=True)"
                else:
                    after_call = before_call[:-1] + "set_to_none=True)"
                edits.append(
                    _SpanEdit(
                        start=call_start,
                        end=call_end,
                        replacement=after_call,
                        fix=CodeFix(
                            rule_id="ZERO_GRAD_SET_TO_NONE",
                            line_no=node.lineno,
                            end_line_no=node.end_lineno,
                            before=before_call,
                            after=after_call,
                            explanation=t("fix_rule_ZERO_GRAD_SET_TO_NONE", lang=lang),
                        ),
                    )
                )

        # 3. DATALOADER_PIN_MEMORY & DATALOADER_PERSISTENT_WORKERS
        if isinstance(node, ast.Call) and node.end_lineno is not None and node.end_col_offset is not None:
            is_dataloader = (
                (isinstance(node.func, ast.Name) and node.func.id == "DataLoader")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "DataLoader")
            )
            if is_dataloader:
                need_pin = not any(kw.arg == "pin_memory" for kw in node.keywords)
                has_persist = any(kw.arg == "persistent_workers" for kw in node.keywords)
                num_workers_kw = next((kw for kw in node.keywords if kw.arg == "num_workers"), None)
                has_multi_workers = (
                    num_workers_kw is not None
                    and isinstance(num_workers_kw.value, ast.Constant)
                    and isinstance(num_workers_kw.value.value, int)
                    and num_workers_kw.value.value > 0
                )
                need_persist = has_multi_workers and not has_persist
                if need_pin or need_persist:
                    call_start = _ast_pos_to_index(lines, offsets, node.lineno, node.col_offset)
                    call_end = _ast_pos_to_index(lines, offsets, node.end_lineno, node.end_col_offset)
                    before_call = source[call_start:call_end]
                    if before_call.endswith(")"):
                        add_parts: list[str] = []
                        if need_pin:
                            add_parts.append("pin_memory=True")
                        if need_persist:
                            add_parts.append("persistent_workers=True")
                        inner = before_call[:-1].rstrip()
                        sep = "" if (inner.endswith("(") or inner.endswith(",")) else ", "
                        after_call = before_call[:-1] + sep + ", ".join(add_parts) + ")"
                        primary_rule = "DATALOADER_PIN_MEMORY" if need_pin else "DATALOADER_PERSISTENT_WORKERS"
                        edits.append(
                            _SpanEdit(
                                start=call_start,
                                end=call_end,
                                replacement=after_call,
                                fix=CodeFix(
                                    rule_id=primary_rule,
                                    line_no=node.lineno,
                                    end_line_no=node.end_lineno,
                                    before=before_call,
                                    after=after_call,
                                    explanation=t(f"fix_rule_{primary_rule}", lang=lang),
                                ),
                            )
                        )
                        if need_pin and need_persist:
                            extra_fixes.append(
                                CodeFix(
                                    rule_id="DATALOADER_PERSISTENT_WORKERS",
                                    line_no=node.lineno,
                                    end_line_no=node.end_lineno,
                                    before=before_call,
                                    after=after_call,
                                    explanation=t("fix_rule_DATALOADER_PERSISTENT_WORKERS", lang=lang),
                                )
                            )

        # 3b. DETACH_LOSS_AUGASSIGN (e.g. total_loss += loss)
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
            val = node.value
            if not _is_already_safe_append_arg(val) and val.end_lineno is not None and val.end_col_offset is not None:
                tgt_names = _extract_names(node.target)
                val_names = _extract_names(val)
                tgt_ok = any(any(h in tok for h in _AUGASSIGN_TARGET_HINTS) for tok in tgt_names)
                val_ok = any(any(h in tok for h in _AUGASSIGN_VAL_HINTS) for tok in val_names)
                if tgt_ok and val_ok:
                    start = _ast_pos_to_index(lines, offsets, val.lineno, val.col_offset)
                    end = _ast_pos_to_index(lines, offsets, val.end_lineno, val.end_col_offset)
                    before_expr = source[start:end]
                    after_expr = f"({before_expr}).item()" if _needs_parens_for_method(val) else f"{before_expr}.item()"
                    edits.append(
                        _SpanEdit(
                            start=start,
                            end=end,
                            replacement=after_expr,
                            fix=CodeFix(
                                rule_id="DETACH_LOSS_AUGASSIGN",
                                line_no=val.lineno,
                                end_line_no=val.end_lineno,
                                before=before_expr,
                                after=after_expr,
                                explanation=t("fix_rule_DETACH_LOSS_AUGASSIGN", lang=lang),
                            ),
                        )
                    )

        # 4. ADD_NO_GRAD_EVAL
        if has_torch and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_low = node.name.lower()
            if (
                any(tok in fn_low for tok in _EVAL_FUNC_HINTS)
                and not _function_has_no_grad(node)
                and not _function_has_training_ops(node)
                and _function_uses_torch_model(node)
            ):
                insert_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
                line_idx = insert_line - 1
                raw_line = lines[line_idx] if 0 <= line_idx < len(lines) else ""
                indent = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
                insert_pos = offsets[line_idx]
                decorator_line = f"{indent}@torch.inference_mode()\n"
                edits.append(
                    _SpanEdit(
                        start=insert_pos,
                        end=insert_pos,
                        replacement=decorator_line,
                        fix=CodeFix(
                            rule_id="ADD_NO_GRAD_EVAL",
                            line_no=insert_line,
                            end_line_no=insert_line,
                            before=raw_line.strip(),
                            after=f"@torch.inference_mode() + {raw_line.strip()}",
                            explanation=t("fix_rule_ADD_NO_GRAD_EVAL", lang=lang),
                        ),
                    )
                )

    # 5. GRAD_CKPT_USE_CACHE & EMPTY_CACHE_IN_LOOP
    for stmt, obj_expr in _collect_grad_ckpt_stmts(tree):
        line_idx = stmt.lineno - 1
        if not (0 <= line_idx < len(lines)) or obj_expr.end_lineno is None or obj_expr.end_col_offset is None:
            continue
        o_start = _ast_pos_to_index(lines, offsets, obj_expr.lineno, obj_expr.col_offset)
        o_end = _ast_pos_to_index(lines, offsets, obj_expr.end_lineno, obj_expr.end_col_offset)
        obj_src = source[o_start:o_end].strip()
        if not obj_src or "\n" in obj_src:
            continue
        raw_line = lines[line_idx]
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        insert_pos = offsets[line_idx]
        cache_line = f"{indent}{obj_src}.config.use_cache = False\n"
        edits.append(
            _SpanEdit(
                start=insert_pos,
                end=insert_pos,
                replacement=cache_line,
                fix=CodeFix(
                    rule_id="GRAD_CKPT_USE_CACHE",
                    line_no=stmt.lineno,
                    end_line_no=stmt.lineno,
                    before=raw_line.strip(),
                    after=f"{obj_src}.config.use_cache = False",
                    explanation=t("fix_rule_GRAD_CKPT_USE_CACHE", lang=lang),
                ),
            )
        )

    for stmt in _collect_empty_cache_in_loops(tree):
        if stmt.end_lineno is None:
            continue
        s_idx = stmt.lineno - 1
        e_idx = stmt.end_lineno - 1
        if not (0 <= s_idx == e_idx < len(lines)):
            continue
        raw_line = lines[s_idx]
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
        start = offsets[s_idx]
        end = offsets[s_idx] + len(raw_line)
        nl = "\n" if raw_line.endswith("\n") else ""
        comment_line = f"{indent}# [gpudoc] removed per-step torch.cuda.empty_cache() (hurts speed without lowering peak VRAM){nl}"
        edits.append(
            _SpanEdit(
                start=start,
                end=end,
                replacement=comment_line,
                fix=CodeFix(
                    rule_id="EMPTY_CACHE_IN_LOOP",
                    line_no=stmt.lineno,
                    end_line_no=stmt.end_lineno,
                    before=raw_line.strip(),
                    after=comment_line.strip(),
                    explanation=t("fix_rule_EMPTY_CACHE_IN_LOOP", lang=lang),
                ),
            )
        )

    patched, pass1_fixes = _apply_span_edits(source, edits)

    # Pass 2: EVAL_LOOP_NO_GRAD on mixed train+eval functions (run after inline edits so offsets never collide)
    pass2_fixes: list[CodeFix] = []
    if has_torch:
        tree2 = ast.parse(patched)
        lines2, offsets2 = _build_line_offsets(patched)
        loop_edits: list[_SpanEdit] = []
        for fn in ast.walk(tree2):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and _function_has_training_ops(fn):
                for loop in _collect_eval_loops_after_eval(fn.body):
                    if loop.end_lineno is None:
                        continue
                    s_idx = loop.lineno - 1
                    e_idx = loop.end_lineno - 1
                    if not (0 <= s_idx <= e_idx < len(lines2)):
                        continue
                    block_start = offsets2[s_idx]
                    block_end = offsets2[e_idx] + len(lines2[e_idx])
                    first_line = lines2[s_idx]
                    indent = first_line[: len(first_line) - len(first_line.lstrip(" \t"))]
                    indented_body = "".join(
                        ("    " + ln) if ln.strip() else ln
                        for ln in lines2[s_idx : e_idx + 1]
                    )
                    if not indented_body.endswith("\n"):
                        indented_body += "\n"
                    replacement = f"{indent}with torch.inference_mode():\n{indented_body}"
                    loop_edits.append(
                        _SpanEdit(
                            start=block_start,
                            end=block_end,
                            replacement=replacement,
                            fix=CodeFix(
                                rule_id="EVAL_LOOP_NO_GRAD",
                                line_no=loop.lineno,
                                end_line_no=loop.end_lineno,
                                before=first_line.strip(),
                                after=f"with torch.inference_mode(): {first_line.strip()}",
                                explanation=t("fix_rule_EVAL_LOOP_NO_GRAD", lang=lang),
                            ),
                        )
                    )
        if loop_edits:
            patched, pass2_fixes = _apply_span_edits(patched, loop_edits)

    all_fixes = pass1_fixes + extra_fixes + pass2_fixes
    if not all_fixes:
        return source, [], ""

    # Verify syntax integrity of patched output
    ast.parse(patched)

    fixes = sorted(all_fixes, key=lambda f: (f.line_no, f.rule_id))
    diff_lines = list(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile=f"a/{file_label}",
            tofile=f"b/{file_label}",
        )
    )
    return patched, fixes, "".join(diff_lines)


def _is_oom_report(run_report) -> bool:
    if run_report.oom_report and run_report.oom_report.get("oom_detected"):
        return True
    return False


def fix_script(
    script_path: str,
    apply: bool = False,
    output_path: Optional[str] = None,
    verify: bool = False,
    device_index: int = 0,
    lang: str = "en",
    python_exe: Optional[str] = None,
) -> FixReport:
    """Inspect a Python script, generate AST patches, optionally write them, and optionally verify live."""
    target = Path(script_path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Script not found: {target}")

    original = target.read_text(encoding="utf-8")
    patched, fixes, diff_text = analyze_and_patch_source(original, file_label=target.name, lang=lang)

    verification: Optional[FixVerification] = None
    if verify:
        from gpudoc.runner import run_monitored

        py = python_exe or sys.executable
        before_rep = run_monitored([py, str(target)], device_index=device_index)
        before_oom = _is_oom_report(before_rep)

        if patched != original:
            fd, tmp_name = tempfile.mkstemp(prefix=".gpudoc_verify_", suffix=".py", dir=str(target.parent))
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                tmp_path.write_text(patched, encoding="utf-8")
                after_rep = run_monitored([py, str(tmp_path)], device_index=device_index)
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            after_oom = _is_oom_report(after_rep)
        else:
            after_rep = before_rep
            after_oom = before_oom

        improved = (
            (before_oom and not after_oom)
            or (before_rep.exit_code != 0 and after_rep.exit_code == 0)
            or (before_rep.peak_vram_mb > 0 and after_rep.peak_vram_mb < before_rep.peak_vram_mb * 0.9)
        )
        verification = FixVerification(
            before_exit_code=before_rep.exit_code,
            after_exit_code=after_rep.exit_code,
            before_oom=before_oom,
            after_oom=after_oom,
            before_peak_mb=before_rep.peak_vram_mb,
            after_peak_mb=after_rep.peak_vram_mb,
            before_duration_s=before_rep.duration_s,
            after_duration_s=after_rep.duration_s,
            improved=improved,
        )

    backup_path: Optional[str] = None
    written_output: Optional[str] = None
    applied_flag = False

    if fixes:
        if output_path:
            out_file = Path(output_path).resolve()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(patched, encoding="utf-8")
            written_output = str(out_file)
        elif apply:
            bak_file = Path(f"{target}.bak")
            shutil.copy2(target, bak_file)
            target.write_text(patched, encoding="utf-8")
            backup_path = str(bak_file)
            applied_flag = True

    return FixReport(
        target_path=str(target),
        fixes=fixes,
        original_source=original,
        patched_source=patched,
        diff_text=diff_text,
        applied=applied_flag,
        backup_path=backup_path,
        output_path=written_output,
        verification=verification,
    )


_IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    "build",
    "dist",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}


def fix_directory(
    dir_path: str,
    apply: bool = False,
    lang: str = "en",
) -> DirFixReport:
    """Recursively scan all ``*.py`` files inside ``dir_path`` for PyTorch OOM/perf anti-patterns."""
    root = Path(dir_path).resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Directory not found: {root}")

    py_files: list[Path] = []
    for cur_dir, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _IGNORE_DIRS and not d.startswith("."))
        for fname in sorted(files):
            if fname.endswith(".py"):
                py_files.append(Path(cur_dir) / fname)

    reports: list[FixReport] = []
    skipped: list[tuple[str, str]] = []
    total_fixes = 0

    for py_file in py_files:
        rel = str(py_file.relative_to(root))
        try:
            rep = fix_script(str(py_file), apply=apply, verify=False, lang=lang)
        except (SyntaxError, UnicodeDecodeError) as exc:
            skipped.append((rel, str(exc)))
            continue
        if rep.fixes:
            reports.append(rep)
            total_fixes += len(rep.fixes)

    return DirFixReport(
        root_path=str(root),
        scanned_files=len(py_files),
        files_with_issues=len(reports),
        total_fixes=total_fixes,
        applied=apply and total_fixes > 0,
        skipped_syntax_errors=skipped,
        reports=reports,
    )
