"""Generate crisp dark-terminal demo GIF (assets/demo.gif) for README."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:
    from gpudoc import __version__ as _GPUDOC_VERSION
except Exception:
    _GPUDOC_VERSION = "2.3.0"

W, H = 960, 560
BG = (13, 17, 23)
CHROME = (22, 27, 34)
BORDER = (48, 54, 61)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
CYAN = (88, 166, 255)
GREEN = (63, 185, 80)
RED = (248, 81, 73)
YELLOW = (210, 153, 34)


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_CMD = _load_font(17)
FONT_BODY = _load_font(15)
FONT_SMALL = _load_font(13)


def _draw_window(step_label: str, cmd_text: str, lines: list[tuple[tuple[int, int, int], str]], footer: str) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Outer frame & macOS/Terminal titlebar
    draw.rounded_rectangle([(12, 12), (W - 12, H - 12)], radius=12, fill=BG, outline=BORDER, width=2)
    draw.rounded_rectangle([(12, 12), (W - 12, 50)], radius=12, fill=CHROME)
    draw.rectangle([(12, 36), (W - 12, 50)], fill=CHROME)
    draw.line([(12, 50), (W - 12, 50)], fill=BORDER, width=1)

    for idx, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        cx = 34 + idx * 20
        draw.ellipse([(cx - 6, 25), (cx + 6, 37)], fill=col)

    draw.text((112, 22), f"gpudoc v{_GPUDOC_VERSION}  —  {step_label}", font=FONT_SMALL, fill=MUTED)

    # Prompt line
    y = 70
    draw.text((30, y), "$", font=FONT_CMD, fill=GREEN)
    draw.text((50, y), cmd_text, font=FONT_CMD, fill=CYAN)
    y += 34
    draw.line([(28, y), (W - 28, y)], fill=(33, 38, 45), width=1)
    y += 14

    for col, txt in lines:
        draw.text((30, y), txt, font=FONT_BODY, fill=col)
        y += 23
        if y > H - 56:
            break

    # Footer pill
    draw.line([(12, H - 44), (W - 12, H - 44)], fill=BORDER, width=1)
    draw.text((30, H - 35), footer, font=FONT_SMALL, fill=MUTED)
    return img


def main() -> None:
    slides = [
        (
            "Step 1/4: Pinpoint OOM Code Line (Zero-Invasion)",
            "gpudoc run examples/leaky_oom_demo.py",
            [
                (MUTED, "step=0   allocated=104.1 MiB  ->  step=40  allocated=2024.2 MiB"),
                (RED, "torch.OutOfMemoryError: CUDA out of memory."),
                (TEXT, ""),
                (RED, "+-- OOM Post-Mortem Coroner -- Crash Root Cause -------------------------+"),
                (YELLOW, "| Cause: Autograd graph leak (appending tensor without .item())          |"),
                (CYAN, "| 1. examples/leaky_oom_demo.py:21 in train_with_leak() (2136 MiB, 134x) |"),
                (MUTED, "|     20 |   for step in range(200):                                     |"),
                (RED, "|   > 21 |     out = model(x)                                            |"),
                (MUTED, "|     24 |     loss_history.append(loss)   <-- retains autograd graph!   |"),
                (GREEN, "| Next: run `gpudoc fix examples/leaky_oom_demo.py --verify`             |"),
                (RED, "+------------------------------------------------------------------------+"),
            ],
            "Zero code edits required  |  Verified on NVIDIA RTX 3060 12GB",
            2800,
        ),
        (
            "Step 2/4: AST Auto-Surgeon + Live Before/After Verification",
            "gpudoc fix examples/leaky_oom_demo.py --verify",
            [
                (CYAN, "+-- gpudoc fix -- Automated OOM Code Surgeon ----------------------------+"),
                (YELLOW, "| Rule: DETACH_LOSS_APPEND   Line 24: loss  ->  loss.item()              |"),
                (CYAN, "+------------------------------------------------------------------------+"),
                (RED, "-        loss_history.append(loss)"),
                (GREEN, "+        loss_history.append(loss.item())"),
                (TEXT, ""),
                (GREEN, "+-- Live Before vs After Verification -----------------------------------+"),
                (RED, "| Before: exit=1 | OOM   | Peak VRAM 3414.4 MiB | Time 4.64s             |"),
                (GREEN, "| After:  exit=0 | OK    | Peak VRAM 1398.1 MiB | Time 5.36s (200 steps) |"),
                (GREEN, "| Verified: OOM eliminated and stability improved!                       |"),
                (GREEN, "+------------------------------------------------------------------------+"),
            ],
            "Comments & formatting preserved via AST  |  Auto .bak backup on --apply",
            3200,
        ),
        (
            "Step 3/4: One-Click Optimal LLM Launcher (RTX 3060 12GB)",
            "gpudoc launch deepseek-r1-14b --offline",
            [
                (CYAN, "Target: DeepSeek-R1-Distill-Qwen-14B (14.77B) | Usable: 10.9 / 12.0 GB"),
                (TEXT, ""),
                (TEXT, "  Engine         Quant      Safe Ctx   GPU Offload   Notes"),
                (TEXT, "  ----------------------------------------------------------------------"),
                (GREEN, "* ollama         Q4_K_M     8,192      100% (auto)   All 48 layers on GPU"),
                (TEXT, "  llama-server   Q4_K_M     8,192      100% (49)     All 48 layers on GPU"),
                (MUTED, "  vllm           4bit-bnb   8,192      100% (all)    88% VRAM budget"),
                (TEXT, ""),
                (CYAN, "Recommended Command (Copy-Ready):"),
                (GREEN, "OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama run deepseek-r1:14b"),
                (MUTED, "Supports partial -ngl offload automatically when VRAM is tighter."),
            ],
            "Zero-download config.json estimator  |  Ollama / llama-server / vLLM",
            2600,
        ),
        (
            "Step 4/4: Interactive VRAM Cockpit + Timeline Microscope + MCP",
            "gpudoc ui   |   gpudoc run --trace train.py   |   gpudoc serve",
            [
                (CYAN, "GPU 0: NVIDIA GeForce RTX 3060 (WDDM)       CPU [==        ]  8.5%"),
                (GREEN, "VRAM   [===               ] 1118 / 12288 MiB   (Free 11170 MiB)"),
                (TEXT, ""),
                (TEXT, "   PID   Process                  Dedicated   Shared   Tag"),
                (RED, "  9912   wallpaper64.exe           88.9 MiB   1.0 MiB  ASSASSIN  (auto-pause)"),
                (YELLOW, "  7064   GameViewerServer.exe     974.5 MiB  15.1 MiB  APP       (streaming)"),
                (CYAN, "  1120   dwm.exe                  488.2 MiB   4.7 MiB  SYSTEM"),
                (TEXT, ""),
                (GREEN, "Also included:"),
                (TEXT, "  * `gpudoc trace`: Offline interactive HTML5 <canvas> VRAM microscope"),
                (TEXT, "  * `gpudoc shield`: Anti-OOM airbag + Feishu/DingTalk/Discord webhooks"),
                (TEXT, "  * `gpudoc mcp`: 7 native MCP tools for Cursor / Claude / Antigravity"),
            ],
            "pip install git+https://github.com/yunshen0126/gpudoc.git  |  github.com/yunshen0126/gpudoc",
            3000,
        ),
    ]

    frames = []
    durations = []
    for title, cmd, body, foot, ms in slides:
        frames.append(_draw_window(title, cmd, body, foot))
        durations.append(ms)

    out_gif = Path(__file__).resolve().parent.parent / "assets" / "demo.gif"
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"WROTE {out_gif} ({out_gif.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
