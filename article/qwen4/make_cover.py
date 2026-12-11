"""16:9 cover image for the LinkedIn article: the three engines' Qwen4 decode speeds (log scale)."""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def tps(path, run):
    return json.loads((ROOT / path).read_text())["runs"][run]["decode_tok_per_s"]


rows = [("llama.cpp", "attention on the GPU, experts in RAM",
         tps("results/llamacpp-rtx2070/Qwen4-35B-A3B__llamacpp-fit.json", "single"), GREEN),
        ("LiteRT-LM", "Google's on-device runtime, CPU",
         tps("results/litert-rtx2070/Qwen4-35B-A3B__litert-cpu.json", "single"), ORANGE),
        ("AirLLM", "weights streamed from the SSD layer by layer",
         tps("results/local-rtx2070/Qwen4-35B-A3B__4bit-2d__nogc.json", "warm"), BLUE)]
plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(12, 6.75), dpi=160, facecolor=SURFACE)
fig.text(0.06, 0.88, "Qwen4-35B-A3B on an 8 GB laptop GPU", fontsize=34, weight="bold", color=INK, va="top")
fig.text(0.06, 0.775, "Decode speed, tokens/s (log scale) · RTX 2070 Max-Q, 31 GB RAM · same prompt", fontsize=16,
         color=INK2, va="top")
ax = fig.add_axes((0.06, 0.15, 0.88, 0.54), facecolor=SURFACE)
ax.set_xlim(0, 1)
ax.set_ylim(0, 3)
ax.axis("off")
LO, HI = 0.03, 60.0


def frac(v):  # log-scale position of v between LO and HI, as a fraction of the axis
    return math.log10(v / LO) / math.log10(HI / LO)


def num(v):
    return f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 1 else f"{v:.3f}"


fig.canvas.draw()
r = fig.canvas.get_renderer()
for i, (name, how, v, c) in enumerate(rows):
    y = 2 - i  # row band [y, y+1): label line on top, bar below
    t = ax.text(0, y + 0.66, name, fontsize=21, weight="bold", color=INK, va="baseline")
    x1 = ax.transAxes.inverted().transform(t.get_window_extent(r))[1][0]
    ax.text(x1 + 0.015, y + 0.66, how, fontsize=14, color=INK2, va="baseline")
    ax.barh(y + 0.3, frac(v), left=0, height=0.34, color=c)
    ax.text(frac(v) + 0.012, y + 0.3, num(v), fontsize=22, weight="bold", color=INK, va="center")
ratio = rows[0][2] / rows[2][2]
fig.text(0.06, 0.06, f"Same model, same laptop: {ratio:,.0f}× between the fastest and the slowest engine",
         fontsize=15, color=MUTED, va="bottom")
out = Path(__file__).with_name("cover.png")
fig.savefig(out, dpi=160, facecolor=SURFACE)
print(out)
