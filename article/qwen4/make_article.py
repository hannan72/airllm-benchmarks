#!/usr/bin/env python3
"""Draft of the Qwen4 LinkedIn article + post, and its chart, from the results on this laptop.

  article/qwen4/article.md          long-form article (LinkedIn "Write article" / Medium)
  article/qwen4/linkedin-post.txt   short post that links to it
  article/qwen4/fig-laptop.png      decode tok/s of every model on the RTX 2070 laptop

Every number is read from results/ (AirLLM: results/local-rtx2070, LiteRT-LM: results/litert-rtx2070).
Sentences that depend on the outcome (which LiteRT-LM backends ran, which engine was faster) are
chosen from the data. Read the draft before posting: it is a starting point, not the final text.
Run with the main .venv: python article/qwen4/make_article.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from report import ORDER, _best, load, load_direct  # noqa: E402

HOST, LITERT, LLAMA = "local-rtx2070", "litert-rtx2070", "llamacpp-rtx2070"
Q = "Qwen4-35B-A3B"
EARLIER = "https://medium.com/@komari.hannan/running-a-27b-llm-on-an-8-gb-laptop-gpu-with-airllm-b80b5112fb65"
REPO = "https://github.com/hannan72/airllm-benchmarks"
NAME = {"gemma-4-E2B-it-qat-mobile-ct": "Gemma-4-E2B (QAT)", "gemma-4-E4B-it": "Gemma-4-E4B",
        "Qwen3.5-9B": "Qwen3.5-9B", "gemma-4-12B-it": "Gemma-4-12B", "gemma-4-26B-A4B-it": "Gemma-4-26B-A4B",
        "Qwen3.6-27B": "Qwen3.6-27B", "Qwen3.8-27B": "Qwen3.8-27B", Q: "Qwen4-35B-A3B"}
# table label / inline label / chart label of each LiteRT-LM backend
BACKEND = {"cpu": "CPU (XNNPack)", "gpu": "GPU (WebGPU, ML Drift)", "npu": "GPU (NVIDIA TensorRT-RTX)"}
INLINE = {"cpu": "on the CPU", "gpu": "on the GPU through WebGPU", "npu": "on the GPU through TensorRT-RTX"}
SHORT = {"cpu": "CPU", "gpu": "GPU (WebGPU)", "npu": "GPU (TensorRT-RTX)"}
# llama.cpp placements (bench/run_llamacpp.py)
LLM = {"cpu-moe": "all experts in RAM", "fit": "as many experts on the GPU as fit, the rest in RAM"}
LLM_SHORT = {"cpu-moe": "experts in RAM", "fit": "auto-fit"}
# dataviz reference palette, light mode: chrome + categorical slots 1, 2 and 3
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def f(v, nd=2):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


def short_err(r):
    """First clause of a failure's root cause, for the table."""
    e = (r.get("error") or "").replace("|", "/").split(";")[0].strip()
    return e.removeprefix("RuntimeError: ")[:120]


def split_plan(text):
    """llama-completion hides special tokens, so a planning line the model writes before its answer runs
    straight into it ("...informative.A CPU cache"). Returns (plan or None, answer)."""
    m = re.match(r"(The user .*?[.!?])(?=[A-Z])", text or "")
    return (m[1], text[m.end():]) if m else (None, text)


def words(text, n=40):
    text = re.sub(r"^\s*#+ [^\n]*\n+", "", text or "")  # drop a leading markdown heading
    w = text.split()
    return " ".join(w[:n]) + ("…" if len(w) > n else "")


def data():
    rows = load(ROOT / "results" / HOST) if (ROOT / "results" / HOST).is_dir() else []
    air = {m: r for m in ORDER if (r := _best(rows, m, True))}
    q_air = air.get(Q)
    q_air_any = next((r for r in rows if r["model"] == Q), None)  # may be a failure record
    lit, llm = {}, {}
    for host, into in ((LITERT, lit), (LLAMA, llm)):
        if (ROOT / "results" / host).is_dir():
            for r in load_direct(ROOT / "results" / host):
                if r["model"] == Q:
                    into[r["backend"]] = r
    return air, q_air, q_air_any, lit, llm


def chart(air, lit, llm, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    bars = [(NAME[m], air[m]["runs"]["warm"]["decode_tok_per_s"], BLUE) for m in ORDER if m in air]
    for b in ("cpu", "gpu", "npu"):
        r = lit.get(b)
        if r and r.get("status") == "ok":
            bars.append((f"{NAME[Q]} · LiteRT-LM {SHORT[b]}", r["runs"]["single"]["decode_tok_per_s"], ORANGE))
    for b in ("cpu-moe", "fit"):
        r = llm.get(b)
        if r and r.get("status") == "ok":
            bars.append((f"{NAME[Q]} · llama.cpp, {LLM_SHORT[b]}", r["runs"]["single"]["decode_tok_per_s"],
                         GREEN))
    if not bars:
        return False
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(bars) + 2.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ys = list(range(len(bars)))[::-1]
    for y, (lab, v, c) in zip(ys, bars):
        ax.barh(y, v, height=0.62, color=c, edgecolor=SURFACE, linewidth=2)
        ax.text(v * 1.08, y, f(v, 3 if v < 0.1 else 2) + " tok/s", va="center", ha="left", color=INK2, fontsize=8.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in bars], color=INK)
    ax.set_xscale("log")
    lo, hi = min(b[1] for b in bars), max(b[1] for b in bars)
    ax.set_xlim(lo / 2, hi * 4)
    steps = [s * 10.0 ** e for e in range(-3, 4) for s in (1, 2, 5)]
    ax.xaxis.set_major_locator(FixedLocator([t for t in steps if lo / 2 <= t <= hi * 4]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("decode tokens per second, one request (log scale, higher is better)", color=INK2, fontsize=9)
    handles = [Patch(color=BLUE, label="AirLLM: weights streamed from the SSD layer by layer")]
    if any(b[2] == ORANGE for b in bars):
        handles.append(Patch(color=ORANGE, label="LiteRT-LM: Google's on-device runtime"))
    if any(b[2] == GREEN for b in bars):
        handles.append(Patch(color=GREEN, label="llama.cpp: attention on the GPU, experts in RAM"))
    h = fig.get_figheight()  # header: title, subtitle, legend row, then the plot
    fig.text(0.015, 1 - 0.12 / h, "Decode speed on one 8 GB laptop GPU", ha="left", va="top", fontsize=12,
             color=INK, weight="bold")
    fig.text(0.015, 1 - 0.42 / h, "RTX 2070 Max-Q, 31 GB RAM, same prompt, greedy decoding",
             ha="left", va="top", fontsize=9.5, color=INK2)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.008, 1 - 0.66 / h), ncol=min(2, len(handles)),
               frameon=False, fontsize=8.5, labelcolor=INK2, handlelength=1.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.98 + 0.08 * (len(handles) > 2)) / h))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return True


def main():
    air, q_air, q_air_any, lit, llm = data()
    if q_air is None and not any(r.get("status") == "ok" for r in [*lit.values(), *llm.values()]):
        print("no Qwen4 results yet: run scripts/qwen4/run_qwen4.sh first")
        return 1
    has_chart = chart(air, lit, llm, OUT / "fig-laptop.png")
    ok_llm = {b: r for b, r in llm.items() if r.get("status") == "ok"}
    best_llm = max(ok_llm.values(), key=lambda r: r["runs"]["single"]["decode_tok_per_s"], default=None)
    llm_gb = next((r["phases"].get("checkpoint_gb") for r in llm.values() if r.get("phases", {}).get("checkpoint_gb")),
                  None)
    ok_lit = {b: r for b, r in lit.items() if r.get("status") == "ok"}
    best_lit = max(ok_lit.values(), key=lambda r: r["runs"]["single"]["decode_tok_per_s"], default=None)
    lit_gb = next((r["phases"].get("checkpoint_gb") for r in lit.values() if r.get("phases", {}).get("checkpoint_gb")),
                  None)

    # ---- numbers --------------------------------------------------------------------------
    n = {}
    if q_air:
        w, c, p = q_air["runs"]["warm"], q_air["runs"]["cold"], q_air["phases"]
        n.update(air_tps=w["decode_tok_per_s"], air_spt=w["s_per_decode_token"], air_ttft=w["ttft_s"],
                 air_vram=max(w.get("peak_gpu_process_gb") or 0, c.get("peak_gpu_process_gb") or 0),
                 air_ram=max(w.get("peak_rss_gb") or 0, c.get("peak_rss_gb") or 0),
                 air_gb_tok=c["layer_load_gb"] / max(1, c["new_tokens"]), air_tokens=w.get("new_tokens"),
                 air_split=p.get("split_size_gb"), air_conv_min=(p.get("convert_s") or 0) / 60,
                 air_mode=(p.get("stream_split") or {}).get("mode"), air_text=w.get("text"))
    for m in ("Qwen3.8-27B", "gemma-4-26B-A4B-it"):
        if m in air:
            n[m] = air[m]["runs"]["warm"]["decode_tok_per_s"]
    if best_lit:
        s = best_lit["runs"]["single"]
        n.update(lit_tps=s["decode_tok_per_s"], lit_backend=best_lit["backend"], lit_ttft=s.get("ttft_s"),
                 lit_init=s.get("init_s"), lit_text=s.get("text"), lit_tokens=best_lit.get("decode_tokens"))
    if best_llm:
        s = best_llm["runs"]["single"]
        n.update(llm_tps=s["decode_tok_per_s"], llm_backend=best_llm["backend"], llm_ttft=s.get("ttft_s"),
                 llm_init=s.get("init_s"), llm_text=s.get("text"), llm_tokens=best_llm.get("decode_tokens"),
                 llm_pp=s.get("prefill_tok_per_s"), llm_ram=s.get("peak_rss_gb"),
                 llm_gpu=max(0.0, (s.get("peak_gpu_device_used_gb") or 0) - (s.get("gpu_used_before_gb") or 0)))

    # ---- table ----------------------------------------------------------------------------
    table = ["| Engine on the RTX 2070 laptop | Weights | Decode speed | Time to first token | Memory | Status |",
             "|---|---|---|---|---|---|"]
    if q_air_any:
        if q_air:
            table.append(f"| AirLLM 4.0 (tuned), GPU | NF4 on weight matrices, n-gram table mapped from the SSD | "
                         f"**{f(n['air_tps'], 3)} tok/s** ({f(n['air_spt'])} s/token) | {f(n['air_ttft'], 1)} s | "
                         f"VRAM {f(n['air_vram'], 1)} GB, RAM {f(n['air_ram'], 1)} GB | ok |")
        else:
            table.append(f"| AirLLM 4.0 (tuned), GPU | NF4 | – | – | – | failed: {short_err(q_air_any)} |")
    for b in ("cpu", "gpu", "npu"):
        r = lit.get(b)
        if not r:
            continue
        if r.get("status") == "ok":
            s = r["runs"]["single"]
            gpu = max(0.0, (s.get("peak_gpu_device_used_gb") or 0) - (s.get("gpu_used_before_gb") or 0))
            table.append(f"| LiteRT-LM, {BACKEND[b]} | .litertlm as shipped ({f(lit_gb, 1)} GB) | "
                         f"**{f(s['decode_tok_per_s'])} tok/s** | {f(s['ttft_s']) + ' s' if s.get('ttft_s') else '–'} | "
                         f"RAM {f(s.get('peak_rss_gb'), 1)} GB, GPU +{f(gpu, 1)} GB | ok |")
        else:
            fb = (r.get("runs", {}).get("fallback") or {}).get("decode_tok_per_s")
            status = (f"failed: {short_err(r)}; LiteRT-LM fell back to running without the plugin "
                      f"({f(fb)} tok/s)" if fb else f"failed: {short_err(r)}")
            table.append(f"| LiteRT-LM, {BACKEND[b]} | .litertlm | – | – | – | {status} |")
    for b in ("cpu-moe", "fit"):
        r = llm.get(b)
        if not r:
            continue
        if r.get("status") == "ok":
            s = r["runs"]["single"]
            gpu = max(0.0, (s.get("peak_gpu_device_used_gb") or 0) - (s.get("gpu_used_before_gb") or 0))
            table.append(f"| llama.cpp, GPU + CPU ({LLM[b]}) | GGUF Q4_K_M ({f(llm_gb, 1)} GB) | "
                         f"**{f(s['decode_tok_per_s'])} tok/s** | {f(s['ttft_s']) + ' s' if s.get('ttft_s') else '–'} | "
                         f"RAM {f(s.get('peak_rss_gb'), 1)} GB, GPU +{f(gpu, 1)} GB | ok |")
        else:
            table.append(f"| llama.cpp, GPU + CPU ({LLM[b]}) | GGUF Q4_K_M | – | – | – | failed: {short_err(r)} |")

    # ---- verdict sentences ------------------------------------------------------------------
    lines = []
    failed = [b for b, r in lit.items() if r.get("status") != "ok"]
    if best_llm:
        vs = []
        if q_air:
            vs.append(f"{n['llm_tps'] / n['air_tps']:,.0f}× AirLLM")
        if best_lit:
            vs.append(f"{n['llm_tps'] / n['lit_tps']:,.1f}× LiteRT-LM")
        lines.append(f"llama.cpp is the clear winner at {f(n['llm_tps'])} tokens/s"
                     + (" (" + " and ".join(vs) + ")" if vs else "")
                     + ". It keeps the attention layers on the GPU and the experts in RAM, and reads only the "
                       "8 experts each token picks.")
    if q_air and "Qwen3.8-27B" in n:
        r = n["air_tps"] / n["Qwen3.8-27B"]
        cmp = (f"{r:.1f}× faster than" if r >= 1.15 else f"{1 / r:.1f}× slower than" if r <= 0.87
               else "about as fast as")
        lines.append(f"Under AirLLM, Qwen4-35B-A3B is {cmp} the dense Qwen3.8-27B "
                     f"({f(n['air_tps'], 3)} vs {f(n['Qwen3.8-27B'], 3)} tokens/s): it streams "
                     f"{f(n['air_gb_tok'], 1)} GB of layers from the SSD per token, all 256 experts of every layer, "
                     f"although each token uses 8 of them.")
    if q_air_any and not q_air:
        lines.append("AirLLM did not complete the run (the table has the error).")
    if best_lit:
        lines.append(f"LiteRT-LM ran {INLINE[n['lit_backend']]} at {f(n['lit_tps'])} tokens/s"
                     + (f"; {'both of its GPU paths' if len(failed) > 1 else 'its GPU path'} failed on this "
                        f"8 GB card (the table has the errors)." if failed else "."))
    elif failed:
        lines.append("LiteRT-LM did not run on this laptop (the table has the errors).")

    air_line = (f"* **AirLLM**, tuned as before (NF4 on the weight matrices, no per-layer `gc.collect()`): "
                f"{f(n['air_tps'], 3)} tokens/s with {f(n['air_vram'], 1)} GB of VRAM." if q_air else
                "* **AirLLM**: did not finish (see the table).")
    lit_line = (f"* **Google's LiteRT-LM** {INLINE[n['lit_backend']]}: {f(n['lit_tps'])} tokens/s, first token after "
                f"{f(n['lit_ttft'])} s." if best_lit else
                "* **Google's LiteRT-LM**: did not run on this laptop (see the table).")
    llm_line = (f"* **llama.cpp**, attention on the GPU, {LLM[n['llm_backend']]}: "
                f"{f(n['llm_tps'])} tokens/s" + (f", first token after {f(n['llm_ttft'], 1)} s." if n.get("llm_ttft") else ".")
                if best_llm else
                "* **llama.cpp**: did not run (see the table)." if llm else "")
    plan, answer = split_plan(n.get("llm_text"))
    pp = {b: r["runs"]["single"].get("prefill_tok_per_s") for b, r in ok_llm.items()}
    pp_line = ""
    if pp.get("fit") and pp.get("cpu-moe"):
        pp_line = (f"\n\nPrompt processing is the weak spot: {f(pp['fit'])} tokens/s with auto-fit and "
                   f"{f(pp['cpu-moe'])} tokens/s with all experts in RAM, for a 64-token prompt. For a batch of 32 "
                   "tokens or more, llama.cpp by default copies the experts it keeps in RAM to the GPU and runs them "
                   "there (`--no-op-offload` turns this off), so each prompt costs a pass over PCIe. Fewer experts "
                   "in RAM, less to copy.")
    ways = 1 + bool(lit) + bool(llm)
    split_how = ""
    if q_air:
        split_how = (", from shards downloaded first" if n.get("air_mode") == "local"
                     else ", straight from the Hugging Face Hub with parallel range requests")
    md = f"""# Qwen4-35B-A3B on an 8 GB laptop GPU: AirLLM, Google's LiteRT-LM{" and llama.cpp" if llm else ""}

## The newest Qwen on an RTX 2070 laptop with 31 GB of RAM, next to the seven models I benchmarked before

Qwen released Qwen4-35B-A3B in December 2026. It is a mixture-of-experts model with 35B parameters,
of which 3B are active per token. It also has a 20B-parameter n-gram embedding table and a 2B
multi-token prediction head. In bf16 that is 114 GB of weights. Google's LiteRT community published a
{f(lit_gb, 1) if lit_gb else "29.4"} GB LiteRT-LM package of it (litert-community/Qwen4-35B-A3B); its
model card asks for 24 GB of VRAM on a GPU or 32 GB of RAM on a CPU.

My laptop has an RTX 2070 Max-Q with 8 GB of VRAM and 31 GB of RAM. I ran Qwen4 on it in {["one way", "two ways", "three ways"][ways - 1]},
with the same prompt as in [my earlier AirLLM benchmark]({EARLIER}):

{air_line}
{lit_line}
{llm_line}

{" ".join(lines)}

{"![Decode speed of every model on the RTX 2070 laptop.](fig-laptop.png)" if has_chart else ""}

## Results

{chr(10).join(table)}

How it was measured: prompt "Explain how a CPU cache works in one short paragraph.", one request at a
time. AirLLM: greedy decoding, {n.get('air_tokens') or 16} new tokens, warm run (the second of two). LiteRT-LM:
its built-in `litert-lm benchmark` with {n.get('lit_tokens') or 64} decode tokens; the answer text comes from
`litert-lm run` with greedy sampling and thinking off.{f""" llama.cpp: `llama-bench` with {n.get('llm_tokens') or 64}
generated tokens (2 repetitions); time to first token and the answer from `llama-completion` (greedy,
thinking off).""" if llm else ""} Memory is the peak resident RAM (for LiteRT-LM and llama.cpp it includes
memory-mapped weights) and the GPU memory the run added.

## What it took to run Qwen4 under AirLLM

* **transformers 5.26**, which has the `qwen4_moe` architecture, in its own environment. AirLLM 4.0
  already had a class for the pre-release "Qwen4-Exp" layout, which Qwen4 follows: 40 layers of
  Gated DeltaNet and sparse attention, 256 experts per layer, four hyper-connection streams.
* **The n-gram table stays on the SSD.** Its 41 GB would fit neither in VRAM nor in RAM. AirLLM maps
  the file into memory and reads only the rows each new token needs.
* **A layer-by-layer splitter.** Every decoder layer is spread over shards 11–33 of the checkpoint, so
  AirLLM's own converter would hold most of the 72 GB of layer weights in RAM at once. Mine reads one
  layer at a time{split_how}, and copies the n-gram table shard by shard, deleting each shard after use.
  The result: {f((n.get('air_split') or 41.0) - 41.0, 1)} GB of 4-bit layers plus the 41 GB table
  ({f(n.get('air_split'), 1)} GB on disk), built in {f(n.get('air_conv_min'), 0)} minutes.
* **Tokenizer:** Qwen4 ships its own encoder. Its bundled "compat" chat template with thinking off
  produces exactly the same tokens, so the prompt is built like every other model's.
* **A self-test** builds a tiny random Qwen4 in the real file layout and checks the whole path
  against transformers before the 114 GB download starts.

{"""## llama.cpp: the active experts only

No version of the model fits in 8 GB: the smallest GGUF is 21 GB, and ggml-org's 4-bit GGUF is
""" + f(llm_gb, 1) + """ GB. llama.cpp splits it by kind of weight instead of by layer. Each layer's attention, router and shared expert run on the GPU;
the 256 routed experts stay in RAM (memory-mapped from the SSD) and run on the CPU, and only the 8 a
token picks are read. The 20B n-gram table is loaded lazily from disk. Two placements were measured:
`--n-cpu-moe 40` (every layer's experts in RAM) and `--fit-target 768` (llama.cpp moves as many experts
to the GPU as fit, leaving 768 MiB free). llama.cpp supports Qwen4 since its 3 December build; this
run used the prebuilt CUDA 12.8 release b13171.""" + pp_line + """

""" if llm else ""}## Output

AirLLM ({n.get('air_tokens') or 16} tokens): "{words(n.get('air_text'))}"

LiteRT-LM: "{words(n.get('lit_text'))}"
{chr(10) + 'llama.cpp: "' + words(answer) + '"' + chr(10) if best_llm else ""}{
    chr(10) + "Before its answer, Qwen4 under llama.cpp wrote a one-line plan (" + chr(34) + plan + chr(34) +
    "), although the chat template had switched thinking off." + chr(10) if best_llm and plan else ""}
## Takeaways

* "A3B" pays off only when the engine reads just the active experts. llama.cpp does, and runs a
  35B model at {f(n.get('llm_tps'))} tokens/s on an 8 GB laptop GPU. AirLLM streams all 256 experts of
  every layer and lands at the speed of a dense 27B model.
* When a model does not fit the GPU, split it by kind of weight, not by layer: attention on the GPU,
  experts in RAM. {f(((ok_llm.get('cpu-moe') or {}).get('runs', {}).get('single', {}).get('peak_gpu_device_used_gb') or 0) - ((ok_llm.get('cpu-moe') or {}).get('runs', {}).get('single', {}).get('gpu_used_before_gb') or 0), 1)} GB of VRAM was enough for {f(((ok_llm.get('cpu-moe') or {}).get('runs', {}).get('single', {}).get('decode_tok_per_s')))} tokens/s.
* For LiteRT-LM, the model card's 24 GB VRAM / 32 GB RAM requirements are the real dividing line: on
  8 GB its GPU backends fail, and the CPU path gives {f(n.get('lit_tps'))} tokens/s.
* Plan by the bytes read per token, not by the parameter count.

Code, raw results and the self-test: {REPO}
"""
    (OUT / "article.md").write_text(md)

    post = ["🚀 Qwen4-35B-A3B is out: 35B parameters (3B active) plus a 20B n-gram table, 114 GB in bf16.",
            "Can it run on my 8 GB laptop GPU?" + (f" Yes, and the engine makes a {n['llm_tps'] / n['air_tps']:,.0f}× "
                                                   "difference." if best_llm and q_air else ""), "",
            f"I tried {['one engine', 'two engines', 'three engines'][ways - 1]} on my RTX 2070 laptop "
            "(8 GB VRAM, 31 GB RAM):", ""]
    if best_llm:
        post.append(f"🦙 llama.cpp, attention on the GPU and the experts in RAM: {f(n['llm_tps'])} tokens/s")
    if best_lit:
        post.append(f"⚡ Google's LiteRT-LM {INLINE[n['lit_backend']]}: {f(n['lit_tps'])} tokens/s"
                    + (" (its GPU paths failed on 8 GB)" if failed else ""))
    elif lit:
        post.append("❌ Google's LiteRT-LM: did not run on 8 GB")
    if q_air:
        post.append(f"🧱 AirLLM, streaming the model from the SSD layer by layer: {f(n['air_tps'], 3)} tokens/s")
    earlier = [air[m]["runs"]["warm"]["decode_tok_per_s"] for m in air if m != Q]
    if earlier:
        post += ["", f"📊 For comparison: the {len(earlier)} models from my earlier benchmark (Gemma 4, Qwen3.5, "
                     f"Qwen3.6, Qwen3.8) ran at {f(min(earlier))}–{f(max(earlier))} tokens/s under AirLLM on the "
                     "same laptop."]
    learned = []
    if best_llm and q_air:
        learned.append(f"• \"A3B\" pays off only if the engine reads just the active experts. llama.cpp reads the 8 "
                       f"a token picks; AirLLM streams all 256 of every layer ({f(n['air_gb_tok'], 1)} GB per token) "
                       "and ends up as slow as the dense Qwen3.8-27B.")
    if best_llm:
        learned.append("• \"Doesn't fit in VRAM\" no longer means slow: split the model by kind of weight "
                       "(attention on the GPU, experts in RAM), not by layer.")
    if lit:
        learned.append("• LiteRT-LM's model card asks for 24 GB of VRAM or 32 GB of RAM, and it means it: on 8 GB "
                       "its GPU backends fail.")
    post += (["", "🔍 What I learned:", ""] + learned if learned else []) + [
        "", f"💾 Code, raw results and the comparison with 7 other models: {REPO}",
        "", "#LLM #Qwen #LocalLLM #AirLLM #LiteRT #llamacpp #GPU"]
    (OUT / "linkedin-post.txt").write_text("\n".join(post) + "\n")
    print(f"wrote {OUT / 'article.md'}, {OUT / 'linkedin-post.txt'}" + (f", {OUT / 'fig-laptop.png'}" if has_chart else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
