#!/usr/bin/env python
"""Benchmark Qwen4-35B-A3B with llama.cpp on this laptop: attention on the GPU, MoE experts in RAM.

The 8 GB RTX 2070 cannot hold the model (the 4-bit GGUF is 32.9 GB), so llama.cpp splits it: every
layer's attention, shared expert and router run on the GPU, the routed experts stay in RAM
(memory-mapped from the SSD) and run on the CPU, and the 20B n-gram table is read lazily from disk.
Only the 8 experts a token picks are read, unlike AirLLM, which streams all 256 experts of a layer.

Two placements are measured, one JSON each:
  cpu-moe  all experts in RAM (--n-cpu-moe 40): the least VRAM
  fit      llama.cpp's --fit-target: as many experts on the GPU as fit, with a 768 MiB margin
For each: ``llama-bench`` (prompt processing and decode tokens/s, 64 tokens, 2 repetitions) while
RAM / GPU memory are sampled; then, for the faster one, ``llama-completion`` with the same prompt as
every other run (greedy, thinking off) for the answer text, load time and time to first token.

llama.cpp is the official prebuilt CUDA 12.8 build of release b13171 (the first builds with qwen4_moe
are from 3 December 2026), installed under <work-dir>/llama.cpp. The GGUF is ggml-org's Q4_K_M
(n-gram table at IQ4_NL), deleted afterwards unless --keep. Runs from .venv-litert (psutil,
nvidia-ml-py, huggingface_hub).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from run_litert import PROMPT, env_info, run_cmd  # noqa: E402

RELEASE = "b13171"
ASSETS = [f"llama-{RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"cudart-llama-{RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz"]
REPO, QUANT = "ggml-org/Qwen4-35B-A3B-GGUF", "Q4_K_M"
MODEL = "Qwen4-35B-A3B"
N_LAYERS = 40
CONFIGS = {"cpu-moe": ["-ngl", "99", "-ncmoe", str(N_LAYERS)],  # every layer's experts in RAM
           "fit": None}  # filled per tool: llama-bench and llama-completion spell --fit differently


def flags(config, tool):
    if config == "cpu-moe":
        return CONFIGS["cpu-moe"]
    return ["-fitt", "768"] if tool == "bench" else ["-fit", "on", "-fitt", "768"]


def install(work: Path, log=print) -> Path:
    """The pinned llama.cpp CUDA build with its CUDA runtime, in <work>/llama.cpp/<release>/llama-<release>."""
    bindir = work / "llama.cpp" / RELEASE / f"llama-{RELEASE}"
    if (bindir / "llama-bench").exists() and (bindir / "libcudart.so.12").exists():
        return bindir
    dl = work / "llama.cpp" / RELEASE / "dl"
    dl.mkdir(parents=True, exist_ok=True)
    for a in ASSETS:
        f = dl / a
        if not f.exists():
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{a}"
            log(f"downloading {url}")
            urllib.request.urlretrieve(url, f.with_suffix(".part"))
            f.with_suffix(".part").rename(f)
        with tarfile.open(f) as t:
            t.extractall(dl.parent, filter="data")
    rt = dl.parent / f"cudart-llama-{RELEASE}-bin-ubuntu-cuda-12.8-x64"
    for p in rt.iterdir():
        shutil.copy2(p, bindir / p.name)
    shutil.rmtree(rt)
    shutil.rmtree(dl)
    return bindir


def download_gguf(gguf_dir: Path, log=print):
    from huggingface_hub import snapshot_download

    pattern = f"{MODEL}-{QUANT}-*.gguf"
    for attempt in range(30):
        try:
            t = time.time()
            snapshot_download(REPO, allow_patterns=[pattern], local_dir=str(gguf_dir), max_workers=8)
            parts = sorted(gguf_dir.glob(pattern))
            return parts, round(time.time() - t, 1)
        except Exception as e:  # noqa: BLE001 - network drops: snapshot_download resumes
            if attempt == 29:
                raise
            log(f"download attempt {attempt + 1} failed ({type(e).__name__}: {str(e)[:150]}); retry in 60 s")
            time.sleep(60)


def parse_bench(text):
    """tokens/s from llama-bench -o json (a JSON array printed on stdout among the log lines)."""
    m = re.search(r"^\[\s*\{.*?^\]\s*$", text, re.S | re.M)
    if not m:
        return {}
    out = {}
    for r in json.loads(m.group(0)):
        if r.get("n_gen", 0) > 0 and not r.get("n_prompt"):
            out.update(decode_tok_per_s=round(r["avg_ts"], 2), decode_stddev=round(r.get("stddev_ts", 0), 2))
        elif r.get("n_prompt", 0) > 0 and not r.get("n_gen"):
            out.update(prefill_tok_per_s=round(r["avg_ts"], 2))
        for k in ("n_gpu_layers", "n_cpu_moe", "tensor_buft_overrides", "flash_attn", "n_threads", "build_number"):
            if k in r:
                out.setdefault("bench_" + k, r[k])
    if out.get("decode_tok_per_s"):
        out["s_per_decode_token"] = round(1 / out["decode_tok_per_s"], 4)
    return out


def parse_completion(text):
    """Load time, time to first token and the answer from llama-completion's output."""
    out = {}
    m = re.search(r"load time\s*=\s*([0-9.]+) ms", text)
    if m:
        out["init_s"] = round(float(m.group(1)) / 1000, 2)
    m = re.search(r"prompt eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) tokens", text)
    if m:
        out["ttft_s"] = round(float(m.group(1)) / 1000, 2)
        out["prompt_tokens"] = int(m.group(2))
    m = re.search(r"\beval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) runs", text)
    if m and int(m.group(2)):
        out["text_decode_tok_per_s"] = round(int(m.group(2)) / (float(m.group(1)) / 1000), 2)
    return out


def answer_text(stdout: str):
    """llama-completion prints the answer on stdout; logs go to stderr."""
    t = stdout.strip()
    t = re.sub(r"^.*?(user|assistant)\s*\n", "", t, flags=re.S) if PROMPT in t else t
    t = t.split("[end of text]")[0]
    t = re.sub(r"\n?>\s*$", "", t)
    return t.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", default=os.path.expanduser("~/airllm-work"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "llamacpp-rtx2070"))
    ap.add_argument("--gguf", help="use this GGUF (first split file) instead of downloading ggml-org's Q4_K_M")
    ap.add_argument("--configs", default="cpu-moe,fit")
    ap.add_argument("--n-gen", type=int, default=64)
    ap.add_argument("--n-prompt", type=int, default=64)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--text-tokens", type=int, default=200)
    ap.add_argument("--timeout-min", type=int, default=60)
    ap.add_argument("--keep", action="store_true", help="keep the GGUF afterwards")
    ap.add_argument("--force", action="store_true", help="rerun configs whose JSON is already ok")
    ap.add_argument("--model-name", default=MODEL, help="name in the results (for tests with another GGUF)")
    args = ap.parse_args()

    work, out_dir = Path(args.work_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = ROOT / "logs" / f"llamacpp_{args.model_name}.log"
    log_file.parent.mkdir(exist_ok=True)
    configs = [c for c in args.configs.split(",") if c]
    outs = {c: out_dir / f"{args.model_name}__llamacpp-{c}.json" for c in configs}
    todo = [c for c in configs if args.force or not outs[c].exists()
            or json.loads(outs[c].read_text()).get("status") != "ok"]
    if not todo:
        print("all llama.cpp configs already done")
        return 0

    bindir = install(work)
    env = {**os.environ, "LD_LIBRARY_PATH": str(bindir) + ":" + os.environ.get("LD_LIBRARY_PATH", "")}
    os.environ.update(env)  # run_cmd passes os.environ to the children
    ver = subprocess.run([str(bindir / "llama-bench"), "--version"], capture_output=True, text=True, env=env)
    version = (re.search(r"version: (.+)", ver.stdout + ver.stderr) or [None, RELEASE])[1].strip()
    print(f"llama.cpp {version} in {bindir}", flush=True)

    if args.gguf:
        first, dl_s = Path(args.gguf), 0.0
        parts = sorted(first.parent.glob(re.sub(r"-0+1-of-", "-*-of-", first.name))) or [first]
    else:
        gguf_dir = work / "gguf" / MODEL
        gguf_dir.mkdir(parents=True, exist_ok=True)
        have = sum(p.stat().st_size for p in gguf_dir.glob(f"{MODEL}-{QUANT}-*.gguf")) / 1e9
        free = shutil.disk_usage(gguf_dir).free / 1e9
        if free + have < 32.9 + 5:
            raise SystemExit(f"not enough disk for the 32.9 GB GGUF: {free:.0f} GB free in {gguf_dir} "
                             "(is the AirLLM split still there? it is deleted after a successful AirLLM run)")
        print(f"=== downloading {REPO} {QUANT} to {gguf_dir} ({free:.0f} GB free)", flush=True)
        parts, dl_s = download_gguf(gguf_dir)
        first = parts[0]
    size_gb = round(sum(p.stat().st_size for p in parts) / 1e9, 2)
    print(f"model: {first} ({len(parts)} file(s), {size_gb} GB, {dl_s:.0f} s)", flush=True)

    rc, results = 0, {}
    for c in todo:
        res = {"model": args.model_name, "repo_id": REPO if not args.gguf else str(first), "file": first.name,
               "engine": "llama.cpp", "backend": c, "weights": f"GGUF {QUANT} (ggml-org; n-gram table IQ4_NL)",
               "status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "prompt": PROMPT,
               "decode_tokens": args.n_gen, "bench_runs": args.reps, "config_flags": flags(c, "bench"),
               "env": {**env_info(), "llama.cpp": version}, "runs": {},
               "phases": {"checkpoint_gb": size_gb, "download_s": dl_s}}
        print(f"\n=== {args.model_name} | llama.cpp | {c}: {' '.join(flags(c, 'bench'))}", flush=True)
        try:
            cmd = [str(bindir / "llama-bench"), "-m", str(first), *flags(c, "bench"), "-p", str(args.n_prompt),
                   "-n", str(args.n_gen), "-r", str(args.reps), "-lzm", "auto", "-o", "json"]
            code, text, secs, mem = run_cmd(cmd, args.timeout_min * 60, log_file)
            bench = parse_bench(text)
            res["phases"]["benchmark_wall_s"] = secs
            if code != 0 or "decode_tok_per_s" not in bench:
                why = "timed out" if code is None else f"exit code {code}" if code else "no results"
                errs = [l.strip() for l in text.splitlines() if re.search(r"error|out of memory|failed", l, re.I)]
                cause = "out of GPU memory (CUDA)" if re.search(r"out of memory|cudaMalloc failed", text, re.I) else ""
                raise RuntimeError((f"{cause}; " if cause else "") + f"llama-bench {why}: "
                                   + (errs[-1] if errs else " / ".join(text.strip().splitlines()[-3:]))[-500:])
            res["runs"]["single"] = {**bench, **mem, "new_tokens": args.n_gen}
            res["status"] = "ok"
            print(json.dumps(res["runs"]["single"]), flush=True)
        except BaseException as e:  # noqa: BLE001 - record and go on with the next placement
            res.update(status="error", error_phase="benchmark", error=f"{type(e).__name__}: {e}"[:2000])
            rc = 1
            if isinstance(e, KeyboardInterrupt):
                outs[c].write_text(json.dumps(res, indent=2))
                raise
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        outs[c].write_text(json.dumps(res, indent=2))
        print(f"wrote {outs[c]} status={res['status']}", flush=True)
        results[c] = res

    ok = {c: r for c, r in results.items() if r["status"] == "ok"}
    if ok:  # answer text, load time and time to first token with the faster placement
        best = max(ok, key=lambda c: ok[c]["runs"]["single"]["decode_tok_per_s"])
        print(f"\n=== {args.model_name} | llama.cpp | answer text with {best}", flush=True)
        cmd = [str(bindir / "llama-completion"), "-m", str(first), *flags(best, "completion"), "-lzm", "auto",
               "--jinja", "-rea", "off", "-cnv", "-st", "-p", PROMPT, "-n", str(args.text_tokens),
               "--temp", "0", "--top-k", "1", "--seed", "0", "--no-display-prompt"]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL,
                           timeout=args.timeout_min * 60, errors="replace")
        with open(log_file, "a") as lf:
            lf.write(f"\n$ {' '.join(cmd)}\n{p.stderr}\n--- stdout ---\n{p.stdout}\n")
        r = ok[best]
        r["runs"]["single"].update(parse_completion(p.stderr + p.stdout), text=answer_text(p.stdout) or None)
        if p.returncode != 0:
            r["runs"]["single"]["text_error"] = f"exit code {p.returncode}: {p.stderr[-400:]}"
        r["best_config"] = True
        outs[best].write_text(json.dumps(r, indent=2))
        print(json.dumps({k: v for k, v in r["runs"]["single"].items() if k != "text"}), flush=True)
        print("answer:", (r["runs"]["single"].get("text") or "")[:300], flush=True)

    if not args.keep and not args.gguf:
        for p in parts:
            p.unlink(missing_ok=True)
        print(f"deleted the GGUF ({size_gb} GB)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
