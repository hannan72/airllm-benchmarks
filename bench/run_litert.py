#!/usr/bin/env python
"""Benchmark a LiteRT-LM model (``.litertlm``) on this machine, one JSON per backend.

Made for litert-community/Qwen4-35B-A3B (Google's LiteRT-LM package of Qwen/Qwen4-35B-A3B, 29.4 GB),
to compare it with the same model under AirLLM on the 8 GB laptop GPU. Runs from ``.venv-litert``
(litert-lm-nightly + psutil + nvidia-ml-py + huggingface_hub; no torch).

Per backend (cpu = XNNPack, gpu = ML Drift on WebGPU/Vulkan, npu = NVIDIA TensorRT-RTX plugin):

  benchmark  ``litert-lm benchmark``: prefill and decode tokens/s, init time, time to first token
             (one warm-up pass, then ``--runs`` timed passes, averaged by LiteRT-LM)
  text       ``litert-lm run --prompt`` with greedy sampling and thinking off, so the answer can be
             checked for coherence (same prompt as every AirLLM run)

While each command runs, the process tree's RSS, the lowest available RAM, swap use and GPU memory
(whole device, NVML) are sampled every 200 ms. LiteRT-LM writes compiled-weight caches next to the
model (about the model's size per backend); they are deleted after each backend unless --keep-cache.

The model card asks for 24 GB of VRAM (GPU) or 32 GB of RAM (CPU); this laptop has 8 GB and 31 GB.
A backend that fails or times out is recorded as an error with its log tail, and the next one runs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROMPT = "Explain how a CPU cache works in one short paragraph."  # = measure.DEFAULT_PROMPT
LITERT = str(Path(sys.executable).parent / "litert-lm")


class TreeSampler(threading.Thread):
    """Peak RSS of a process and its children, min available RAM, peak swap and GPU memory."""

    def __init__(self, pid, interval=0.2):
        super().__init__(daemon=True)
        self.pid, self.interval = pid, interval
        self._stop = threading.Event()
        self.peak_rss = self.peak_swap = self.peak_gpu = 0
        self.min_avail = psutil.virtual_memory().available
        self.swap0 = psutil.swap_memory().used
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nvml, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
            self.gpu0 = pynvml.nvmlDeviceGetMemoryInfo(self.h).used
        except Exception:  # noqa: BLE001
            self.nvml, self.gpu0 = None, 0

    def run(self):
        while not self._stop.is_set():
            try:
                p = psutil.Process(self.pid)
                rss = sum(q.memory_info().rss for q in [p] + p.children(recursive=True))
                self.peak_rss = max(self.peak_rss, rss)
            except psutil.Error:
                pass
            vm = psutil.virtual_memory()
            self.min_avail = min(self.min_avail, vm.available)
            self.peak_swap = max(self.peak_swap, psutil.swap_memory().used - self.swap0)
            if self.nvml:
                try:
                    self.peak_gpu = max(self.peak_gpu, self.nvml.nvmlDeviceGetMemoryInfo(self.h).used)
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()

    def snapshot(self):
        return {"peak_rss_gb": round(self.peak_rss / 1e9, 2),
                "min_available_ram_gb": round(self.min_avail / 1e9, 2),
                "peak_swap_added_gb": round(max(0, self.peak_swap) / 1e9, 2),
                "peak_gpu_device_used_gb": round(self.peak_gpu / 1e9, 2),
                "gpu_used_before_gb": round(self.gpu0 / 1e9, 2)}


def run_cmd(cmd, timeout, log_file):
    """Run ``cmd``; returns (exit code or None on timeout, stdout+stderr text, seconds, memory)."""
    t0 = time.time()
    with open(log_file, "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"})
        s = TreeSampler(p.pid)
        s.start()
        out = []

        def pump():
            for line in p.stdout:
                out.append(line)
                log.write(line)
                log.flush()
                print("   | " + line.rstrip(), flush=True)

        th = threading.Thread(target=pump, daemon=True)
        th.start()
        try:
            code = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            for q in psutil.Process(p.pid).children(recursive=True) + [psutil.Process(p.pid)]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            code = None
        th.join(10)
        s.stop()
    return code, "".join(out), round(time.time() - t0, 1), s.snapshot()


_NUM = r"([0-9]+(?:\.[0-9]+)?)"
_FIELDS = {"prefill_tok_per_s": rf"Prefill speed:\s*{_NUM}", "decode_tok_per_s": rf"Decode speed:\s*{_NUM}",
           "init_s": rf"Init time:\s*{_NUM}", "ttft_s": rf"Time to first token:\s*{_NUM}",
           "init_to_first_token_s": rf"Init to first token:\s*{_NUM}"}


def parse_benchmark(text):
    out = {}
    for k, pat in _FIELDS.items():
        m = re.findall(pat, text)
        if m:
            out[k] = float(m[-1])
    if out.get("decode_tok_per_s"):
        out["s_per_decode_token"] = round(1 / out["decode_tok_per_s"], 4)
    return out


def root_cause(text):
    """Short, readable reason for a failure, from the known messages in LiteRT-LM's output ('' if none)."""
    m = re.search(r"Cannot compile for target\(s\) (sm\d+), because the model contains HW-specific datatypes: (\w+)", text)
    if m:
        dt = {"b16": "bf16"}.get(m.group(2), m.group(2))
        return f"TensorRT-RTX can't compile {dt} for {m.group(1)} (no {dt} in this GPU's hardware)"
    if re.search(r"VK_ERROR_OUT_OF_DEVICE_MEMORY|Out of memory: vkAllocateMemory", text):
        return "out of GPU memory (Vulkan: VK_ERROR_OUT_OF_DEVICE_MEMORY)"
    if re.search(r"CUDA out of memory|cudaErrorMemoryAllocation|out of memory", text, re.I):
        return "out of memory"
    return ""


FALLBACK = "the original model is used without compiler plugins"


def clean_run_output(text):
    """Model answer from ``litert-lm run --prompt``: drop the CLI's own status / warning lines."""
    keep = [l for l in text.splitlines()
            if l.strip() and not re.match(r"^\s*(Warning|INFO|W\d{4}|I\d{4}|E\d{4}|Loading|Downloading|\[)", l)]
    return "\n".join(keep).strip()


def drop_caches(model_path: Path):
    """Delete LiteRT-LM's compiled caches written next to the model (<model>_*)."""
    freed = 0
    for p in model_path.parent.glob(model_path.name + "_*"):
        if p.is_file():
            freed += p.stat().st_size
            p.unlink()
    for p in model_path.parent.glob(model_path.name + ".*cache*"):
        if p.is_file():
            freed += p.stat().st_size
            p.unlink()
    return round(freed / 1e9, 2)


def download(repo, filename, model_dir, log=print):
    from huggingface_hub import hf_hub_download

    for attempt in range(30):
        try:
            t = time.time()
            path = hf_hub_download(repo, filename, local_dir=str(model_dir))
            return Path(path), round(time.time() - t, 1)
        except Exception as e:  # noqa: BLE001 - network drops: hf_hub_download resumes
            if attempt == 29:
                raise
            log(f"download attempt {attempt + 1} failed ({type(e).__name__}: {str(e)[:150]}); retry in 60 s")
            time.sleep(60)


def env_info():
    from importlib.metadata import version

    info = {"hostname_tag": os.environ.get("BENCH_HOST_TAG", socket.gethostname()),
            "platform": platform.platform(), "python": platform.python_version(),
            "cpu_count": psutil.cpu_count(), "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1)}
    try:
        with open("/proc/cpuinfo") as f:
            info["cpu"] = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except Exception:  # noqa: BLE001
        info["cpu"] = platform.processor()
    for pkg in ("litert-lm-nightly", "litert-lm-api-nightly", "ai-edge-litert-sdk-nvidia-nightly", "litert-lm"):
        try:
            info[pkg] = version(pkg)
        except Exception:  # noqa: BLE001
            pass
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        info.update(gpu=name.decode() if isinstance(name, bytes) else name,
                    gpu_vram_gb=round(pynvml.nvmlDeviceGetMemoryInfo(h).total / 1e9, 2),
                    driver=pynvml.nvmlSystemGetDriverVersion())
        cc = pynvml.nvmlDeviceGetCudaComputeCapability(h)
        info["gpu_cc"] = f"{cc[0]}.{cc[1]}"
    except Exception:  # noqa: BLE001
        pass
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="litert-community/Qwen4-35B-A3B")
    ap.add_argument("--file", default="qwen4-35b-a3b.litertlm")
    ap.add_argument("--model", default="Qwen4-35B-A3B", help="short name used in the result file")
    ap.add_argument("--model-path", default=None, help="use this local .litertlm instead of downloading")
    ap.add_argument("--model-dir", default=str(Path.home() / "airllm-work" / "litert"))
    ap.add_argument("--backends", default="cpu,gpu,npu")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--timeout-min", type=float, default=90, help="per command")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "litert-rtx2070"))
    ap.add_argument("--keep-cache", action="store_true", help="keep LiteRT-LM's compiled caches")
    ap.add_argument("--delete-model", action="store_true", help="delete the .litertlm when done")
    ap.add_argument("--force", action="store_true", help="rerun backends whose JSON is already ok")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    backends = [b for b in args.backends.split(",") if b]
    # done = "ok", "fallback" (the accelerator plugin failed and LiteRT-LM ran without it), or an error that a rerun
    # cannot change (out of GPU memory, can't compile for this GPU: "retry": false)
    def done(b):
        f = out_dir / f"{args.model}__litert-{b}.json"
        r = json.loads(f.read_text()) if f.exists() else {}
        return r.get("status") in ("ok", "fallback") or (r.get("status") == "error" and r.get("retry") is False)

    todo = [b for b in backends if args.force or not done(b)]
    if not todo:
        print("all backends already done")
        leftover = Path(args.model_dir) / args.file
        if args.delete_model and not args.model_path and leftover.exists():
            leftover.unlink()
            print(f"deleted {leftover} (left by an interrupted run)")
        return 0

    t = time.time()
    if args.model_path:
        model_path, dl_s = Path(args.model_path), 0.0
    else:
        print(f"=== downloading {args.repo}/{args.file} to {args.model_dir}", flush=True)
        model_path, dl_s = download(args.repo, args.file, args.model_dir)
    size_gb = round(model_path.stat().st_size / 1e9, 2)
    print(f"model: {model_path} ({size_gb} GB, {dl_s:.0f} s)", flush=True)
    log_file = log_dir / f"litert_{args.model}.log"
    _, describe, _, _ = run_cmd([LITERT, "describe", str(model_path)], 300, log_file)

    rc = 0
    for b in todo:
        out_file = out_dir / f"{args.model}__litert-{b}.json"
        free = shutil.disk_usage(model_path.parent).free / 1e9
        cache = "disk" if free > size_gb * 1.2 + 10 else "no"  # caches are about the model's size
        res = {"model": args.model, "repo_id": args.repo, "file": args.file, "engine": "litert-lm", "backend": b,
               "weights": "as shipped (.litertlm)", "status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "prompt": args.prompt, "decode_tokens": args.decode_tokens, "bench_runs": args.runs, "cache_mode": cache,
               "env": env_info(), "describe": describe[-4000:],
               "phases": {"checkpoint_gb": size_gb, "download_s": dl_s}, "runs": {}}
        print(f"\n=== {args.model} | LiteRT-LM | backend={b} | cache={cache} ({free:.0f} GB free)", flush=True)
        try:
            cmd = [LITERT, "benchmark", str(model_path), "--backend", b, "--prefill-tokens", "0",
                   "--decode-tokens", str(args.decode_tokens), "--prompt", args.prompt, "--runs", str(args.runs),
                   "--cache", cache]
            code, text, secs, mem = run_cmd(cmd, args.timeout_min * 60, log_file)
            bench = parse_benchmark(text)
            res["phases"]["benchmark_wall_s"] = secs
            if code != 0 or "decode_tok_per_s" not in bench:
                why = "timed out" if code is None else f"exit code {code}" if code else "no results"
                errs = [l.strip() for l in text.splitlines() if re.match(r"^\s*[\w.]*(Error|Exception)\b.*:", l)]
                tail = errs[-1] if errs else " / ".join(text.strip().splitlines()[-4:])
                cause = root_cause(text)
                raise RuntimeError((f"{cause}; " if cause else "") + f"litert-lm benchmark {why}: {tail[-600:]}")
            single = {**bench, **mem, "new_tokens": args.decode_tokens}
            if FALLBACK in text:
                # the backend's compiler plugin (TensorRT-RTX for "npu") failed; the numbers are from LiteRT-LM's
                # fallback without it, not from the accelerator: record them, but not as this backend's result
                res["runs"]["fallback"] = single
                res["status"] = "fallback"
                res["error_phase"] = "compile"
                res["error"] = ((root_cause(text) or "compiler plugin failed") +
                                f"; LiteRT-LM fell back to running without the plugin: "
                                f"{single['decode_tok_per_s']} tok/s decode")
                print(f"FALLBACK: {res['error']}", flush=True)
                continue

            cmd = [LITERT, "run", str(model_path), "--backend", b, "--prompt", args.prompt, "--thinking", "false",
                   "--top-k", "1", "--temperature", "0", "--cache", cache]
            code, text, secs, mem2 = run_cmd(cmd, args.timeout_min * 60, log_file)
            single["text"] = clean_run_output(text) if code == 0 else None
            single["text_run_s"] = secs
            single["text_run_mem"] = mem2
            if code != 0:
                single["text_error"] = ("timed out" if code is None else f"exit code {code}") + ": " + text[-400:]
            res["runs"]["single"] = single
            res["status"] = "ok"
            print(json.dumps({k: v for k, v in single.items() if k != "text_run_mem"}, indent=1), flush=True)
        except BaseException as e:  # noqa: BLE001 - record OOM / timeout / Ctrl-C and move on
            res["status"] = "error"
            res["error_phase"] = "benchmark"
            res["error"] = f"{type(e).__name__}: {e}"[:2000]
            res["retry"] = not any(k in str(e) for k in ("out of GPU memory", "can't compile"))
            rc = 1
            if isinstance(e, KeyboardInterrupt):
                out_file.write_text(json.dumps(res, indent=2))
                raise
        finally:
            if not args.keep_cache:
                res["phases"]["cache_deleted_gb"] = drop_caches(model_path)
            res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            out_file.write_text(json.dumps(res, indent=2))
            print(f"wrote {out_file} status={res['status']}", flush=True)

    if args.delete_model and not args.model_path:
        model_path.unlink(missing_ok=True)
        print(f"deleted {model_path}")
    print(f"done in {(time.time() - t) / 60:.0f} min")
    return rc


if __name__ == "__main__":
    sys.exit(main())
