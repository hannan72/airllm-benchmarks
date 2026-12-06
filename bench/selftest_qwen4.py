#!/usr/bin/env python
"""Self-test of the Qwen4 path (adapter + stream splitter) on a tiny random Qwen4, no big download.

Builds a ~70 MB random-weight ``Qwen4MoeForConditionalGeneration`` from the real
Qwen/Qwen4-35B-A3B config (same architecture, tiny sizes) and writes it in the real checkpoint's
layout: the n-gram table as ``ngram_embedding.shard_N.weight`` tensors in the first shard files,
decoder-layer tensors scattered over the remaining files, plus ``mtp.*`` and vision tensors that
must be skipped. Then:

  1. reference: transformers loads that checkpoint and generates greedily
  2. stream_split (local folder, bf16) -> AirLLM must reproduce the reference tokens and logits
  3. stream_split as if from the Hub with a staging folder: n-gram shard files that hold nothing
     else are deleted after their rows are copied, mixed ones are kept until the layers are split
  4. stream_split with every byte read through the "remote" path (fake Hub file system)
  5. NF4 on weight matrices (the tuned "4bit-2d" config) still runs and mostly agrees
  6. bench/run_bench.py end to end on the tiny model (JSON result, timing, text)

Needs only config.json + tokenizer files of the real repo (a few MB). Exit code 0 = all passed.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = "Qwen/Qwen4-35B-A3B"
PROMPT = "Explain how a CPU cache works in one short paragraph."


def tiny_config():
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(os.path.dirname(hf_hub_download(REPO, "config.json")))
    t = cfg.text_config
    n_layers = 4
    t.update(dict(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        hc_lowrank=16, indexer_head_dim=32, indexer_n_heads=2, indexer_kv_heads=1, indexer_budget=16,
        linear_key_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=32,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        num_hidden_layers=n_layers, layer_types=["linear_attention"] * 3 + ["full_attention"],
        ple_embed_dim=64, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=64, split_ngram_parts=4,
        max_position_embeddings=4096, mtp_num_hidden_layers=0,
    ))
    t.rope_parameters = dict(t.rope_parameters, mrope_section=[3, 3, 2])
    v = cfg.vision_config
    v.update(dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                  num_position_embeddings=64))
    return cfg


def build_checkpoint(out: Path, seed=0):
    """Random tiny Qwen4 written in the real checkpoint's layout. Returns the reference model."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText

    torch.manual_seed(seed)
    cfg = tiny_config()
    model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    # random init of the gated residuals / hyper-connections can be tiny; scale everything up a bit
    # so the logits are not flat and greedy tokens are a meaningful comparison
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype.is_floating_point and p.dim() >= 2:
                p.normal_(0, 0.08)
    sd = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    print(f"[selftest] tiny model: {sum(v.numel() for v in sd.values()) / 1e6:.1f} M params, {len(sd)} tensors")

    # n-gram table -> split_ngram_parts shard tensors, like the real checkpoint
    parts = cfg.text_config.split_ngram_parts
    ng_keys = [k for k in sd if k.endswith("ngram_embedding.weight")]
    assert len(ng_keys) == 1, ng_keys
    table = sd.pop(ng_keys[0])
    prefix = ng_keys[0][: -len("weight")]
    rows = table.shape[0] // parts
    assert rows * parts == table.shape[0]
    ngram = {f"{prefix}shard_{i}.weight": table[i * rows:(i + 1) * rows].clone() for i in range(parts)}
    # unused tensors the splitter must skip
    sd["mtp.fc_hidden.weight"] = torch.randn(64, 128, dtype=torch.bfloat16)
    sd["mtp.layers.0.self_attn.q_proj.weight"] = torch.randn(64, 64, dtype=torch.bfloat16)

    # layout: file 1 and 2 = n-gram shards only, file 3 = last n-gram shard + layer tensors,
    # files 4..8 = everything else scattered at random (every layer spans several files)
    files = {i: {} for i in range(1, 9)}
    ng = sorted(ngram, key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
    files[1].update({k: ngram[k] for k in ng[:2]})
    files[2].update({k: ngram[k] for k in ng[2:3]})
    files[3].update({k: ngram[k] for k in ng[3:]})
    rng = random.Random(seed)
    for k, v in sd.items():
        files[rng.choice([3, 4, 5, 6, 7, 8])][k] = v
    n = len(files)
    weight_map, total = {}, 0
    out.mkdir(parents=True, exist_ok=True)
    for i, tensors in files.items():
        fn = f"model-{i:05d}-of-{n:05d}.safetensors"
        save_file(tensors, str(out / fn), metadata={"format": "pt"})
        for k, v in tensors.items():
            weight_map[k] = fn
            total += v.numel() * v.element_size()
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    cfg.save_pretrained(out)
    wanted = ["generation_config.json", "tokenizer-compat/*", "tokenizer_config.json", "*.py", "tiktoken.model"]
    meta = Path(snapshot_download(REPO, allow_patterns=wanted))
    import fnmatch

    for p in meta.rglob("*"):
        rel = str(p.relative_to(meta))
        if p.is_file() and any(fnmatch.fnmatch(rel, w) for w in wanted):
            dst = out / p.relative_to(meta)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, dst)
    return model


def encode(ckpt):
    from transformers import AutoTokenizer

    from measure import build_inputs

    tok = AutoTokenizer.from_pretrained(Path(ckpt) / "tokenizer-compat")
    enc, used, _ = build_inputs(tok, PROMPT)
    assert used, "chat template not applied"
    return tok, enc


def generate(model, enc, n=8):
    import torch

    with torch.no_grad():
        out = model.generate(enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda(),
                             max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None,
                             output_scores=True, return_dict_in_generate=True)
    return out.sequences[0, enc["input_ids"].shape[1]:].tolist(), out.scores[0][0].float().cpu()


def airllm_run(ckpt, layers_root, compression, enc, n=8):
    import gc

    import torch

    from airllm_qwen4 import AirLLMQwen4

    m = AirLLMQwen4(str(ckpt), layer_shards_saving_path=str(layers_root), compression=compression)
    toks, logits = generate(m, enc, n)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return toks, logits


def names():
    from airllm_qwen4 import AirLLMQwen4

    probe = AirLLMQwen4.__new__(AirLLMQwen4)
    probe.set_layer_names_dict()
    return probe.layer_names_dict


def check(cond, what):
    print(f"[selftest] {'PASS' if cond else 'FAIL'}: {what}", flush=True)
    if not cond:
        raise SystemExit(1)


def main():
    import torch

    os.environ.setdefault("AIRLLM_COMPRESS_MIN_DIM", "2")
    os.environ.setdefault("AIRLLM_NO_GC", "1")
    import airllm_compat  # noqa: F401
    import stream_split as ss
    from transformers import AutoModelForImageTextToText

    keep = "--keep" in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="qwen4-selftest-"))
    ckpt = tmp / "Qwen4-tiny"
    print(f"[selftest] work dir {tmp}")
    try:
        build_checkpoint(ckpt)
        tok, enc = encode(ckpt)

        # 1. reference
        ref = AutoModelForImageTextToText.from_pretrained(str(ckpt), dtype=torch.bfloat16).cuda().eval()
        ref_toks, ref_logits = generate(ref, enc)
        del ref
        torch.cuda.empty_cache()
        print(f"[selftest] reference tokens {ref_toks} -> {tok.decode(ref_toks)!r}")

        # 2. local folder, bf16
        st = ss.stream_split(str(ckpt), tmp / "L1", names(), compression=None, mode="auto")
        check(st["mode"] == "local" and st["ngram_tables"] == 1, f"split stats {st}")
        split = tmp / "L1" / "splitted_model"
        check(not any("mtp" in p.name or "visual" in p.name for p in split.iterdir()), "mtp / vision not split")
        check(any(p.name.endswith(".mmap.done") for p in split.iterdir()), "n-gram table written as AirLLM mmap")
        toks, logits = airllm_run(ckpt, tmp / "L1", None, enc)
        diff = (logits - ref_logits).abs().max().item()
        check(toks == ref_toks, f"AirLLM bf16 tokens == reference ({toks})")
        check(diff < 0.05, f"first-step logits max |diff| = {diff:.4f} < 0.05")

        # 3. as if from the Hub, shards downloaded into a staging folder one at a time
        staging = tmp / "staging"
        fake_hub = ckpt

        class FakeFS:  # stands in for HfFileSystem: byte ranges of the tiny checkpoint's files
            def cat_file(self, path, start, end):
                with open(fake_hub / path.split("/", 2)[-1], "rb") as f:
                    f.seek(start)
                    return f.read(end - start)

        orig_fs = ss.Source.fs
        ss.Source.fs = property(lambda self: FakeFS())
        sizes = {p.name: p.stat().st_size for p in ckpt.glob("*.safetensors")}
        downloaded, deleted = [], []
        orig = (ss._download, ss._repo_file_sizes, ss._remove)

        def fake_download(repo_id, filenames, stg, revision=None, log=print):
            for fn in filenames:
                Path(stg).mkdir(parents=True, exist_ok=True)
                shutil.copy(fake_hub / fn, Path(stg) / fn)
                downloaded.append(fn)

        def fake_remove(stg, fn, log=print):
            deleted.append(fn)
            orig[2](stg, fn, log=lambda *_: None)

        import huggingface_hub

        orig_hf = huggingface_hub.hf_hub_download

        def fake_hf_hub_download(repo_id, filename, *a, **kw):
            if repo_id == "fake/Qwen4-tiny":
                if kw.get("local_files_only"):
                    raise FileNotFoundError(filename)
                return str(fake_hub / filename)
            return orig_hf(repo_id, filename, *a, **kw)

        ss._download, ss._repo_file_sizes, ss._remove = fake_download, lambda *a, **k: sizes, fake_remove
        huggingface_hub.hf_hub_download = fake_hf_hub_download
        try:
            st = ss.stream_split("fake/Qwen4-tiny", tmp / "L2", names(), compression=None, mode="local",
                                 staging=staging)
        finally:
            ss._download, ss._repo_file_sizes, ss._remove = orig
            huggingface_hub.hf_hub_download = orig_hf
        n_files = len(sizes)
        ng_only = {f"model-0000{i}-of-0000{n_files}.safetensors" for i in (1, 2)}
        check(ng_only <= set(deleted) and deleted.index(sorted(ng_only)[-1]) < len(deleted),
              f"pure n-gram shards deleted right after their rows were copied ({deleted[:3]})")
        check(not staging.exists() or not any(staging.glob("*.safetensors")), "staging emptied after the split")
        for p in (tmp / "L1" / "splitted_model").iterdir():
            q = tmp / "L2" / "splitted_model" / p.name
            check(q.exists() and (p.suffix == ".done" or p.read_bytes() == q.read_bytes()),
                  f"identical split file {p.name[-60:]}") if p.suffix in (".mmap", ".safetensors") else None

        # 4. layers through the remote (HTTP range) path; n-gram shards still "downloaded" one by one
        ss._repo_file_sizes = lambda *a, **k: sizes
        ss._download = fake_download
        huggingface_hub.hf_hub_download = fake_hf_hub_download
        try:
            st = ss.stream_split("fake/Qwen4-tiny", tmp / "L3", names(), compression=None, mode="remote",
                                 staging=tmp / "staging3")
        finally:
            ss._download, ss._repo_file_sizes = orig[0], orig[1]
            ss.Source.fs = orig_fs
            huggingface_hub.hf_hub_download = orig_hf
        same = all((tmp / "L3" / "splitted_model" / p.name).read_bytes() == p.read_bytes()
                   for p in (tmp / "L1" / "splitted_model").iterdir() if p.suffix in (".mmap", ".safetensors"))
        check(st["mode"] == "remote" and same, "remote (range-read) split is byte-identical")

        # 5. tuned config: NF4 on weight matrices
        ss.stream_split(str(ckpt), tmp / "L4", names(), compression="4bit")
        toks4, logits4 = airllm_run(ckpt, tmp / "L4", "4bit", enc)
        cos = torch.nn.functional.cosine_similarity(logits4, ref_logits, dim=0).item()
        check(cos > 0.9, f"NF4 (matrices only) first-step logits cosine vs bf16 = {cos:.3f}; tokens {toks4}")

        # 6. run_bench.py end to end (fresh process, tuned config)
        out_dir = tmp / "results"
        cmd = [sys.executable, str(HERE / "run_bench.py"), "--model", str(ckpt), "--compression", "4bit-2d",
               "--no-gc", "--max-new-tokens", "6", "--work-dir", str(tmp / "work"), "--out-dir", str(out_dir),
               "--stream-split", "auto"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        res = next(out_dir.glob("*.json"), None)
        data = json.loads(res.read_text()) if res else {}
        if data.get("status") != "ok":
            print(r.stdout[-3000:], r.stderr[-3000:])
        check(data.get("status") == "ok" and data["runs"]["warm"]["new_tokens"] == 6,
              f"run_bench.py on the tiny model: status={data.get('status')} "
              f"warm={data.get('runs', {}).get('warm', {}).get('decode_tok_per_s')} tok/s")
        print("[selftest] ALL PASSED")
    finally:
        if keep:
            print(f"[selftest] kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
