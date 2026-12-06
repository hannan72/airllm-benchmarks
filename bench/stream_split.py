"""Layer-major splitter for checkpoints whose layers are scattered over many shards (Qwen4-35B-A3B).

Why another splitter
--------------------
Qwen/Qwen4-35B-A3B is 114 GB of bf16 in 33 shards. Shards 1-11 hold the 41 GB n-gram table
(128 ``ngram_embedding.shard_N.weight`` tensors); the 40 decoder layers are spread over shards
11-33, every layer touching many of them. On this laptop (31 GB RAM, ~150 GB free disk):

* AirLLM's own splitter walks shards in order and keeps every tensor it has read in RAM until its
  layer is complete. Since every layer ends in a late shard, that means most of the 72 GB of layer
  weights in RAM at once.
* ``lazy_split.py`` reads byte ranges but in shard order, with the same problem (``pending``).
* Downloading everything first needs 114 GB (checkpoint) + 41 GB (n-gram mmap) + ~20 GB (4-bit
  split) = 175 GB of disk.

This splitter
-------------
1. n-gram table: downloads the shards that hold it one at a time, copies the rows straight into
   AirLLM's file-backed table (``<prefix>.mmap`` + ``.mmap.json`` + ``.mmap.done``, the format
   ``AirLLMBaseModel`` maps at load time) and deletes each shard that holds nothing else
   (peak: the table + one shard). Resumable per shard.
2. decoder layers, *one layer at a time* (RAM peak: one layer, ~1.7 GB bf16), read either
     local  - from shards downloaded into a staging folder first (fast, resumable; needs the
              shards that hold layer tensors, ~73 GB, on disk until the split is done), or
     remote - straight from the Hub with HTTP range requests (only the split ever lands on disk).
   ``auto`` picks local when the disk has room for it (plus a margin), else remote.
3. each layer is compressed with AirLLM's (patched) compressor and written as
   ``<layer>.safetensors`` + ``.done``, exactly what AirLLM's own splitter writes, so AirLLM finds
   a complete split and skips its splitter.

Tensors no split layer owns (``mtp.*``, ``model.visual.*`` for a text-only class) are never read.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from lazy_split import _DTYPES, _layer_list, _read_header

_TAGS = {"BF16": "bf16", "F16": "fp16", "F32": "fp32"}
_ESIZE = {"BF16": 2, "F16": 2, "F32": 4}
CHUNK = 64 << 20


# ---------------------------------------------------------------------------------------------
# sources: local files or byte ranges on the Hub


def _retry(fn, what, tries=8, log=print):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - network drops
            if attempt == tries - 1 or type(e).__name__ in (
                    "RepositoryNotFoundError", "EntryNotFoundError", "GatedRepoError", "RevisionNotFoundError"):
                raise
            wait = min(300, 5 * 2 ** attempt)
            log(f"[stream_split] {what} failed ({type(e).__name__}: {str(e)[:150]}); retry in {wait} s")
            time.sleep(wait)


class Source:
    """Reads tensors of a repo's shards, from a local copy when there is one, else from the Hub."""

    def __init__(self, repo_id, revision=None, local_dirs=(), log=print, workers=16, chunk=16 << 20):
        self.repo_id, self.revision, self.log = repo_id, revision, log
        self.local_dirs = [Path(d) for d in local_dirs if d]
        self._headers = {}
        self._fs = None
        # one HTTP stream to the Hub manages a few MB/s at best: big ranges are fetched as
        # ``chunk``-sized pieces by ``workers`` threads in parallel
        self.chunk = chunk
        self._pool = ThreadPoolExecutor(max_workers=workers)

    def local_path(self, filename):
        for d in self.local_dirs:
            p = d / filename
            if p.is_file() and not Path(str(p) + ".incomplete").exists():
                return p
        try:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(self.repo_id, filename, revision=self.revision, local_files_only=True))
        except Exception:  # noqa: BLE001 - not cached
            return None

    @property
    def fs(self):
        if self._fs is None:
            from huggingface_hub import HfFileSystem

            self._fs = HfFileSystem()
        return self._fs

    def _hub_path(self, filename):
        return f"{self.repo_id}{'@' + self.revision if self.revision else ''}/{filename}"

    def header(self, filename):
        """(header dict, data start offset) of a shard; local file or two small range requests."""
        if filename not in self._headers:
            p = self.local_path(filename)
            if p is not None:
                with open(p, "rb") as f:
                    self._headers[filename] = _read_header(f)
            else:
                import struct

                path = self._hub_path(filename)
                n = struct.unpack("<Q", _retry(lambda: self.fs.cat_file(path, start=0, end=8),
                                               f"header of {filename}", log=self.log))[0]
                raw = _retry(lambda: self.fs.cat_file(path, start=8, end=8 + n), f"header of {filename}", log=self.log)
                h = json.loads(raw)
                h.pop("__metadata__", None)
                self._headers[filename] = (h, 8 + n)
        return self._headers[filename]

    def read(self, filename, key):
        """Bytes of one tensor."""
        header, data_start = self.header(filename)
        start, end = header[key]["data_offsets"]
        if end <= start:
            return bytearray()
        p = self.local_path(filename)
        if p is not None:
            with open(p, "rb") as f:
                f.seek(data_start + start)
                return bytearray(f.read(end - start))
        return self._remote_range(filename, data_start + start, data_start + end, key)

    def _remote_range(self, filename, start, end, what=""):
        path = self._hub_path(filename)

        def get(a, b):
            return _retry(lambda: self.fs.cat_file(path, start=a, end=b), f"{what} from {filename}", log=self.log)

        if end - start <= self.chunk:
            return bytearray(get(start, end))
        out = bytearray(end - start)
        bounds = [(a, min(a + self.chunk, end)) for a in range(start, end, self.chunk)]
        for (a, b), data in zip(bounds, self._pool.map(lambda ab: get(*ab), bounds)):
            if len(data) != b - a:
                raise IOError(f"short read of {what}: {len(data)} != {b - a} bytes")
            out[a - start:b - start] = data
        return out

    def copy_into(self, filename, key, out, out_offset):
        """Stream one tensor's bytes into an open file at ``out_offset`` (no full copy in RAM)."""
        header, data_start = self.header(filename)
        start, end = header[key]["data_offsets"]
        p = self.local_path(filename)
        pos = start
        while pos < end:
            n = min(CHUNK if p is not None else 8 * self.chunk, end - pos)
            if p is not None:
                with open(p, "rb") as f:
                    f.seek(data_start + pos)
                    buf = f.read(n)
            else:
                buf = self._remote_range(filename, data_start + pos, data_start + pos + n, key)
            out.seek(out_offset + (pos - start))
            out.write(buf)
            pos += n


def _download(repo_id, filenames, staging, revision=None, log=print):
    """Download shards into ``staging`` (resumable; hf_xet when available)."""
    from huggingface_hub import snapshot_download

    if not filenames:
        return
    t = time.time()
    _retry(lambda: snapshot_download(repo_id, revision=revision, allow_patterns=sorted(filenames),
                                     local_dir=str(staging), max_workers=8),
           f"download of {len(filenames)} shard(s)", tries=30, log=log)
    log(f"[stream_split] downloaded {len(filenames)} shard(s) in {time.time() - t:.0f} s")


def _remove(staging, filename, log=print):
    p = Path(staging) / filename
    if p.exists():
        p.unlink()
        log(f"[stream_split] deleted {p.name}")


def _repo_file_sizes(repo_id, revision=None):
    from huggingface_hub import HfApi

    info = _retry(lambda: HfApi().model_info(repo_id, revision=revision, files_metadata=True), "model_info")
    return {s.rfilename: (s.size or 0) for s in info.siblings}


# ---------------------------------------------------------------------------------------------


def _ngram_items(prefix, weight_map):
    """[(shard index, key, filename)] for ``<prefix>shard_N.weight`` keys, sorted by N."""
    from airllm.utils import _NGRAM_SHARD_RE

    items = []
    for key, filename in weight_map.items():
        if key.startswith(prefix):
            m = _NGRAM_SHARD_RE.match(key)
            if m:
                items.append((int(m.group("idx")), key, filename))
    items.sort()
    if [i for i, _, _ in items] != list(range(len(items))):
        raise ValueError(f"n-gram shards of {prefix} are not contiguous 0..{len(items) - 1}")
    return items


def _write_ngram_table(prefix, weight_map, src, saving_path, staging, keep_files, log=print):
    """Copy every ``shard_N`` tensor of one n-gram table into AirLLM's raw mmap file, in N order."""
    raw = saving_path / (prefix + "mmap")
    tmp = saving_path / (prefix + "mmap.tmp")
    progress = saving_path / (prefix + "mmap.progress.json")
    items = _ngram_items(prefix, weight_map)

    # shapes from the shard headers (local, or a few KB per shard over HTTP)
    metas = [src.header(fn)[0][key] for _, key, fn in items]
    dtypes = {m["dtype"] for m in metas}
    cols = {m["shape"][1] for m in metas}
    if len(dtypes) != 1 or len(cols) != 1 or next(iter(dtypes)) not in _TAGS:
        raise ValueError(f"n-gram shards of {prefix}: unexpected dtypes {dtypes} / widths {cols}")
    dtype, cols = next(iter(dtypes)), next(iter(cols))
    esize = _ESIZE[dtype]
    offsets, rows = [], 0
    for m in metas:
        offsets.append(rows * cols * esize)
        rows += m["shape"][0]
    nbytes = rows * cols * esize
    log(f"[stream_split] n-gram table {prefix}: {rows} x {cols} {dtype} = {nbytes / 1e9:.1f} GB "
        f"from {len(items)} tensors in {len({fn for _, _, fn in items})} shard files")

    done = set(json.loads(progress.read_text())) if progress.exists() and tmp.exists() else set()
    if not tmp.exists():
        with open(tmp, "wb") as f:
            f.truncate(nbytes)  # sparse; filled in below
    by_file = defaultdict(list)
    for (idx, key, fn), off in zip(items, offsets):
        if idx not in done:
            by_file[fn].append((idx, key, off))

    t0, copied = time.time(), 0
    for fn in sorted(by_file):
        if src.local_path(fn) is None and staging is not None:
            _download(src.repo_id, [fn], staging, src.revision, log=log)
        with open(tmp, "r+b") as out:
            for idx, key, off in by_file[fn]:
                src.copy_into(fn, key, out, off)
                header = src.header(fn)[0][key]
                copied += header["data_offsets"][1] - header["data_offsets"][0]
                done.add(idx)
            out.flush()
            os.fsync(out.fileno())
        progress.write_text(json.dumps(sorted(done)))
        if staging is not None and fn not in keep_files:
            _remove(staging, fn, log=log)
        log(f"[stream_split] n-gram: {len(done)}/{len(items)} tensors ({copied / 1e9:.1f} GB copied, "
            f"{copied / 1e9 / max(time.time() - t0, 1e-9):.2f} GB/s)")

    tmp.replace(raw)
    (saving_path / (prefix + "mmap.json")).write_text(
        json.dumps({"rows": rows, "cols": cols, "dtype": _TAGS[dtype], "nbytes": nbytes}))
    (saving_path / (prefix + "mmap.done")).touch()
    progress.unlink(missing_ok=True)
    return nbytes


def stream_split(repo_id, layers_root, layer_names, compression=None, mode="auto", staging=None,
                 keep_staging=False, margin_gb=10.0, revision=None, workers=16, log=print):
    """Split ``repo_id`` into AirLLM per-layer files under ``layers_root``. Returns stats.

    mode: "local" (download shards to ``staging`` first), "remote" (HTTP range reads) or "auto".
    """
    import airllm.utils as airllm_utils
    from airllm.persist import ModelPersister
    from huggingface_hub import hf_hub_download

    t_start = time.time()
    saving_path = Path(layers_root) / ("splitted_model" + (f".{compression}" if compression else ""))
    saving_path.mkdir(parents=True, exist_ok=True)
    staging = Path(staging) if staging else Path(layers_root) / "_staging"
    persister = ModelPersister.get_model_persister()

    local_ckpt = Path(repo_id) if os.path.isdir(repo_id) else None
    if local_ckpt is not None:  # a checkpoint folder: read it in place, never delete from it
        index_file = local_ckpt / "model.safetensors.index.json"
    else:
        index_file = hf_hub_download(repo_id, "model.safetensors.index.json", revision=revision)
    weight_map = json.load(open(index_file))["weight_map"]
    layers, layer_owner = _layer_list(layer_names, list(weight_map))
    marker = layer_names.get("cpu_resident_marker")
    ngram_layers = [l for l in layers if marker and marker in l]
    normal = [l for l in layers if l not in ngram_layers]
    owner_of = {k: layer_owner(k, layers) for k in weight_map}
    keys_of = defaultdict(list)
    for k, o in owner_of.items():
        if o is not None:
            keys_of[o].append(k)

    todo_ngram = [l for l in ngram_layers if not persister.model_persist_exist(l, saving_path)]
    todo = [l for l in normal if not persister.model_persist_exist(l, saving_path)]
    stats = {"layers": len(layers), "ngram_tables": len(ngram_layers), "mode": None, "bytes_read": 0}
    if not todo and not todo_ngram:
        log(f"[stream_split] all {len(layers)} layer files already present in {saving_path}")
        return stats

    src = Source(repo_id, revision, local_dirs=[local_ckpt or staging], log=log, workers=workers)
    layer_files = {weight_map[k] for l in todo for k in keys_of[l]}

    # -- choose local vs remote for the decoder layers -------------------------------------------
    if local_ckpt is not None:
        sizes = {p.name: p.stat().st_size for p in local_ckpt.glob("*.safetensors")}
        mode, staging = "local", None
    else:
        sizes = _repo_file_sizes(repo_id, revision)
    ratio = {"4bit": 0.29, "8bit": 0.53}.get(compression, 1.0)
    layer_bytes = 0
    for l in todo:
        for k in keys_of[l]:
            h, _ = src.header(weight_map[k])  # small; also warms the header cache
            s, e = h[k]["data_offsets"]
            layer_bytes += e - s
    split_bytes = int(layer_bytes * ratio)
    ngram_bytes = 0
    for l in todo_ngram:
        for _, key, fn in _ngram_items(l, weight_map):
            s, e = src.header(fn)[0][key]["data_offsets"]
            ngram_bytes += e - s
    missing = [fn for fn in layer_files if src.local_path(fn) is None]
    local_need = sum(sizes.get(fn, 0) for fn in missing)
    free = shutil.disk_usage(saving_path).free
    # n-gram phase runs first and needs the table + one shard at a time
    after_ngram = free - ngram_bytes - (max(sizes.values()) if todo_ngram else 0)
    if mode == "auto":
        mode = "local" if after_ngram - local_need - split_bytes >= margin_gb * 1e9 else "remote"
    stats.update(mode=mode, free_gb_at_start=round(free / 1e9, 1), layer_gb=round(layer_bytes / 1e9, 1),
                 est_split_gb=round(split_bytes / 1e9, 1), ngram_gb=round(ngram_bytes / 1e9, 1),
                 shards_to_download_gb=round(local_need / 1e9, 1) if mode == "local" else 0)
    log(f"[stream_split] {repo_id}: {len(todo)} layers to split ({layer_bytes / 1e9:.1f} GB read, "
        f"~{split_bytes / 1e9:.1f} GB written), {len(todo_ngram)} n-gram table(s) ({ngram_bytes / 1e9:.1f} GB); "
        f"{free / 1e9:.0f} GB free -> layers read {mode.upper()}"
        + (f" (download {local_need / 1e9:.1f} GB of shards to {staging})" if mode == "local" else ""))
    if mode == "remote" and after_ngram - split_bytes < 2e9:
        raise RuntimeError(f"not enough disk: {free / 1e9:.0f} GB free, need ~"
                           f"{(ngram_bytes + split_bytes) / 1e9:.0f} GB even when reading layers from the Hub")

    if staging is not None:
        staging.mkdir(parents=True, exist_ok=True)

    # -- 1. n-gram tables ---------------------------------------------------------------------
    keep = layer_files if mode == "local" else set()
    for l in todo_ngram:
        stats["bytes_read"] += _write_ngram_table(l, weight_map, src, saving_path, staging, keep, log=log)

    # -- 2. decoder layers, one at a time -----------------------------------------------------
    if mode == "local" and staging is not None:
        _download(repo_id, [fn for fn in layer_files if src.local_path(fn) is None], staging, revision, log=log)

    def fetch_layer(layer):
        out = {}
        for k in keys_of[layer]:
            meta = src.header(weight_map[k])[0][k]
            buf = src.read(weight_map[k], k)
            dt = _DTYPES[meta["dtype"]]
            t = torch.frombuffer(buf, dtype=dt) if buf else torch.empty(0, dtype=dt)
            out[k] = t.reshape(meta["shape"])
        return out

    t0, done_bytes = time.time(), 0
    # remote: fetch the next layer while this one is compressed and written
    with ThreadPoolExecutor(max_workers=1 if mode == "local" else 2) as pool:
        futures = {}
        ahead = 1 if mode == "local" else 2
        for i, layer in enumerate(todo):
            for j in range(i, min(i + ahead + 1, len(todo))):
                if todo[j] not in futures:
                    futures[todo[j]] = pool.submit(fetch_layer, todo[j])
            state = futures.pop(layer).result()
            nbytes = sum(t.numel() * t.element_size() for t in state.values())
            state = airllm_utils.compress_layer_state_dict(state, compression)
            persister.persist_model(state, layer, saving_path)
            del state
            done_bytes += nbytes
            el = time.time() - t0
            log(f"[stream_split] {i + 1}/{len(todo)} {layer.rstrip('.')} ({nbytes / 1e9:.2f} GB) "
                f"| {done_bytes / 1e9:.1f} GB at {done_bytes / 1e9 / max(el, 1e-9):.2f} GB/s")
    stats["bytes_read"] += done_bytes

    if staging is not None and mode == "local" and not keep_staging:
        for fn in layer_files:
            _remove(staging, fn, log=log)
    try:
        if staging is not None and not keep_staging and \
                not any(p.is_file() for p in staging.rglob("*") if ".cache" not in p.parts):
            shutil.rmtree(staging)
    except OSError:
        pass
    stats["seconds"] = round(time.time() - t_start, 1)
    stats["split_gb"] = round(sum(p.stat().st_size for p in saving_path.iterdir() if p.is_file()) / 1e9, 2)
    log(f"[stream_split] done in {stats['seconds']:.0f} s; split = {stats['split_gb']} GB in {saving_path}")
    return stats
