"""AirLLM adapter for Qwen4 (``Qwen4MoeForConditionalGeneration``, e.g. Qwen/Qwen4-35B-A3B).

Needs transformers >= 5.26 (first release with ``qwen4_moe``), plus ``tiktoken`` and ``xgrammar``
for the checkpoint's tokenizer code. Run it from ``.venv-qwen4`` (scripts/qwen4/setup.sh); the
main ``.venv`` stays on transformers 5.23 so the earlier results remain reproducible.

Qwen4-35B-A3B has the same module layout as the pre-release "Qwen4-Exp" architecture that AirLLM
4.0.0 already supports (``AirLLMQwen4Exp``):

* a 40-layer hybrid MoE decoder under ``model.language_model``: Gated DeltaNet (30 layers) and
  sparse "QSA" attention (10 layers), 256 packed experts per layer (8 routed + 1 shared), and
  4 hyper-connection streams. There is no final RMSNorm; the output mix is
  ``hyper_connection_mixer``, which AirLLM streams in the "norm" slot.
* a 20B-parameter n-gram embedding (PLE), [160M x 128] bf16 = 41 GB, at one decoder layer,
  stored as 128 ``ngram_embedding.shard_N.weight`` tensors. Streaming it to the GPU every token
  would be absurd, and it does not fit in RAM either, so AirLLM keeps it as a file-backed mmap
  (``cpu_resident_marker``) and gathers the ~48 rows each token needs from disk.
* ``mtp.*`` (multi-token prediction head, 2B) is not used by transformers' generate and is never
  split.

What this subclass changes:

* text-only: the vision tower is not split or loaded (it would otherwise sit resident on the GPU),
  same as the Qwen3.5 text-only class in models.py.
* tokenizer: the checkpoint's own ``Qwen4Tokenizer`` (remote code) has no ``chat_template``
  attribute and its ``decode`` rejects tensors. The repo also ships a standard tokenizer under
  ``tokenizer-compat/`` whose Jinja template, with ``enable_thinking=False``, produces exactly the
  token ids of the official encoder with ``reasoning_effort="off"`` (checked for the benchmark
  prompt). We use that one, so the prompt is built like every other model's (thinking off).
"""

from __future__ import annotations

import os

from airllm.airllm_qwen4_exp import AirLLMQwen4Exp
from transformers import AutoTokenizer


class AirLLMQwen4(AirLLMQwen4Exp):
    """Qwen4 MoE (qwen4_moe), text-only."""

    def set_layer_names_dict(self):
        super().set_layer_names_dict()
        self.layer_names_dict["resident"] = []  # no vision tower

    def get_tokenizer(self, hf_token=None):
        compat = os.path.join(str(self.model_local_path), "tokenizer-compat")
        kwargs = {"token": hf_token} if hf_token is not None else {}
        if os.path.isfile(os.path.join(compat, "tokenizer.json")):
            return AutoTokenizer.from_pretrained(compat, **kwargs)
        return super().get_tokenizer(hf_token=hf_token)
