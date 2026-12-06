"""Model registry and AirLLM class selection."""

from __future__ import annotations

import os

import airllm_compat  # noqa: F401  (patches AirLLM for transformers 5.2x)
from airllm import AirLLMQwen3_5, AutoModel

from airllm_gemma4 import AirLLMGemma4


class AirLLMQwen3_5TextOnly(AirLLMQwen3_5):
    """AirLLM's stock Qwen3.5/3.8 class keeps the vision tower resident on the GPU.

    These benchmarks are text-only, so the vision tower is not split or loaded. That keeps
    VRAM numbers comparable with the (text-only) Gemma 4 adapter. Use ``--stock`` to run
    AirLLM's unmodified class instead.
    """

    def set_layer_names_dict(self):
        super().set_layer_names_dict()
        self.layer_names_dict["resident"] = []


from model_list import MODELS  # noqa: E402,F401


def airllm_class_for(repo_id: str, stock: bool = False):
    """Return the AirLLM class to use, or None to let ``AutoModel`` decide."""
    if repo_id.startswith("Qwen/Qwen4-") or os.path.basename(repo_id.rstrip("/")).startswith("Qwen4-"):
        from airllm_qwen4 import AirLLMQwen4  # needs transformers >= 5.26 (.venv-qwen4)

        return AirLLMQwen4
    if "gemma-4" in repo_id.lower():
        return AirLLMGemma4  # no stock class exists in AirLLM 4.0.0
    if stock:
        return None
    if repo_id.startswith("Qwen/Qwen3."):
        return AirLLMQwen3_5TextOnly
    return None


def build(repo_id: str, stock: bool = False, **kwargs):
    cls = airllm_class_for(repo_id, stock)
    if cls is None:
        return AutoModel.from_pretrained(repo_id, **kwargs)
    return cls(repo_id, **kwargs)
