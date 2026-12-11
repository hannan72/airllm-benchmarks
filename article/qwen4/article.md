# Qwen4-35B-A3B on an 8 GB laptop GPU: AirLLM, Google's LiteRT-LM and llama.cpp

## The newest Qwen on an RTX 2070 laptop with 31 GB of RAM, next to the seven models I benchmarked before

Qwen released Qwen4-35B-A3B in December 2026. It is a mixture-of-experts model with 35B parameters,
of which 3B are active per token. It also has a 20B-parameter n-gram embedding table and a 2B
multi-token prediction head. In bf16 that is 114 GB of weights. Google's LiteRT community published a
29.4 GB LiteRT-LM package of it (litert-community/Qwen4-35B-A3B); its
model card asks for 24 GB of VRAM on a GPU or 32 GB of RAM on a CPU.

My laptop has an RTX 2070 Max-Q with 8 GB of VRAM and 31 GB of RAM. I ran Qwen4 on it in three ways,
with the same prompt as in [my earlier AirLLM benchmark](https://medium.com/@komari.hannan/running-a-27b-llm-on-an-8-gb-laptop-gpu-with-airllm-b80b5112fb65):

* **AirLLM**, tuned as before (NF4 on the weight matrices, no per-layer `gc.collect()`): 0.082 tokens/s with 3.3 GB of VRAM.
* **Google's LiteRT-LM** on the CPU: 2.56 tokens/s, first token after 12.7 s.
* **llama.cpp**, attention on the GPU, as many experts on the GPU as fit, the rest in RAM: 16.0 tokens/s, first token after 3.7 s.

llama.cpp is the clear winner at 16.0 tokens/s (195× AirLLM and 6.3× LiteRT-LM). It keeps the attention layers on the GPU and the experts in RAM, and reads only the 8 experts each token picks. Under AirLLM, Qwen4-35B-A3B is about as fast as the dense Qwen3.8-27B (0.082 vs 0.081 tokens/s): it streams 19.7 GB of layers from the SSD per token, all 256 experts of every layer, although each token uses 8 of them. LiteRT-LM ran on the CPU at 2.56 tokens/s; both of its GPU paths failed on this 8 GB card (the table has the errors).

![Decode speed of every model on the RTX 2070 laptop.](fig-laptop.png)

## Results

| Engine on the RTX 2070 laptop | Weights | Decode speed | Time to first token | Memory | Status |
|---|---|---|---|---|---|
| AirLLM 4.0 (tuned), GPU | NF4 on weight matrices, n-gram table mapped from the SSD | **0.082 tok/s** (12.2 s/token) | 13.2 s | VRAM 3.3 GB, RAM 3.0 GB | ok |
| LiteRT-LM, CPU (XNNPack) | .litertlm as shipped (29.4 GB) | **2.56 tok/s** | 12.7 s | RAM 18.7 GB, GPU +0.6 GB | ok |
| LiteRT-LM, GPU (WebGPU, ML Drift) | .litertlm | – | – | – | failed: out of GPU memory (Vulkan: VK_ERROR_OUT_OF_DEVICE_MEMORY) |
| LiteRT-LM, GPU (NVIDIA TensorRT-RTX) | .litertlm | – | – | – | failed: TensorRT-RTX can't compile bf16 for sm75 (no bf16 in this GPU's hardware); LiteRT-LM fell back to running without the plugin (0.62 tok/s) |
| llama.cpp, GPU + CPU (all experts in RAM) | GGUF Q4_K_M (32.9 GB) | **14.0 tok/s** | – | RAM 16.2 GB, GPU +3.2 GB | ok |
| llama.cpp, GPU + CPU (as many experts on the GPU as fit, the rest in RAM) | GGUF Q4_K_M (32.9 GB) | **16.0 tok/s** | 3.73 s | RAM 17.1 GB, GPU +7.2 GB | ok |

How it was measured: prompt "Explain how a CPU cache works in one short paragraph.", one request at a
time. AirLLM: greedy decoding, 16 new tokens, warm run (the second of two). LiteRT-LM:
its built-in `litert-lm benchmark` with 64 decode tokens; the answer text comes from
`litert-lm run` with greedy sampling and thinking off. llama.cpp: `llama-bench` with 64
generated tokens (2 repetitions); time to first token and the answer from `llama-completion` (greedy,
thinking off). Memory is the peak resident RAM (for LiteRT-LM and llama.cpp it includes
memory-mapped weights) and the GPU memory the run added.

## What it took to run Qwen4 under AirLLM

* **transformers 5.26**, which has the `qwen4_moe` architecture, in its own environment. AirLLM 4.0
  already had a class for the pre-release "Qwen4-Exp" layout, which Qwen4 follows: 40 layers of
  Gated DeltaNet and sparse attention, 256 experts per layer, four hyper-connection streams.
* **The n-gram table stays on the SSD.** Its 41 GB would fit neither in VRAM nor in RAM. AirLLM maps
  the file into memory and reads only the rows each new token needs.
* **A layer-by-layer splitter.** Every decoder layer is spread over shards 11–33 of the checkpoint, so
  AirLLM's own converter would hold most of the 72 GB of layer weights in RAM at once. Mine reads one
  layer at a time, straight from the Hugging Face Hub with parallel range requests, and copies the n-gram table shard by shard, deleting each shard after use.
  The result: 19.7 GB of 4-bit layers plus the 41 GB table
  (60.7 GB on disk), built in 69.4 minutes.
* **Tokenizer:** Qwen4 ships its own encoder. Its bundled "compat" chat template with thinking off
  produces exactly the same tokens, so the prompt is built like every other model's.
* **A self-test** builds a tiny random Qwen4 in the real file layout and checks the whole path
  against transformers before the 114 GB download starts.

## llama.cpp: the active experts only

No version of the model fits in 8 GB: the smallest GGUF is 21 GB, and ggml-org's 4-bit GGUF is
32.9 GB. llama.cpp splits it by kind of weight instead of by layer. Each layer's attention, router and shared expert run on the GPU;
the 256 routed experts stay in RAM (memory-mapped from the SSD) and run on the CPU, and only the 8 a
token picks are read. The 20B n-gram table is loaded lazily from disk. Two placements were measured:
`--n-cpu-moe 40` (every layer's experts in RAM) and `--fit-target 768` (llama.cpp moves as many experts
to the GPU as fit, leaving 768 MiB free). llama.cpp supports Qwen4 since its 3 December build; this
run used the prebuilt CUDA 12.8 release b13171.

Prompt processing is the weak spot: 46.9 tokens/s with auto-fit and 19.3 tokens/s with all experts in RAM, for a 64-token prompt. For a batch of 32 tokens or more, llama.cpp by default copies the experts it keeps in RAM to the GPU and runs them there (`--no-op-offload` turns this off), so each prompt costs a pass over PCIe. Fewer experts in RAM, less to copy.

## Output

AirLLM (16 tokens): "A CPU cache is a small, ultra-fast memory located inside or very close to"

LiteRT-LM: "A CPU cache is a small, ultra-fast memory layer situated between the CPU and main RAM, designed to bridge the speed gap between the processor and slower storage. It works by storing frequently accessed copies of data and instructions in…"

llama.cpp: "A CPU cache is a small, extremely fast memory built into (or immediately adjacent to) the processor that stores copies of recently used data and instructions from the much slower main memory (RAM). Because programs tend to reuse the same…"

Before its answer, Qwen4 under llama.cpp wrote a one-line plan ("The user wants a short paragraph explaining CPU cache. Keep it concise but informative."), although the chat template had switched thinking off.

## Takeaways

* "A3B" pays off only when the engine reads just the active experts. llama.cpp does, and runs a
  35B model at 16.0 tokens/s on an 8 GB laptop GPU. AirLLM streams all 256 experts of
  every layer and lands at the speed of a dense 27B model.
* When a model does not fit the GPU, split it by kind of weight, not by layer: attention on the GPU,
  experts in RAM. 3.2 GB of VRAM was enough for 14.0 tokens/s.
* For LiteRT-LM, the model card's 24 GB VRAM / 32 GB RAM requirements are the real dividing line: on
  8 GB its GPU backends fail, and the CPU path gives 2.56 tokens/s.
* Plan by the bytes read per token, not by the parameter count.

Code, raw results and the self-test: https://github.com/hannan72/airllm-benchmarks
