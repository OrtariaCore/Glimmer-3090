# Glimmer-3090

**Muse Glimmer 1.5 30B on one RTX 3090: about 108 tok/s generation and 2,400 tok/s prefill at 8K, with Meta's recommended sampling.**

A llama.cpp fork with CUDA kernels and DFlash2 speculative decoding tuned for the RTX 3090. It runs the unmodified Unsloth GGUF. Part of [OrtariaCore](https://github.com/OrtariaCore).

[Model files on Hugging Face](https://huggingface.co/OrtariaCore/Glimmer-3090-GGUF)

## Speed

| Generation, tok/s | llama.cpp baseline | Glimmer-3090 | Median gain per run |
|---|---:|---:|---:|
| 512 | 96.7 | **111.3** | **+26 %** |
| 8K | 86.7 | **107.9** | **+26 %** |
| 32K | 79.5 | **112.4** | **+21 %** |
| 128K (one text, 2 draws) | 108.7 | **124.4** | **+14 %** |

| Prefill, tok/s | llama.cpp baseline | Glimmer-3090 | Gain |
|---|---:|---:|---:|
| 512 | 1,407 | **1,988** | **+41 %** |
| 8K | 1,537 | **2,408** | **+57 %** |
| 32K | 1,458 | **2,321** | **+59 %** |
| 128K | 1,176 | **1,982** | **+69 %** |

| Generation at 8K, tok/s | Baseline | Glimmer-3090 | Median gain per run |
|---|---:|---:|---:|
| Code | 86.7 | **107.9** | +28 % |
| Prose | 63.0 | **78.6** | +32 % |
| Maths | 179.2 | **208.3** | +13 % |
| JSON | 190.7 | 193.0 | +8 % |

Same GGUF files and same session on one RTX 3090. DFlash2 on both sides, Meta's recommended sampling: temperature 1, top_p 0.95, top_k 64. Up to 32K: 12 texts (code, prose, JSON, maths), 2 draws each, 384 generated tokens; Glimmer-3090 is faster in 68 of 72 runs. The first two generation columns are medians over all runs, so their ratio is not the median gain. At 128K they are means of 2 draws and the gain is their ratio.

**The two sides do not use the same settings.** The baseline is llama.cpp `79513e8` with an F16 KV cache and `-ub 512`. Glimmer-3090 uses a Q4_1 KV cache on the global layers and `-ub 2048`. The tables compare two complete setups, so part of the prefill gain comes from the larger micro-batch.

Raw results: [`glimmer/results/`](glimmer/results).

## Web pages, one shot

Same prompt and same seed on both engines, one run each. Page lengths differ, so each image also shows the tokens, the total time and the time per 1,000 tokens.

![Bakery](glimmer/images/bakery.png)
![Synth](glimmer/images/synth.png)
![Solar system](glimmer/images/solar.png)

Four prompts were run with two seeds. Glimmer-3090 had higher tok/s on all 8 pages and took 12 % less time per 1,000 tokens overall. The images are from the second seed. The fourth prompt, a voxel island, is not shown: our page crashed on a JavaScript error with the first seed, and a cloud hides the island in the opening view with the second. One run per engine says nothing about page quality. All 16 runs: [`glimmer/results/pages.jsonl`](glimmer/results/pages.jsonl).

## Loading

| Launch to server ready | Memory-mapped (previous default) | 4 reader threads |
|---|---:|---:|
| File not in the Linux page cache (2 runs) | 25.4 s | **12.3 s** |
| File already in the page cache (3 runs, median) | 4.6 s | **3.9 s** |

The loader uses at most 4 reader threads, and never more than half of the logical cores. Set `LLAMA_LOAD_THREADS` to use fewer. The weights read back from the GPU are identical to a single-threaded load. Measured in a VM with a virtual disk, so cold times depend on your storage.

## Quick start

Linux, CUDA toolkit, 24 GB GPU.

```bash
git clone --depth 1 https://github.com/OrtariaCore/Glimmer-3090
cd Glimmer-3090
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real
cmake --build build -j 8 --target llama-server

hf download OrtariaCore/Glimmer-3090-GGUF --include "*.gguf" --local-dir models

glimmer/serve.sh models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
```

The OpenAI-compatible API is at `http://127.0.0.1:8080/v1`. The default context is 131,072 tokens; set `CTX`, `HOST` or `PORT` to change it. The 128K benchmark used about 19 GB of VRAM. The benchmarks ran with `--reasoning-effort low`, which you can add at the end of the command.

Use the script rather than plain `llama-server`: the decode optimizations are off by default.

## Vision

Image input works with the vision projector `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`:

```bash
MMPROJ=models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf glimmer/serve.sh models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf models/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
```

Checked on 4 short requests (a table, a chart, a logo, two images at once): every expected value was found, as with the baseline. With a 128K context it uses about 22.3 GB of VRAM. Video input is untested.

## What changed

- **Prefill:** a matmul path for Q4_K weights whose block scales are constant, INT8 flash attention for long causal prefill, and an implicit causal mask that shrinks the compute buffer.
- **Generation:** a 15-node DFlash2 draft tree that works at temperature 1, separate draft arenas, and fused Q4_K feed-forward kernels.
- **Loading:** parallel file reads with up to 4 threads into pinned memory.
- **Memory:** Q4_1 KV cache on the global layers, F16 on the sliding-window layers.

## Limits

- **1M context:** 14/16 codes retrieved against 15/16 with the older settings in one test. In another, 5/6 with `--spec-draft-n-max 7` and 6/6 with 15, the value used by the launch script. To use the older kernels above 262,144 tokens, set `GGML_CUDA_G256_MAX_KV=262144` and `GGML_CUDA_FATTN_INT8_MAX_KV=262144`.
- **Not lossless.** The KV cache is quantized and INT8 attention is approximate. At 128K, on one document, the KL divergence to exact attention went from 0.0715 (same Q4_1 KV cache, new kernels off) to 0.0553. All codes were retrieved at 128K on both sides.
- **JSON barely gains:** -1 % at 512, +8 % at 8K, +12 % at 32K.
- **Tested on one RTX 3090 under Linux only.** Other GPUs, Windows, video and parallel requests are untested.

## Credits

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and the ggml authors. The original README is in [README-llama.cpp.md](README-llama.cpp.md).
- Meta for [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), and [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) for the GGUF files.
- [Strata](https://github.com/Niko1221/Strata) (MIT): parts of the DFlash2 selector and Q4_K kernels are adapted from or inspired by it. See [licenses/LICENSE-strata](licenses/LICENSE-strata).

Code: MIT. Model: Apache 2.0, see also [Meta's usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
