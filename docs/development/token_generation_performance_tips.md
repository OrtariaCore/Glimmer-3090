# Token generation performance troubleshooting

## Verifying that the model is running on the GPU with CUDA
Make sure you compiled llama with the correct env variables according to [this guide](/docs/build.md#cuda), so that llama accepts the `-ngl N` (or `--n-gpu-layers N`) flag. When running llama, you may configure `N` to be very large, and llama will offload the maximum possible number of layers to the GPU, even if it's less than the number you configured. For example:
```shell
./llama-cli -m "path/to/model.gguf" -ngl 200000 -p "Please sir, may I have some "
```

When running llama, before it starts the inference work, it will output diagnostic information that shows whether cuBLAS is offloading work to the GPU. Look for these lines:
```shell
llama_model_load_internal: [cublas] offloading 60 layers to GPU
llama_model_load_internal: [cublas] offloading output layer to GPU
llama_model_load_internal: [cublas] total VRAM used: 17223 MB
... rest of inference
```

If you see these lines, then the GPU is being used.

## Verifying that the CPU is not oversaturated
llama accepts a `-t N` (or `--threads N`) parameter. It's extremely important that this parameter is not too large. If your token generation is extremely slow, try setting this number to 1. If this significantly improves your token generation speed, then your CPU is being oversaturated and you need to explicitly set this parameter to the number of the physical CPU cores on your machine (even if you utilize a GPU). If in doubt, start with 1 and double the amount until you hit a performance bottleneck, then scale the number down.

## Processing independent prompts with llama-server

For a single slot with long, independent prompts, compare `-b 2048 -ub 512` with `-b 2048 -ub 1024` at the same context size.
The larger microbatch can improve prompt throughput, but it needs more device memory for the attention mask and other work buffers.

For models that use context checkpoints, try `-np 1 -b 2048 -ub 1024 --no-cache-prompt --ctx-checkpoints 0` if each request starts from scratch.
This avoids splitting the end of the prompt to create checkpoints.
Keep checkpoints enabled if you need to resume from an earlier position in a shared prompt.
Compare prompt and generation throughput separately and check output quality, since changing batch boundaries can change rounding and token choices.

# Example of runtime flags effect on inference speed benchmark
These runs were tested on the following machine:
GPU: A6000 (48GB VRAM)
CPU: 7 physical cores
RAM: 32GB

Model: `TheBloke_Wizard-Vicuna-30B-Uncensored-GGML/Wizard-Vicuna-30B-Uncensored.q4_0.gguf` (30B parameters, 4bit quantization, GGML)

Run command: `./llama-cli -m "path/to/model.gguf" -p "An extremely detailed description of the 10 best ethnic dishes will follow, with recipes: " -n 1000 [additional benchmark flags]`

Result:

| command | tokens/second (higher is better) |
| - | - |
| -ngl 2000000 | N/A (less than 0.1) |
| -t 7 | 1.7 |
| -t 1 -ngl 2000000 | 5.5 |
| -t 7 -ngl 2000000 | 8.7 |
| -t 4 -ngl 2000000 | 9.1 |

## Experimental long-context fast profile for Muse Glimmer 1.5

Set `GGML_CUDA_GLIMMER_FAST=1` before starting the process to enable lossy page selection on CUDA sm_86 with Flash Attention and Q4_1 keys and values. Leave it unset for dense attention. Use this profile only for a single contiguous sequence without context shifts. The backend checks the cache names and shapes, so enable it only for this model.

Above 65536 cache rows, global layers 43, 47 and 51 score pages of 128 keys against the first query of each group of up to 32 queries. They retain 512 pages including the first four and last 32. The remaining layers keep their usual attention. Batches above 32 queries must be multiples of 32 and at most 2048 queries. Unsupported layouts use dense attention.

The full cache stays resident. Page selection can change retrieval, token probabilities and speculative acceptance. Check accuracy and throughput on your workload before enabling it.
