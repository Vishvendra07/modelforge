# ModelForge measured BANKING77 experiment

Trained Qwen2.5-0.5B-Instruct with QLoRA for one epoch and 77 optimizer steps on a seeded, stratified 308-row training subset. Training ran on an NVIDIA GeForce RTX 2050 and took 334 seconds including the validation-loss pass. Training loss was 1.4393 and validation loss was 1.2545 on 24 validation examples. MLflow run `68fed246a0224b838094ac801412931d` recorded the experiment. The official 3,080-row test set was held out of training and validation.

| Variant | Exact match | Macro-F1 | Invalid | Weight file | p95 first token | Tokens per wall second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF logistic baseline, full training partition | 89.97% | 0.8996 | 0 | — | — | — |
| TF-IDF logistic baseline, same 308 rows | 57.31% | 0.5599 | 0 | — | — | — |
| Base F16 | 4.35% | 0.0198 | 9 | 994.2 MB | 144.1 ms | 17.1 |
| Adapted F16 | 6.85% | 0.0524 | 0 | 994.2 MB | 142.6 ms | 17.4 |
| Adapted Q4 preset | 9.81% | 0.0735 | 0 | 397.8 MB | 174.0 ms | 18.8 |

The language models used the same numeric intent codebook, greedy decoding, and llama.cpp b8077 CUDA serving stack. Each variant scored all 3,080 test examples. Timing used 288 streaming responses per variant, from three repeats of 96 seeded examples. Timing disabled prompt-cache reuse. Quality evaluation reused stable prompt prefixes. Measured wall time per 1,000 timing requests at concurrency one was 141.7 seconds for base F16, 135.5 seconds for adapted F16, and 139.6 seconds for adapted Q4. Absolute latency is specific to the reference desktop.

The adapted Q4 file was 60.0% smaller than adapted F16. The quantizer used the Q4_K_M preset and reported fallback tensor types for some tensor dimensions. The Q4 result had higher held-out F1 and higher p95 first-token latency than adapted F16 in this run. The comparison establishes the observed trade-off for these weights and this dataset. The matched-data TF-IDF baseline outperformed both adapted variants, so the generative path remains an experiment for this task.

The benchmark captured peak process RSS for all three servers. A separate ten-request memory probe measured device-wide peaks of 1,355 MiB for each F16 variant and 773 MiB for adapted Q4. Windows WDDM did not expose per-process VRAM in these runs. PyTorch's recorded CUDA allocator peak includes shared system memory under WDDM and should be interpreted separately from the GPU's physical capacity.

The adapter archive SHA-256 is `86fd290fd95b421d83be3b46255a84533aa07b7d91aae791aa5d755075e4bde6`. The three benchmark receipts record the exact GGUF hashes, dataset revision, request timing, common errors, and per-intent metrics. The measured environment manifest records the dependencies used for these results.

The current dependency profile passed its dependency scan and a one-step offline QLoRA compatibility check with remote kernel loading disabled. The measured comparison uses the separately recorded benchmark environment.
