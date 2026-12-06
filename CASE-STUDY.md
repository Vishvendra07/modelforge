# ModelForge · Measuring adaptation against a simpler baseline

Can a small generative model learn a fixed banking intent taxonomy on a 4 GB GPU, and what does quantization change at serving time?

## Experiment design

BANKING77 defines 77 intent labels. The pipeline stratifies the upstream training partition into training and validation data and reserves the 3,080-row official test set for evaluation. It fits a TF-IDF logistic classifier and trains a QLoRA adapter on Qwen2.5-0.5B-Instruct. One served GGUF at a time receives the same numeric label prompt and greedy decoding. The timing run makes 288 streaming requests to each variant after warmup.

The training program writes the adapter and checkpoint separately. The exporter merges the adapter, converts base and adapted weights to F16, and quantizes the adapted GGUF with the Q4_K_M preset. The benchmark checkpoints individual predictions for recovery, then reports held-out quality and streaming performance independently.

## Results and decision

| Experiment | Exact match | Macro-F1 | p95 time to first token |
| --- | ---: | ---: | ---: |
| Base F16 | 4.35% | 0.0198 | 144.1 ms |
| Adapted F16 | 6.85% | 0.0524 | 142.6 ms |
| Adapted Q4_K_M preset | 9.81% | 0.0735 | 174.0 ms |
| TF-IDF logistic, matched 308 training rows | 57.31% | 0.5599 | — |
| TF-IDF logistic, full training partition | 89.97% | 0.8996 | — |

With one epoch and 77 optimizer steps on the RTX 2050, adaptation reduced invalid answers from nine to zero and improved held-out exact match. The quantized GGUF used 397.8 MB compared with 994.2 MB for adapted F16. It had higher first-token latency in this particular run. The classifier remains the candidate for this fixed-label task because it scored substantially better even when trained on the same 308 rows.

## Failure handling and limits

An interrupted server connection was retried against the same checkpointed row set. Variant-level records bind predictions to the weight hash and the recorded test indices. Windows WDDM did not report per-process VRAM, so the separate device-wide memory probe is reported as device-wide. One small adaptation run and one GPU cannot establish a general quantization or latency trend.

The [measured experiment](EVIDENCE.md), [model card](MODEL-CARD.md), and [reproduction commands](README.md) document the source revisions, timing, and adapter lineage.
