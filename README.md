# ModelForge

## Review the release

[Portfolio case study](https://vishvendrabhoomidi.com/work/modelforge) · [Evidence and walkthrough](RELEASE.md) · [GitHub release](https://github.com/Vishvendra07/modelforge/releases/tag/v0.1.2)


A local model adaptation and serving experiment for the BANKING77 intent taxonomy. It compares a lexical TF-IDF baseline, Qwen2.5 0.5B Instruct before adaptation, the LoRA-adapted checkpoint, and a Q4_K_M conversion of that same adapted checkpoint.

## Quick path

Prepare Python 3.11, install the [official PyTorch build](https://pytorch.org/get-started/locally/) for the target device, and install the pinned experiment dependencies.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m modelforge.train baseline
python -m modelforge.train train --mode qlora --train-limit 1540 --max-steps 2 --validation-loss-rows 8 --artifacts artifacts/preflight
python -m modelforge.train train --mode qlora
```

The two-step run checks the GPU, data, forward and backward paths, experiment logging, and adapter serialization. It does not qualify as the fine-tuning experiment. The full experiment uses the upstream training split minus a stratified validation split. CPU LoRA is explicitly supported with `--mode cpu --train-limit 1540`. Record the mode and sample count in any reported comparison.

## Run the complete pipeline

After installing the dependencies and provisioning the llama.cpp checkout and executables, use `python -m modelforge.run --llama-source PATH --server PATH --quantizer PATH`. Pass `--train-limit` for a bounded stratified run. Use `--resume` with the same training arguments and artifact directory to resume an interrupted checkpoint.

## Export and serve

Use llama.cpp b8077 or record the exact alternative revision and binary hashes. Install the converter dependencies from that checkout. The exporter takes a pinned original model and an adapter from the training run.

```sh
python -m modelforge.export --llama-source /path/to/llama.cpp --quantizer /path/to/llama-quantize
python -m modelforge.bench --server /path/to/llama-server --gpu-layers 99
```

The benchmark starts one loopback-only server per variant. It uses an explicit seed and the same prompt, decoding, backend, and runtime options. Pass `--gpu-layers 0` for CPU. `--quality-limit` is intended for smoke runs. Its reports identify the exact evaluated rows and label a subset explicitly.

## Evidence

- `artifacts/baseline.json` records lexical scores and versioned data.
- `artifacts/training.json` and `artifacts/mlruns` record adaptation parameters, losses, hardware, and run identity.
- `artifacts/bench` records paired quality reports, token timings, and measured process memory. The report uses elapsed compute time per 1,000 tasks and does not assume a cloud price.
- [Model card](MODEL-CARD.md) describes domain and evaluation limits.

The [BANKING77 dataset](https://huggingface.co/datasets/PolyAI/banking77) is attributed to PolyAI and its authors under CC BY 4.0. The [Qwen2.5 base](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) uses Apache 2.0. Transformer, PEFT, llama.cpp, and MLflow implementations are upstream dependencies. This project contributes experiment design, instrumentation, and evidence.
