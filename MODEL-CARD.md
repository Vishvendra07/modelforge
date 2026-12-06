# ModelForge intent adapter

The adapter is trained to emit one of 77 decimal intent IDs for an English banking support utterance. It is an experiment for offline benchmarking and local serving. The outputs are not decisions about credit, identity, or eligibility.

BANKING77 labels and the official test split are pinned to the original dataset revision. A stratified validation split is derived only from training. All model variants use the same system prompt and codebook. Exact match and macro F1 include invalid outputs as errors. Analysis reports frequent class confusions without attaching raw utterances to published result files.

The compared weight precision variants share a backend and decoding settings. CPU/GPU timing and peak process memory depend on runtime settings and the reference machine. Missing utilization or token usage is recorded as unavailable. Local runs establish evidence for this task and data only.

On Windows WDDM, the PyTorch CUDA allocator can exceed physical VRAM through shared system memory. Treat the allocator peak and physical VRAM as separate values.
