from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import subprocess
import sys

from .data import MODEL, MODEL_REVISION


def convert(converter, source, destination):
    temporary = destination.with_suffix(".incomplete")
    subprocess.run([sys.executable, str(converter), str(source), "--outtype", "f16",
                    "--outfile", str(temporary)], check=True)
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description="Merge an adapter and export base, adapted, and quantized GGUF.")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--quantizer", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    directory = args.artifacts.resolve()
    base = Path(snapshot_download(MODEL, revision=MODEL_REVISION,
                                  allow_patterns=["*.json", "*.safetensors", "*.txt"]))
    converter = args.llama_source / "convert_hf_to_gguf.py"
    with TemporaryDirectory(prefix="merged-", dir=directory) as temporary:
        merged = Path(temporary)
        tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, low_cpu_mem_usage=True, use_kernels=False)
        adapted = PeftModel.from_pretrained(model, directory / "adapter").merge_and_unload()
        adapted.save_pretrained(merged, safe_serialization=True)
        tokenizer.save_pretrained(merged)
        del adapted, model
        convert(converter, merged, directory / "adapted-f16.gguf")
    convert(converter, base, directory / "base-f16.gguf")
    target = directory / "adapted-q4.gguf"
    temporary = target.with_suffix(".incomplete")
    subprocess.run([str(args.quantizer.resolve()), str(directory / "adapted-f16.gguf"),
                    str(temporary), "Q4_K_M"], check=True)
    temporary.replace(target)


if __name__ == "__main__":
    main()
