"""Run a local ModelForge experiment from data download through served evaluation."""
import argparse
from pathlib import Path
import subprocess
import sys


def stage(module, *args):
    subprocess.run([sys.executable, "-m", f"modelforge.{module}", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-source", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--quantizer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--mode", choices=("qlora", "cpu"), default="qlora")
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--quality-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    artifacts = ["--artifacts", args.artifacts]
    limit = ["--train-limit", args.train_limit] if args.train_limit is not None else []
    stage("train", "baseline", *artifacts, *limit)
    stage("train", "train", "--mode", args.mode, *artifacts, *limit, *(["--resume"] if args.resume else []))
    stage("export", *artifacts, "--llama-source", args.llama_source, "--quantizer", args.quantizer)
    quality_limit = ["--quality-limit", args.quality_limit] if args.quality_limit is not None else []
    stage("bench", *artifacts, "--server", args.server, "--gpu-layers", 99 if args.mode == "qlora" else 0,
          *quality_limit)


if __name__ == "__main__":
    main()
