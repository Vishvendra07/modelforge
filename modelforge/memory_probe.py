"""Record device-wide VRAM on Windows, where process VRAM may be unavailable."""
from argparse import ArgumentParser
from pathlib import Path
from threading import Event, Thread
import subprocess

from .bench import finish, server
from .data import snapshot
from .evaluate import write_report


def device_bytes():
    result = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    return int(result.stdout.strip()) * 1024 ** 2


def probe(args, model, data):
    baseline = device_bytes()
    samples = [baseline]
    stopped = Event()

    def poll():
        while not stopped.wait(.5):
            try:
                samples.append(device_bytes())
            except (OSError, ValueError, subprocess.SubprocessError):
                continue

    observer = Thread(target=poll, daemon=True)
    observer.start()
    try:
        with server(args, args.artifacts / f"{model}.gguf", args.artifacts / "bench" / f"{model}-memory.log") as (
            client, endpoint, process,
        ):
            for row in data.test[:args.rows]:
                finish(client, endpoint, row, data.labels, cache_prompt=False)
            samples.append(device_bytes())
            return {
                "weight_variant":model, "scope":"device-wide, includes desktop and any other processes",
                "baseline_device_bytes":baseline, "peak_device_bytes":max(samples),
                "peak_minus_baseline_bytes":max(samples) - baseline,
                "sample_count":len(samples), "process_peak_rss_bytes":process.peak_rss,
                "process_peak_vram_bytes":process.peak_vram, "requests":args.rows,
            }
    finally:
        stopped.set()
        observer.join()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--port", type=int, default=8105)
    parser.add_argument("--rows", type=int, default=12)
    args = parser.parse_args()
    (args.artifacts / "bench").mkdir(parents=True, exist_ok=True)
    data = snapshot()
    report = [probe(args, variant, data) for variant in ("base-f16", "adapted-f16", "adapted-q4")]
    write_report(args.artifacts / "bench" / "device-memory.json", report)


if __name__ == "__main__":
    main()
