from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path
import argparse
import json
import platform
import random
import statistics
import subprocess
import threading
import time

import httpx
import psutil

from .data import DATASET_REVISION, SEED, messages, parse_code, snapshot
from .evaluate import quality, write_report


@dataclass
class Completion:
    prediction: int
    wall_seconds: float
    ttft_seconds: float | None
    completion_tokens: int | None


def finish(client, endpoint, row, labels, cache_prompt=False):
    content = []
    ttft = None
    generated = None
    start = time.perf_counter()
    with client.stream("POST", endpoint + "/v1/chat/completions", json={
        "model": "intent", "messages": messages(row["text"], labels),
        "temperature": 0, "seed": SEED, "max_tokens": 8, "stream": True,
        "stream_options":{"include_usage": True}, "cache_prompt": cache_prompt,
    }) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            for choice in event.get("choices", []):
                token = choice.get("delta", {}).get("content")
                if token:
                    if ttft is None:
                        ttft = time.perf_counter() - start
                    content.append(token)
            usage = event.get("usage")
            if usage:
                generated = usage.get("completion_tokens")
    wall = time.perf_counter() - start
    return Completion(parse_code("".join(content), len(labels)), wall, ttft, generated)


def complete_with_retry(client, endpoint, row, labels, cache_prompt):
    for attempt in range(3):
        try:
            return finish(client, endpoint, row, labels, cache_prompt)
        except (httpx.ReadError, httpx.ConnectError, httpx.RemoteProtocolError):
            if attempt == 2:
                raise
            time.sleep(.15 * (attempt + 1))

def percentile(values, percent):
    ordered = sorted(values)
    if not ordered:
        return None
    import math
    return ordered[max(0, math.ceil(percent * len(ordered)) - 1)]


def profile(results):
    ttfts = [row.ttft_seconds for row in results if row.ttft_seconds is not None]
    known_tokens = [row for row in results if row.completion_tokens is not None]
    times = [row.wall_seconds for row in results]
    return {
        "samples": len(results), "p50_ttft_seconds": percentile(ttfts, .50),
        "p95_ttft_seconds": percentile(ttfts, .95), "ttft_observations": len(ttfts),
        "p95_wall_seconds": percentile(times, .95),
        "tokens_per_wall_second": (
            sum(row.completion_tokens for row in known_tokens) /
            sum(row.wall_seconds for row in known_tokens) if known_tokens else None
        ),
        "completion_token_observations": len(known_tokens),
        "seconds_per_1000_tasks_at_concurrency_1": statistics.mean(times) * 1000,
    }


class Memory:
    def __init__(self, pid, measure_gpu):
        self.process = psutil.Process(pid)
        self.measure_gpu = measure_gpu
        self.peak_rss = 0
        self.peak_vram = None
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stopped.is_set():
            try:
                self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
            except psutil.NoSuchProcess:
                return
            if self.measure_gpu:
                try:
                    query = subprocess.run([
                        "nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
                    ], capture_output=True, text=True, check=False, timeout=3)
                    for line in query.stdout.splitlines():
                        cells = [item.strip() for item in line.split(",")]
                        if len(cells) == 2 and cells[0] == str(self.process.pid) and cells[1].isdigit():
                            self.peak_vram = max(self.peak_vram or 0, int(cells[1]) * 1024 ** 2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self.stopped.wait(1.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join()


@contextmanager
def server(args, model, logfile):
    endpoint = f"http://127.0.0.1:{args.port}"
    with logfile.open("w", encoding="utf-8") as logs:
        command = [
            str(args.server.resolve()), "-m", str(model.resolve()), "--alias", "intent",
            "--host", "127.0.0.1", "--port", str(args.port), "-t", str(args.threads),
            "-ngl", str(args.gpu_layers), "-c", "1536", "-np", "1", "--no-warmup",
        ]
        process = subprocess.Popen(command, stdout=logs, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(timeout=90, limits=httpx.Limits(max_keepalive_connections=0)) as client, Memory(process.pid, args.gpu_layers > 0) as memory:
                for _ in range(90):
                    if process.poll() is not None:
                        raise RuntimeError(f"llama-server exited: {logfile}")
                    try:
                        if client.get(endpoint + "/health", timeout=1).is_success:
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError(f"llama-server did not start: {logfile}")
                yield client, endpoint, memory
        finally:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def file_hash(file):
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def score_with_checkpoints(path, identity, rows, indices, predict):
    checkpoint = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            header = json.loads(stream.readline())
            if header != identity:
                raise ValueError(f"Benchmark checkpoint identity changed: {path}")
            for line in stream:
                record = json.loads(line)
                checkpoint[record["index"]] = record["prediction"]
    else:
        path.write_text(json.dumps(identity) + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for index, row in zip(indices, rows, strict=True):
            if index in checkpoint:
                continue
            prediction = predict(row)
            stream.write(json.dumps({"index":index, "prediction":prediction}) + "\n")
            checkpoint[index] = prediction
    return [checkpoint[index] for index in indices]


def main():
    parser = argparse.ArgumentParser(description="Benchmark three GGUF variants on the same BANKING77 workload.")
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--port", type=int, default=8105)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--quality-limit", type=int)
    parser.add_argument("--timing-rows", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    data = snapshot()
    report_dir = args.artifacts / "bench"
    report_dir.mkdir(parents=True, exist_ok=True)
    order = list(range(len(data.test)))
    random.Random(SEED).shuffle(order)
    quality_order = order if args.quality_limit is None else order[:args.quality_limit]
    rows = [data.test[index] for index in quality_order]
    timing_rows = [data.test[index] for index in order[:args.timing_rows]]

    for model in ("base-f16", "adapted-f16", "adapted-q4"):
        weights = args.artifacts / (model + ".gguf")
        if not weights.is_file():
            raise FileNotFoundError(weights)
        with server(args, weights, report_dir / (model + ".log")) as (client, endpoint, memory):
            for row in timing_rows[:3]:
                complete_with_retry(client, endpoint, row, data.labels, cache_prompt=False)
            fingerprints = {"weights":file_hash(weights), "dataset_revision":DATASET_REVISION,
                            "data":data.hashes, "seed":SEED, "threads":args.threads,
                            "gpu_layers":args.gpu_layers, "server":file_hash(args.server)}
            predictions = score_with_checkpoints(
                report_dir / (model + "-quality.jsonl"), fingerprints, rows, quality_order,
                lambda row: complete_with_retry(client, endpoint, row, data.labels, cache_prompt=True).prediction,
            )
            timing = [complete_with_retry(client, endpoint, row, data.labels, cache_prompt=False)
                      for _ in range(args.repeats) for row in timing_rows]
            result = {
                "model":model, "weight_hash":fingerprints["weights"], "weight_bytes":weights.stat().st_size,
                "dataset_revision":DATASET_REVISION, "dataset_hashes":data.hashes, "quality_indices":quality_order,
                "timing_indices":order[:args.timing_rows], "timing_repeats":args.repeats,
                "quality_covers_full_test":args.quality_limit is None, "seed":SEED, "host":platform.platform(),
                "server_sha256":fingerprints["server"], "gpu_layers":args.gpu_layers, "threads":args.threads,
                "peak_rss_bytes":memory.peak_rss, "peak_vram_bytes":memory.peak_vram,
                "quality":quality(rows, predictions, data.labels), "performance":profile(timing),
            }
            write_report(report_dir / (model + ".json"), result)
            write_report(report_dir / (model + "-timing.json"), [asdict(row) for row in timing])


if __name__ == "__main__":
    main()
