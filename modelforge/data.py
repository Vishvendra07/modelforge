from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

DATASET = "PolyAI/banking77"
DATASET_REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SEED = 173


@dataclass(frozen=True)
class Dataset:
    train: list
    validation: list
    test: list
    labels: list
    hashes: dict


def snapshot(seed=SEED, train_limit=None):
    import json

    files = {
        split: Path(hf_hub_download(
            DATASET, f"data/{split}-00000-of-00001.parquet",
            repo_type="dataset", revision=DATASET_REVISION,
        ))
        for split in ("train", "test")
    }
    hashes = {key: sha256(value.read_bytes()).hexdigest() for key, value in files.items()}
    train_table, test_table = (pq.read_table(files[key]) for key in ("train", "test"))
    metadata = json.loads(train_table.schema.metadata[b"huggingface"])
    labels = metadata["info"]["features"]["label"]["names"]
    train_rows, test_rows = train_table.to_pylist(), test_table.to_pylist()
    train, validation = train_test_split(
        train_rows, test_size=.15, stratify=[row["label"] for row in train_rows], random_state=seed,
    )
    if train_limit is not None and train_limit < len(train):
        if train_limit < len(labels) or len(train) - train_limit < len(labels):
            raise ValueError("Stratified limit must retain and exclude at least one row per label")
        train, _ = train_test_split(
            train, train_size=train_limit, stratify=[row["label"] for row in train], random_state=seed,
        )
    return Dataset(train, validation, test_rows, labels, hashes)


def messages(text, labels):
    # Codebook order follows the upstream label order and is frozen for every model.
    codebook = ", ".join(f"{identity}={label}" for identity, label in enumerate(labels))
    return [
        {"role":"system", "content":"Classify the banking support request. Return only one integer code. "
         "Allowed categories: " + codebook},
        {"role":"user", "content":text},
    ]


def parse_code(text, label_count):
    raw = text.strip()
    if re.fullmatch(r"0|[1-9][0-9]{0,1}", raw) is None:
        return -1
    value = int(raw)
    return value if value < label_count else -1
