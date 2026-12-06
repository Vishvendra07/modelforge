from collections import Counter
from pathlib import Path
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

from .data import SEED


def quality(rows, predictions, labels):
    truth = [row["label"] for row in rows]
    ids = list(range(len(labels)))
    _, _, scores, samples = precision_recall_fscore_support(truth, predictions, labels=ids, zero_division=0)
    errors = Counter((labels[expected], labels[got] if got in ids else "invalid")
                     for expected, got in zip(truth, predictions, strict=True) if expected != got)
    return {
        "samples": len(rows), "exact_match": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=ids, average="macro", zero_division=0),
        "invalid": int(sum(prediction == -1 for prediction in predictions)),
        "per_intent": {
            label: {"f1": float(scores[index]), "samples": int(samples[index])}
            for index, label in enumerate(labels)
        },
        "common_errors": [[expected, got, count] for (expected, got), count in errors.most_common(20)],
    }


def baseline(data, seed=SEED):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(random_state=seed, max_iter=500, C=8.0),
    )
    model.fit([row["text"] for row in data.train], [row["label"] for row in data.train])
    return {
        split: quality(rows, model.predict([row["text"] for row in rows]), data.labels)
        for split, rows in (("validation", data.validation), ("test", data.test))
    }


def write_report(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)
