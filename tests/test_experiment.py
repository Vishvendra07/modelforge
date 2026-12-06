from modelforge.bench import Completion, percentile, profile
from modelforge.data import messages, parse_code
from modelforge.evaluate import quality


def test_response_format_is_strict():
    assert parse_code(" 76 ", 77) == 76
    assert parse_code("0", 77) == 0
    for value in ("77", "026", "I choose 2", "-1", "2.0", "2, 1"):
        assert parse_code(value, 77) == -1
    assert messages("payment failed", ["test_label"])[1]["content"] == "payment failed"


def test_metrics_keep_invalid_in_denominator():
    result = quality([{"label":0}, {"label":1}], [0, -1], ["a", "b"])
    assert result["exact_match"] == .5
    assert result["macro_f1"] == .5
    assert result["invalid"] == 1


def test_timing_is_explicit_about_unavailable_usage():
    result = profile([Completion(0, .5, .25, None), Completion(1, 1, None, 2)])
    assert result["p95_ttft_seconds"] == .25
    assert result["p95_wall_seconds"] == 1
    assert result["completion_token_observations"] == 1
    assert result["seconds_per_1000_tasks_at_concurrency_1"] == 750
    assert percentile([], .95) is None


def test_quality_checkpoint_skips_previously_scored_rows(tmp_path):
    from modelforge.bench import score_with_checkpoints

    path = tmp_path / "scores.jsonl"
    predict = lambda row: row["label"]
    fingerprint = {"data": "sample", "weights": "sample"}
    assert score_with_checkpoints(path, fingerprint, [{"label": 1}], [7], predict) == [1]
    assert score_with_checkpoints(path, fingerprint, [{"label": 2}, {"label": 3}], [7, 9], predict) == [1, 3]
