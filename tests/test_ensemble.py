import pandas as pd

from src.ensemble import create_submission, submission_ids


def test_submission_ids_come_from_test_not_sample(tmp_path):
    # Sample.csv in a different row order must not be used to label predictions.
    raw_test = pd.DataFrame({"post_id": ["b", "a", "c"]})
    sample = tmp_path / "Sample.csv"
    pd.DataFrame({"post_id": ["a", "b", "c"], "label": 0}).to_csv(sample, index=False)
    assert list(submission_ids(raw_test, str(sample))) == ["b", "a", "c"]


def test_submission_ids_fallbacks(tmp_path):
    no_id = pd.DataFrame({"x": [1, 2]})
    sample = tmp_path / "Sample.csv"
    pd.DataFrame({"id": [7, 8], "label": 0}).to_csv(sample, index=False)
    assert list(submission_ids(no_id, str(sample))) == [7, 8]
    assert list(submission_ids(no_id, str(tmp_path / "missing.csv"))) == [0, 1]


def test_create_submission_writes_csv(tmp_path):
    out = tmp_path / "sub.csv"
    create_submission(["x", "y"], [1, 3], str(out))
    df = pd.read_csv(out)
    assert list(df.columns) == ["post_id", "label"] and df["label"].tolist() == [1, 3]

