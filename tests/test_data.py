import numpy as np

from src.data import clean_text, handling_features, prepare_data
from tests.conftest import make_frame


def test_clean_text_strips_urls_and_symbols():
    assert clean_text("Visit http://a.b/c NOW #yay!") == "visit now yay!"
    assert clean_text(None) == "none"


def test_handling_features_fills_and_engineers(frame):
    out = handling_features(frame)
    assert {"created_date", "post_id"}.isdisjoint(out.columns)
    assert out[["race", "gender", "religion"]].isna().sum().sum() == 0
    assert set(out["disability"].unique()) <= {0, 1}
    assert (out["hour"] == 10).all()
    assert (out["emotion_total"] == frame[["emoticon_1", "emoticon_2", "emoticon_3"]].sum(axis=1)).all()


def test_hour_parses_mixed_timestamp_formats(frame):
    # Rows without fractional seconds used to raise ValueError and abort the run.
    frame.loc[0, "created_date"] = "2020-01-01 07:00:00+00:00"
    frame.loc[1, "created_date"] = "not a date"
    out = handling_features(frame)
    assert out.loc[0, "hour"] == 7
    assert out.loc[1, "hour"] == -1
    assert out["hour"].dtype.kind == "i"


def test_prepare_data_splits_label_and_columns():
    train, test = make_frame(), make_frame(n=10, with_label=False, seed=1)
    X, Y, test_out, cat_cols, num_cols = prepare_data(train, test)
    assert "label" not in X.columns and len(Y) == len(X)
    assert cat_cols == ["race", "gender", "religion"]
    assert "hour" in num_cols and "comment" not in num_cols
    assert np.isfinite(X[num_cols].to_numpy(dtype=float)).all()
    assert len(test_out) == 10
