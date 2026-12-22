import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_frame(n=40, with_label=True, seed=0):
    rng = np.random.default_rng(seed)
    words = ["good", "bad", "awful", "great", "meh", "http://x.io", "LOL!!", "ok"]
    df = pd.DataFrame({
        "post_id": [f"p{i}" for i in range(n)],
        "comment": [" ".join(rng.choice(words, size=6)) for _ in range(n)],
        "upvote": rng.integers(0, 50, n),
        "downvote": rng.integers(0, 10, n),
        "emoticon_1": rng.integers(0, 3, n),
        "emoticon_2": rng.integers(0, 3, n),
        "emoticon_3": rng.integers(0, 3, n),
        "if_1": rng.integers(0, 2, n),
        "if_2": rng.integers(0, 2, n),
        "race": rng.choice(["a", "b", None], n),
        "gender": rng.choice(["m", "f", None], n),
        "religion": rng.choice(["x", "y", None], n),
        "disability": rng.choice(["0", "1", "nan"], n),
        "created_date": ["2020-01-01 10:30:00.123456+00:00"] * n,
    })
    if with_label:
        df["label"] = np.arange(n) % 4
    return df


@pytest.fixture
def frame():
    return make_frame()
