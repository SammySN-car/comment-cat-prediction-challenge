import os

import numpy as np
import pandas as pd


def submission_ids(raw_test, sample_path=None):
    """IDs for the submission rows, aligned with the order of ``raw_test``.

    Predictions are made row-by-row on test.csv, so its own ``post_id`` column is
    the only safe source. Sample.csv is a fallback for a test file without IDs.
    """
    if 'post_id' in raw_test.columns:
        return raw_test['post_id'].to_numpy()
    if sample_path and os.path.exists(sample_path):
        sample = pd.read_csv(sample_path)
        if len(sample) == len(raw_test):
            return sample.iloc[:, 0].to_numpy()
    return np.arange(len(raw_test))


def create_submission(test_ids, preds, output_path='submission.csv'):
    submission = pd.DataFrame({
        'post_id': test_ids,
        'label': preds
    })
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")
    print(submission.head(10))
    return submission
