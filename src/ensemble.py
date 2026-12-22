import pandas as pd


def create_submission(test_ids, preds, output_path='submission.csv'):
    submission = pd.DataFrame({
        'post_id': test_ids,
        'label': preds
    })
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")
    print(submission.head(10))
    return submission
