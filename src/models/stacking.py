from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.models.xgb import build_xgb


def build_stacking(config, models_config):
    """Stack LR + XGB + LinearSVC with an XGB meta-learner, using the per-model config."""
    xgb_config = models_config['xgb']
    meta = {k: xgb_config[k] for k in ('device', 'tree_method', 'random_state') if k in xgb_config}
    return StackingClassifier(
        estimators=[
            ('lr', LogisticRegression(**models_config['lr'])),
            ('xgb', build_xgb(xgb_config)),
            ('svm', LinearSVC(**models_config['svm'])),
        ],
        final_estimator=build_xgb(meta),
        stack_method='predict',
        cv=config.get('cv', 3),
        n_jobs=config.get('n_jobs', 1)
    )
