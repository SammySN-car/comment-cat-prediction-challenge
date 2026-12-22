from xgboost import XGBClassifier

from src.utils import resolve_device


def build_xgb(config):
    config = dict(config)
    if 'device' in config:
        config['device'] = resolve_device(config['device'])
    return XGBClassifier(**config)
