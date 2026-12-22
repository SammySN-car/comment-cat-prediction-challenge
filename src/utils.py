import random
import numpy as np
import yaml


def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def resolve_device(requested):
    """Downgrade ``device: cuda`` to ``cpu`` when no GPU is visible.

    torch is only used as an optional GPU probe; without it the requested value is
    returned unchanged and XGBoost falls back to CPU on its own.
    """
    if requested != 'cuda':
        return requested
    try:
        import torch
    except ImportError:
        return requested
    return 'cuda' if torch.cuda.is_available() else 'cpu'
