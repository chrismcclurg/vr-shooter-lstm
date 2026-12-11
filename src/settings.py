"""Paths, configuration and device selection shared by all modules."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text())


def device():
    """GPU if PyTorch can see one, else CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
