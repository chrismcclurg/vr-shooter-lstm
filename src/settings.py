"""Paths, configuration and device selection shared by all modules."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# The data lives in the vr-shooter-data repository, cloned next to this one.
# Set VR_SHOOTER_DATA to its data/ folder if it is somewhere else.
DATA = Path(os.environ.get("VR_SHOOTER_DATA", ROOT.parent / "vr-shooter-data" / "data"))
if not DATA.is_dir():
    raise FileNotFoundError(f"data not found at {DATA}: clone "
                            "https://github.com/chrismcclurg/vr-shooter-data or set VR_SHOOTER_DATA")
CFG = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text())


def device():
    """GPU if PyTorch can see one, else CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
