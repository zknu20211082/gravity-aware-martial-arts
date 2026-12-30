"""Locations of raw data, large outputs and published results.

DATA and OUTPUTS can be moved to another drive with the environment variables
GRAVATTN_DATA and GRAVATTN_OUTPUTS.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GRAVATTN_DATA", ROOT / "data"))
PROCESSED = DATA / "processed"
OUTPUTS = Path(os.environ.get("GRAVATTN_OUTPUTS", ROOT / "outputs"))
PREDICTIONS = OUTPUTS / "predictions"
MODELS = OUTPUTS / "models"
RESULTS = Path(os.environ.get("GRAVATTN_RESULTS", ROOT / "results"))
FIGURES = Path(os.environ.get("GRAVATTN_FIGURES", ROOT / "figures"))
METADATA = ROOT / "metadata"


def results_dir(name):
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path
