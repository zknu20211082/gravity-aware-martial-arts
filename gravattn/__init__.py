"""Gravity-aware attention for measuring martial arts technique from skeleton data."""

import os

# NumPy (MKL) and PyTorch otherwise load two OpenMP runtimes on Windows
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

__version__ = "1.0.0"
