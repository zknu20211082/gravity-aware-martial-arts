"""Change of the predictions of trained models under three-dimensional rotations (Section 6.2).

    python experiments/invariance_check.py

The saved models of B5 and of the gravity-aware network (first seed of every fold) are evaluated in
single precision on 200 Taijiquan clips before and after random rotations.
"""

import numpy as np
import torch

from gravattn.geometry import random_rotations
from gravattn.rules import CODES
from gravattn.training import ClipData, load_models

N_CLIPS, N_ROTATIONS = 200, 3


def main():
    data = ClipData("taijiquan")
    rng = np.random.default_rng(0)
    index = rng.choice(len(data.X), N_CLIPS, replace=False)
    X = data.X[index]
    technique, side = data.technique[index], data.side[index]
    rotations = torch.tensor(
        random_rotations(N_ROTATIONS, rng), dtype=torch.float32, device=X.device
    )
    applicable = torch.tensor(np.isfinite(data.value[index]), device=X.device)
    for method in ("B5", "ours"):
        largest = 0.0
        for _, seed, model, checkpoint in load_models("taijiquan", method):
            if seed != 0:
                continue
            sd = torch.tensor(checkpoint["sd"], dtype=torch.float32, device=X.device)
            with torch.no_grad():
                reference = model(X, technique, side)
                for R in rotations:
                    change = (model(X @ R.T, technique, side) - reference).abs() * sd
                    largest = max(largest, change[applicable].max().item())
        print(f"{method}: largest change {largest:.1e} in the units of the codes ({len(CODES)})")


if __name__ == "__main__":
    main()
