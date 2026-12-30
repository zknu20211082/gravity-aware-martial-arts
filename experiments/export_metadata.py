"""Write the clip lists and the participant splits of the study to metadata/.

    python experiments/export_metadata.py

    metadata/taijiquan_clips.csv    recordings with a reference label and whether they were analysed
    metadata/karate_kicks.csv       karate kicks in the order used by the analysis
    metadata/folds.csv              test participants of every cross-validation fold
    metadata/karate_groups.csv      random division of 36 athletes into three groups of 12
"""

import numpy as np
import pandas as pd
from karate_subsets import athlete_groups

from gravattn.paths import METADATA, PROCESSED, RESULTS
from gravattn.protocol import FOLDS, participant_folds
from gravattn.rules import CODES


def taijiquan_clips():
    labels = pd.read_csv(RESULTS / "quality_control" / "labels.csv", dtype={"code": str})
    with np.load(PROCESSED / "taijiquan.npz") as z:
        analysed = set(z["clip"].astype(str))
    table = labels.groupby("clip").agg(
        participant=("participant", "first"),
        technique=("technique", "first"),
        codes=("code", " ".join),
        kinect_recording=("paired", "first"),
    )
    table["analysed"] = table.index.isin(analysed)
    table["reason"] = np.where(table.analysed, "", "no paired Kinect recording")
    if not (table.analysed == table.kinect_recording).all():
        raise ValueError("the exclusion reasons do not match the analysed clips")
    table.to_csv(METADATA / "taijiquan_clips.csv")
    print(f"Taijiquan: {len(table)} labelled recordings, {table.analysed.sum()} analysed")


def karate_kicks():
    with np.load(PROCESSED / "karate_kicks.npz") as z:
        columns = ("trial", "participant", "technique", "condition", "leg")
        table = pd.DataFrame({c: z[c] for c in columns})
    table.index.name = "kick"
    table.to_csv(METADATA / "karate_kicks.csv")
    print(f"karate: {len(table)} kicks of {table.participant.nunique()} athletes")


def folds():
    rows = []
    for dataset in ("taijiquan", "karate"):
        with np.load(PROCESSED / f"{dataset}.npz") as z:
            participant, value = z["participant"], z["value"]
        for f, test in enumerate(participant_folds(participant, FOLDS[dataset])):
            use = np.isin(participant, test)
            counts = np.isfinite(value[use]).sum(0)
            rows.append(
                {
                    "dataset": dataset,
                    "fold": f,
                    "test_participants": " ".join(test),
                    "test_clips": use.sum(),
                    **{f"clips_{c}": n for c, n in zip(CODES, counts)},
                }
            )
    pd.DataFrame(rows).to_csv(METADATA / "folds.csv", index=False)
    with np.load(PROCESSED / "karate.npz") as z:
        groups = athlete_groups(z["participant"])
    rows = [(g, p) for g, group in enumerate(groups) for p in group]
    table = pd.DataFrame(rows, columns=["group", "participant"])
    table.to_csv(METADATA / "karate_groups.csv", index=False)


if __name__ == "__main__":
    taijiquan_clips()
    karate_kicks()
    folds()
