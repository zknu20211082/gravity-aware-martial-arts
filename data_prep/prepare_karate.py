"""Single kicks from the karate recordings: data/processed/karate_kicks.npz

    python data_prep/prepare_karate.py --workers 4

Front kicks (S02) and high roundhouse kicks (S04) are read from Karate.zip. Joint centres are the
Plug-in Gait virtual points stored in the C3D files, with markers as a substitute. A kick is
a peak of ankle height at least 0.35 m above the standing level. The segment runs from 1.2 s before
to 0.6 s after the peak and is resampled to 64 frames. Right-leg kicks are reflected, so that the
kicking leg is always the left one.
"""

import argparse
import re
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ezc3d
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from gravattn.geometry import JOINTS, angle, elevation, fill_gaps, mirror, resample
from gravattn.paths import DATA, METADATA, PROCESSED, results_dir
from gravattn.rules import kick_frame

ARCHIVE = DATA / "karate" / "Karate.zip"
TRIAL_NAME = re.compile(r"\d{4}-\d{2}-\d{2}-(B\d{4})-(S\d{2})-(E\d{2})-(T\d{2})")

# Three files are misnamed in the archive (correction by the data authors, 2 March 2023)
CORRECTED_NAME = {
    "2017-03-03-B0388-S05-E01-T02": "2017-03-03-B0388-S05-E02-T01",
    "2017-03-03-B0388-S05-E02-T01": "2017-03-03-B0388-S05-E01-T02",
    "2017-03-07-B0396-S03-E02-T01": "2017-03-07-B0396-S03-E01-T03",
}

# Virtual points and substitute markers for each joint
SOURCE = {
    "pelvis": (["PELO"], ["LASI", "RASI", "LPSI", "RPSI"]),
    "neck": (["TRXO"], ["CLAV", "C7"]),
    "head": (["HEDO"], ["LFHD", "RFHD", "LBHD", "RBHD"]),
    "l_sho": (["LHUP"], ["LSHO"]),
    "r_sho": (["RHUP"], ["RSHO"]),
    "l_elb": (["LHUO"], ["LELB"]),
    "r_elb": (["RHUO"], ["RELB"]),
    "l_wri": (["LRAO"], ["LWRA", "LWRB"]),
    "r_wri": (["RRAO"], ["RWRA", "RWRB"]),
    "l_hip": (["LFEP"], ["LASI", "LPSI"]),
    "r_hip": (["RFEP"], ["RASI", "RPSI"]),
    "l_kne": (["LFEO"], ["LKNE"]),
    "r_kne": (["RFEO"], ["RKNE"]),
    "l_ank": (["LTIO"], ["LANK"]),
    "r_ank": (["RTIO"], ["RANK"]),
    "l_toe": ([], ["LTOE"]),
    "r_toe": ([], ["RTOE"]),
}


def read_joints(path, participant):
    """Joint positions in millimetres, the sampling rate and the joints taken from markers."""
    c3d = ezc3d.c3d(str(path))
    point = c3d["parameters"]["POINT"]
    labels = point["LABELS"]["value"]
    X = c3d["data"]["points"][:3].transpose(2, 1, 0)
    fps = float(c3d["header"]["points"]["frame_rate"])
    prefix = f"{participant}:" if any(s.startswith(f"{participant}:") for s in labels) else ""
    column = {
        s[len(prefix) :]: i
        for i, s in enumerate(labels)
        if s.startswith(prefix) and (prefix or ":" not in s)
    }
    out, substituted = np.full((len(X), len(JOINTS), 3), np.nan), []
    for j, joint in enumerate(JOINTS):
        virtual, markers = SOURCE[joint]
        for names in (virtual, markers):
            found = [column[n] for n in names if n in column]
            if not found:
                continue
            p = X[:, found].copy()
            p[(p == 0).all(-1)] = np.nan
            if np.isfinite(p).all((1, 2)).mean() > 0.5:
                out[:, j] = np.mean([fill_gaps(p[:, i])[0] for i in range(len(found))], 0)
                if names is markers and virtual:
                    substituted.append(joint)
                break
    if point.get("UNITS", {}).get("value", ["mm"])[:1] == ["m"]:
        out *= 1000.0
    return out, fps, substituted


def find_kicks(X, fps):
    """(frame, leg) of the kicks in a recording, in temporal order."""
    kicks = []
    ground = np.percentile(np.minimum(X[:, 13, 2], X[:, 14, 2]), 10)
    for leg, ankle, other in (("L", 13, 14), ("R", 14, 13)):
        z = X[:, ankle, 2]
        distance = int(0.8 * fps)
        peaks, _ = find_peaks(z - ground, height=350, distance=distance, prominence=250)
        kicks += [(int(p), leg) for p in peaks if z[p] >= X[p, other, 2]]
    return sorted(kicks)


def process_file(job):
    """File record and kicks of one C3D file."""
    name, stature = job
    original = Path(name).stem
    trial = CORRECTED_NAME.get(original, original)
    participant, technique, condition, _ = TRIAL_NAME.search(trial).groups()
    record = {"file": original, "trial": trial, "participant": participant}
    record.update(technique=technique, condition=condition, error="")
    with zipfile.ZipFile(ARCHIVE) as z, tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "trial.c3d"
        path.write_bytes(z.read(name))
        try:
            X, fps, substituted = read_joints(path, participant)
        except (RuntimeError, KeyError, ValueError, IndexError) as error:
            return {**record, "error": str(error)}, []
    missing = [j for i, j in enumerate(JOINTS) if np.isnan(X[:, i]).any()]
    record.update(fps=fps, frames=len(X), missing=" ".join(missing))
    record["from_markers"] = " ".join(substituted)
    if missing:
        return record, []

    X = sosfiltfilt(butter(4, 12.0, fs=fps, output="sos"), X, axis=0)
    detected = find_kicks(X, fps)
    record["kicks"] = len(detected)
    kicks = []
    for peak, leg in detected:
        start, stop = peak - int(1.2 * fps), peak + int(0.6 * fps)
        if start < 0 or stop > len(X):
            continue
        hip, knee, ankle = (9, 11, 13) if leg == "L" else (10, 12, 14)
        segment = X[start:stop]
        f = kick_frame(segment[:, ankle], segment[:, hip])
        thigh = segment[f, knee] - segment[f, hip]
        shank = segment[f, ankle] - segment[f, knee]
        x = resample(segment, 64) / stature
        kicks.append(
            {
                "X": mirror(x) if leg == "R" else x,
                "participant": participant,
                "technique": technique,
                "condition": condition,
                "trial": trial,
                "leg": leg,
                "23a": float(elevation(segment[f, ankle] - segment[f, hip])),
                "23b": float(180 - angle(thigh, shank)),
            }
        )
    return record, kicks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    athletes = pd.read_csv(METADATA / "karate_athletes.csv").set_index("participant")
    with zipfile.ZipFile(ARCHIVE) as z:
        names = [n for n in z.namelist() if n.endswith(".c3d") and ("-S02-" in n or "-S04-" in n)]
    jobs = [(n, 10.0 * athletes.height[TRIAL_NAME.search(n)[1]]) for n in names]
    records, kicks = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for record, found in pool.map(process_file, jobs, chunksize=4):
            records.append(record)
            kicks += found
    pd.DataFrame(records).to_csv(results_dir("quality_control") / "karate_files.csv", index=False)

    # In condition E04 the recorded athlete is the defender and does not kick
    kicks = [k for k in kicks if k["condition"] != "E04"]
    X = np.array([k.pop("X") for k in kicks])
    columns = {c: np.array([k[c] for k in kicks]) for c in kicks[0]}
    np.savez(PROCESSED / "karate_kicks.npz", X=np.float32(X - X[:, :1, :1]), **columns)

    print(f"{len(records)} files, {sum(r['error'] != '' for r in records)} unreadable")
    print(f"{len(kicks)} kicks of {len(set(columns['participant']))} athletes")
    for t in ("S02", "S04"):
        found = pd.Series(columns["participant"][columns["technique"] == t]).value_counts()
        listed = athletes[t][found.index]
        print(f"{t}: {found.sum()} kicks, {listed.sum()} listed in the data paper")


if __name__ == "__main__":
    main()
