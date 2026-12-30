"""Convert the UMONS-TAICHI archives to compact arrays.

    python data_prep/prepare_umons.py --workers 4

Optical data (68 markers, 179 Hz): zero coordinates are missing values. Gaps are interpolated,
markers are combined into 30 landmarks, low-pass filtered at 8 Hz (fourth-order zero-phase
Butterworth filter) and resampled to 60 Hz. Kinect data (25 joints): resampled to 30 Hz and
filtered at 5 Hz. Files are read from the archives without extraction.
"""

import argparse
import pickle
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from gravattn.geometry import fill_gaps, interpolate
from gravattn.paths import PROCESSED
from gravattn.umons import CLIP_NAME, FPS_KINECT, FPS_OPTICAL, RAW

OPTICAL_ZIP = RAW / "Segmented_TSV.zip"
KINECT_ZIP = RAW / "Segmented_Kinect.zip"

# Landmark: markers that are averaged
LANDMARKS = {}
for s in "LR":
    LANDMARKS.update(
        {
            f"IAS_{s}": [f"{s}_IAS"],
            f"IPS_{s}": [f"{s}_IPS"],
            f"FTC_{s}": [f"{s}_FTC"],
            f"KNE_{s}": [f"{s}_FLE", f"{s}_FME"],
            f"ANK_{s}": [f"{s}_FAL", f"{s}_TAM"],
            f"FCC_{s}": [f"{s}_FCC"],
            f"FM1_{s}": [f"{s}_FM1"],
            f"FM2_{s}": [f"{s}_FM2"],
            f"FM5_{s}": [f"{s}_FM5"],
            f"SHO_{s}": [f"{s}AC"],
            f"ELB_{s}": [f"{s}_HLE", f"{s}_HME"],
            f"WRI_{s}": [f"{s}_RSP", f"{s}_USP"],
        }
    )
LANDMARKS["NECK"] = ["CLAV", "CV7"]
LANDMARKS["HEAD"] = ["LBHD", "RBHD", "RFHD", "LFHD"]
LANDMARKS["STRN"] = ["STRN"]
LANDMARKS["TV10"] = ["TV10"]


def lowpass(x, fps, cutoff):
    if len(x) < 30:
        return x
    return sosfiltfilt(butter(4, cutoff, fs=fps, output="sos"), x, axis=0)


def resample_rate(x, t, fps):
    return interpolate(x, t, np.arange(0, t[-1] + 1e-9, 1 / fps))


def parse_tsv(content):
    """Marker names, sampling rate and positions (frames, markers, 3) of a Qualisys TSV file."""
    header, pos = {}, 0
    while "MARKER_NAMES" not in header:
        end = content.index(b"\n", pos)
        key, *fields = content[pos:end].decode("latin1").rstrip("\r").split("\t")
        header[key] = fields
        pos = end + 1
    names = [n for n in header["MARKER_NAMES"] if n]
    fps, n_columns = float(header["FREQUENCY"][0]), 3 * len(names)
    lines = [line for line in content[pos:].splitlines() if line.strip()]
    values = content[pos:].split()
    if len(values) == n_columns * len(lines):
        X = np.array(values, dtype=float)
    else:  # some fields are empty
        X = np.full((len(lines), n_columns), np.nan)
        for i, line in enumerate(lines):
            fields = line.rstrip(b"\r\n").split(b"\t")[:n_columns]
            X[i, : len(fields)] = [float(v) if v.strip() else np.nan for v in fields]
    X = X.reshape(len(lines), len(names), 3)
    X[(X == 0).all(-1)] = np.nan
    return names, fps, X


def convert_optical(content):
    names, fps, X = parse_tsv(content)
    column = {n: i for i, n in enumerate(names)}
    out, incomplete = np.full((len(X), len(LANDMARKS), 3), np.nan), []
    for j, (landmark, markers) in enumerate(LANDMARKS.items()):
        found = [column[m] for m in markers if m in column]
        # Each marker is interpolated before averaging, so that a gap does not shift the mean
        filled = [fill_gaps(X[:, i]) for i in found]
        if found:
            out[:, j] = np.mean([x for x, _ in filled], 0)
        if len(found) < len(markers) or max(share for _, share in filled) > 0.1:
            incomplete.append(landmark)
    if np.isfinite(out).all():
        out = lowpass(out, fps, 8.0)
    x = resample_rate(out, np.arange(len(out)) / fps, FPS_OPTICAL)
    return x.astype(np.float32), {"duration": (len(X) - 1) / fps, "incomplete": incomplete}


def convert_kinect(content):
    rows = [line.split() for line in content.splitlines() if line.strip()]
    a = np.array(rows, dtype=float)
    t = (a[:, 0] - a[0, 0]) / 1000.0
    keep = np.r_[True, np.diff(t) > 0]
    a, t = a[keep], t[keep]
    x = a[:, 1:].reshape(len(a), 25, 3)
    x[(x == 0).all(-1)] = np.nan
    x = resample_rate(fill_gaps(x)[0], t, FPS_KINECT)
    return lowpass(x, FPS_KINECT, 5.0).astype(np.float32), {"duration": t[-1]}


def convert_part(names):
    """Convert some of the optical files. Empty exports are reported and skipped."""
    clips, failed = {}, {}
    with zipfile.ZipFile(OPTICAL_ZIP) as z:
        for name in names:
            clip = Path(name).stem
            try:
                clips[clip] = convert_optical(z.read(name))
            except (ValueError, IndexError, KeyError) as error:
                failed[clip] = str(error)
    return clips, failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    PROCESSED.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(KINECT_ZIP) as z:
        names = [n for n in z.namelist() if CLIP_NAME.search(n)]
        kinect = {Path(n).stem: convert_kinect(z.read(n)) for n in names}
    with open(PROCESSED / "umons_kinect.pkl", "wb") as f:
        pickle.dump(kinect, f, protocol=5)
    print(f"Kinect: {len(kinect)} clips", flush=True)

    with zipfile.ZipFile(OPTICAL_ZIP) as z:
        names = [n for n in z.namelist() if CLIP_NAME.search(n)]
    optical, failed = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for clips, errors in pool.map(convert_part, [names[i::60] for i in range(60)]):
            optical.update(clips)
            failed.update(errors)
    with open(PROCESSED / "umons_optical.pkl", "wb") as f:
        pickle.dump({"landmarks": list(LANDMARKS), "clips": optical}, f, protocol=5)
    print(f"Optical: {len(optical)} clips, {len(failed)} unreadable files {failed}")
    print(f"Paired: {len(set(kinect) & set(optical))} clips")


if __name__ == "__main__":
    main()
