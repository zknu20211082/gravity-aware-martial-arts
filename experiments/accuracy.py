"""Prediction errors, participant-level contrasts and critical tilts (Tables 4, 5, A1, A3, A4).

    python experiments/accuracy.py

The primary contrast is the interaction between model and measure type: the difference in nMAE
between B5 and the gravity-aware model on gravity-dependent codes minus the same difference on
joint-angle codes. The other contrasts form one Benjamini-Hochberg family per data set.
The comparison of the networks with optical input is reported without adjustment.
"""

import json

import numpy as np
import pandas as pd

from gravattn.evaluation import Predictions
from gravattn.paths import RESULTS, results_dir
from gravattn.protocol import METHODS
from gravattn.rules import KIND
from gravattn.statistics import benjamini_hochberg, bootstrap_ci, contrast

DATASETS = ("taijiquan", "karate")
KINDS = ("gravity", "joint")
N_CROSSING_RESAMPLES = 5000
NO_CROSSING = 1000.0  # placeholder beyond the tested range of tilts


def errors_by_code(P, methods):
    rows = []
    for m in methods:
        for c in P.codes:
            mae = np.nanmean(P.participant_mae(m, c))
            rows.append(
                {"method": m, "code": c, "kind": KIND[c], "MAE": mae, "nMAE": mae / P.sd[c]}
            )
    return pd.DataFrame(rows)


def summarize(nmae, methods):
    rows = []
    for m in methods:
        row = {"method": m}
        for kind in KINDS:
            lo, hi = bootstrap_ci(nmae[m, kind])
            row.update({kind: np.nanmean(nmae[m, kind]), f"{kind}_lo": lo, f"{kind}_hi": hi})
        rows.append(row)
    return pd.DataFrame(rows)


def contrasts(nmae, methods):
    advantage = {k: nmae["B5", k] - nmae["ours", k] for k in KINDS}
    rows = [contrast("interaction", advantage["gravity"] - advantage["joint"])]
    rows += [contrast(f"B5 - ours, {k}", advantage[k]) for k in KINDS]
    for m in methods:
        if m not in ("ours", "B5") and not m.endswith("optical"):
            rows += [contrast(f"{m} - ours, {k}", nmae[m, k] - nmae["ours", k]) for k in KINDS]
    rows = pd.DataFrame(rows)
    rows["q"] = np.nan
    rows.loc[1:, "q"] = benjamini_hochberg(rows.p.values[1:])
    return rows


def first_crossing(tilts, advantage):
    """Tilt at which a positive advantage over B5 vanishes, by linear interpolation."""
    for i in range(1, len(tilts)):
        a, b = advantage[i - 1], advantage[i]
        if a > 0 >= b:
            return tilts[i - 1] + (tilts[i] - tilts[i - 1]) * a / (a - b)
    return NO_CROSSING if advantage[0] > 0 else 0.0


def critical_tilts(curves):
    """Critical tilt relative to B5 with percentile intervals over participants."""
    curves = curves[curves.kind == "gravity"]
    table = {
        m: g.pivot(index="tilt", columns="participant", values="nMAE")
        for m, g in curves.groupby("method")
    }
    tilts = table["B5"].index.values
    rng = np.random.default_rng(0)
    out = {}
    for m in ("ours", "ours_tiltaug", "B3", "B6", "B0c"):
        if m not in table:
            continue
        advantage = (table["B5"] - table[m]).values
        n = advantage.shape[1]
        resampled = [
            first_crossing(tilts, advantage[:, rng.integers(0, n, n)].mean(1))
            for _ in range(N_CROSSING_RESAMPLES)
        ]
        lo, hi = np.quantile(resampled, [0.025, 0.975])
        out[m] = {"critical_tilt": first_crossing(tilts, advantage.mean(1)), "lo": lo, "hi": hi}
    return out


def tilt_curves(curves):
    rows = []
    for (m, kind, degrees), g in curves.groupby(["method", "kind", "tilt"]):
        lo, hi = bootstrap_ci(g.nMAE)
        rows.append((m, kind, degrees, np.nanmean(g.nMAE), lo, hi))
    return pd.DataFrame(rows, columns=["method", "kind", "tilt", "nMAE", "lo", "hi"])


def main():
    out = results_dir("accuracy")
    for dataset in DATASETS:
        P = Predictions(dataset)
        methods = [m for m in METHODS if m in P.value]
        nmae = {(m, k): P.participant_nmae(m, P.codes_of(k)) for m in methods for k in KINDS}
        subjects = pd.DataFrame({f"{m}|{k}": v for (m, k), v in nmae.items()}, P.participants)
        subjects.to_csv(out / f"{dataset}_participants.csv", index_label="participant")
        errors_by_code(P, methods).to_csv(out / f"{dataset}_codes.csv", index=False)
        summary = summarize(nmae, methods)
        summary.to_csv(out / f"{dataset}_summary.csv", index=False)
        tests = contrasts(nmae, methods)
        tests.to_csv(out / f"{dataset}_contrasts.csv", index=False)
        if "ours_optical" in methods:
            optical = [
                contrast(f"B5 - ours, {k}", nmae["B5_optical", k] - nmae["ours_optical", k])
                for k in KINDS
            ]
            optical = pd.DataFrame(optical)
            optical.to_csv(out / f"{dataset}_optical_contrasts.csv", index=False)
            print(f"\n{dataset}, optical input\n{optical.round(4).to_string()}")

        curves = pd.read_csv(RESULTS / "predictions" / f"{dataset}_tilt.csv")
        tilt_curves(curves).to_csv(out / f"{dataset}_tilt.csv", index=False)
        critical = critical_tilts(curves)
        path = out / f"{dataset}_critical_tilt.json"
        path.write_text(json.dumps(critical, indent=1), encoding="utf-8")

        print(f"\n{dataset}\n{summary.round(3).to_string()}\n{tests.round(4).to_string()}")
        for m, x in critical.items():
            print(f"critical tilt {m}: {x['critical_tilt']:.1f} [{x['lo']:.1f}, {x['hi']:.1f}]")


if __name__ == "__main__":
    main()
