"""Write the result tables of the paper to results/tables as CSV files.

    python experiments/make_tables.py

All values are read from the result files of the other scripts.
"""

import json
import re

import numpy as np
import pandas as pd

from gravattn.paths import RESULTS, results_dir
from gravattn.protocol import METHODS
from gravattn.rules import CODES, KIND, UNIT

DATASETS = {"taijiquan": "Taijiquan", "karate": "Karate"}
SCHEMES = {"A": "A, random clips", "B": "B, pooled residuals", "C": "C, hierarchical"}
MODELS = {"qwen-9b": "Qwen3.5-9B", "qwen-vl-2b": "Qwen3-VL-2B"}
CONDITIONS = {
    "name": "Name only",
    "evidence": "Evidence in prompt",
    "constrained": "Evidence and constraint",
}
MISSING = "–"


def minus(text):
    """Typographic minus signs, without a sign for values that are rounded to zero."""
    return re.sub(r"-(?=0\.0+(?!\d))", "", text).replace("-", "−")


def number(value, digits):
    return minus(f"{value:.{digits}f}") if np.isfinite(value) else MISSING


def interval(value, lo, hi, digits=2, sign=""):
    if not np.isfinite(value):
        return MISSING
    return minus(f"{value:{sign}.{digits}f} [{lo:{sign}.{digits}f}, {hi:{sign}.{digits}f}]")


def percent_interval(value, lo, hi):
    if not np.isfinite(value):
        return MISSING
    return f"{100 * value:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def p_value(p):
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def read(path, **kwargs):
    return pd.read_csv(RESULTS / path, dtype={"code": str}, **kwargs)


def table_4():
    """Normalized mean absolute error of all methods."""
    summaries = {d: read(f"accuracy/{d}_summary.csv", index_col="method") for d in DATASETS}
    rows = []
    for m in ("const", "B0", "B0c", "B6", "B1", "B2", "B3", "B4a", "B4b", "B5", "ours"):
        row = {"Method": METHODS[m]}
        for d, name in DATASETS.items():
            for kind in ("gravity", "joint"):
                cell = MISSING
                if m in summaries[d].index:
                    s = summaries[d].loc[m]
                    cell = interval(s[kind], s[f"{kind}_lo"], s[f"{kind}_hi"])
                row[f"{name}, {kind}"] = cell
        rows.append(row)
    return rows


def table_5():
    """Primary and component contrasts."""
    rows = []
    for d, name in DATASETS.items():
        contrasts = read(f"accuracy/{d}_contrasts.csv", index_col="contrast")
        for c in ("interaction", "B5 - ours, gravity", "B5 - ours, joint"):
            r = contrasts.loc[c]
            rows.append(
                {
                    "Dataset": name,
                    "Contrast": minus(c),
                    "nMAE difference [95% CI]": interval(r["mean"], r.lo, r.hi, 3),
                    "dz": number(r.dz, 2),
                    "Positive contrasts": f"{r.positive:.0f}/{r.n:.0f}",
                    "P": p_value(r.p),
                }
            )
    return rows


def table_6():
    """Terms of the comparison in Section 4 for the Taijiquan measures."""
    condition = read("sensor/condition.csv")
    posture = read("posture/taijiquan_codes.csv", index_col="code").upper_bound
    rows = []
    for r in condition.itertuples():
        bound = number(posture[r.code], 2) if r.kind == "gravity" else "0"
        rows.append(
            {
                "Code": r.code,
                "Type": r.kind,
                "SD": number(r.sd, 2),
                "r0": number(r.r0, 2),
                "L": number(r.L, 2),
                "r0 + L": number(r.r0_plus_L, 2),
                "B5, optical input": number(r.B5_optical_input, 2),
                "Upper bound of v from posture": bound,
                "Ours, sensor input": number(r.ours_sensor_input, 2),
                "B5, sensor input": number(r.B5_sensor_input, 2),
            }
        )
    return rows


def table_7():
    """Coverage of prediction intervals for new participants."""
    rows = []
    for r in read("coverage/summary.csv").itertuples():
        unit = "grades" if r.data.startswith("Karate") else "SD"
        rows.append(
            {
                "Dataset, model": r.data,
                "Scheme": SCHEMES[r.scheme],
                "Nominal": f"{100 * r.nominal:.0f}%",
                "Coverage [95% CI]": percent_interval(r.coverage, r.lo, r.hi),
                "Minimum": f"{100 * r.minimum:.0f}%",
                "Median half-width": f"{r.median_half_width:.2f} {unit}",
            }
        )
    return rows


def table_8():
    """Brier scores for panels that disagree."""
    brier = read("judges/brier.csv")
    brier = brier[brier.scope == "disagreement"].set_index(["threshold", "method"])
    columns = {
        "majority, plug-in": "h(k/4) minus k/4",
        "majority, posterior": "Equation (10) minus k/4",
        "majority, population mean": "h(population mean) minus k/4",
    }
    rows = []
    for threshold in (6, 7, 8):
        share = brier.loc[(threshold, "share")]
        row = {
            "Vote": f"score < {threshold}",
            "Dives": f"{share.dives:.0f}",
            "Brier score of k/4": number(share.brier, 4),
        }
        for method, column in columns.items():
            r = brier.loc[(threshold, method)]
            row[column] = interval(r.difference, r.lo, r.hi, 4, "+")
        rows.append(row)
    return rows


def table_9(path="explanations/summary.csv"):
    """Agreement of generated explanations with the measurements."""
    summary = read(path)
    summary = summary[summary.lang == "both"].set_index(["model", "condition"])
    columns = {
        "numbers_supported": "Numerical agreement",
        "wrong_direction": "Wrong direction",
        "wrong_criterion": "Wrong criterion",
        "omitted": "Omitted deviations",
        "unsupported_code": "Unsupported codes",
    }
    rows = []
    for model, name in MODELS.items():
        for condition, text in CONDITIONS.items():
            r = summary.loc[(model, condition)]
            row = {"Model": name, "Condition": text}
            for key, column in columns.items():
                row[column] = percent_interval(r[key], r[f"{key}_lo"], r[f"{key}_hi"])
            rows.append(row)
    return rows


def table_a1():
    """Taijiquan measures and mean absolute errors in their own units."""
    labels = read("quality_control/labels.csv")
    labels = labels[labels.paired]
    errors = read("accuracy/taijiquan_codes.csv").pivot(
        index="code", columns="method", values="MAE"
    )
    rows = []
    for code in CODES:
        d = labels[labels.code == code]
        rate = d.groupby("participant").deviation.mean()
        has_limit = code != "59"
        rows.append(
            {
                "Code": f"{code} ({KIND[code]})",
                "Unit": UNIT[code],
                "Clips": len(d),
                "Median": number(d.value.median(), 1),
                "SD": number(d.value.std(ddof=0), 2),
                "Deviations": f"{100 * d.deviation.mean():.0f}%" if has_limit else MISSING,
                "Both outcomes": ((rate > 0) & (rate < 1)).sum() if has_limit else MISSING,
                "Constant": number(errors.const[code], 1),
                **{m: number(errors[m][code], 1) for m in ("B0c", "B6", "B3", "B5")},
                "Ours": number(errors.ours[code], 1),
            }
        )
    return rows


def table_a2():
    """Balanced accuracy of the decisions for other limits."""
    rows = []
    for r in read("accuracy/threshold_sensitivity.csv").itertuples():
        rows.append(
            {
                "Dataset": DATASETS[r.dataset],
                "Code": r.code,
                "Limit": str(r.limit).capitalize(),
                "Deviations": f"{100 * r.deviation_rate:.0f}%",
                "Both outcomes": r.participants_with_both,
                "Ours": number(r.ours, 2),
                **{m: number(getattr(r, m), 2) for m in ("B5", "B3", "B0c", "B6")},
            }
        )
    return rows


def table_a3():
    """Secondary contrasts on the Taijiquan data."""
    contrasts = read("accuracy/taijiquan_contrasts.csv", index_col="contrast")
    methods = ["const", "B0", "B0c", "B6", "B1", "B2", "B3", "B4a", "B4b"]
    methods += ["ours_tiltaug", "ours_pre", "ours_logdist", "ours_notime"]
    rows = []
    for m in methods:
        gravity, joint = (contrasts.loc[f"{m} - ours, {k}"] for k in ("gravity", "joint"))
        rows.append(
            {
                "Method": METHODS[m],
                "Gravity codes": interval(gravity["mean"], gravity.lo, gravity.hi, 3),
                "q": p_value(gravity.q),
                "Joint codes": interval(joint["mean"], joint.lo, joint.hi, 3),
                "q, joint": p_value(joint.q),
            }
        )
    return rows


def table_a4():
    """Error on gravity-dependent codes for tilted test recordings."""

    def tilt(x):
        return ">30" if x > 100 else f"{x:.1f}"

    rows = []
    for d, name in DATASETS.items():
        curves = read(f"accuracy/{d}_tilt.csv")
        curves = curves[curves.kind == "gravity"]
        curves = curves.pivot(index="method", columns="tilt", values="nMAE")
        path = RESULTS / "accuracy" / f"{d}_critical_tilt.json"
        critical = json.loads(path.read_text(encoding="utf-8"))
        for m in ("B5", "B0c", "B6", "B3", "ours", "ours_tiltaug"):
            if m not in curves.index:
                continue
            row = {"Dataset": name, "Method": METHODS[m]}
            for degrees in (0, 2, 5, 10, 15, 20, 30):
                row[f"{degrees}°"] = number(curves.loc[m, degrees], 2)
            x = critical.get(m)
            cell = MISSING
            if x:
                cell = f"{tilt(x['critical_tilt'])} [{tilt(x['lo'])}, {tilt(x['hi'])}]"
            row["Critical tilt (°) [95% CI]"] = cell
            rows.append(row)
    return rows


def table_a5():
    """Posture and leg elevation at the kick."""
    return [
        {
            "Kicks": r.kicks,
            "Clips": r.clips,
            "Athletes": r.participants,
            "Median trunk lean at kick (°)": number(r.trunk_lean_at_kick, 0),
            "SD (°)": number(r.sd, 1),
            "Trunk at kick as vertical": number(r.trunk_at_kick, 1),
            "Vertical from whole clip": number(r.upper_bound, 1),
            "B5": number(r.B5, 1),
            "Ours": number(r.ours, 1),
        }
        for r in read("posture/kicks.csv").itertuples()
    ]


def main():
    out = results_dir("tables")
    tables = {
        "Table4": table_4,
        "Table5": table_5,
        "Table6": table_6,
        "Table7": table_7,
        "Table8": table_8,
        "Table9": table_9,
        "TableA1": table_a1,
        "TableA2": table_a2,
        "TableA3": table_a3,
        "TableA4": table_a4,
        "TableA5": table_a5,
    }
    for name, build in tables.items():
        table = pd.DataFrame(build())
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(f"\n{name}. {build.__doc__}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
