"""Agreement between generated explanations and measurements (Table 9, Figure 9).

    python experiments/explanations.py evidence
    python experiments/explanations.py generate qwen-9b
    python experiments/explanations.py generate qwen-vl-2b
    python experiments/explanations.py score

evidence  Select 60 clips and store the detected deviations with intervals and probabilities.
generate  Explanations in English and Chinese from the technique name alone (name), with the
          evidence table (evidence), and with constrained decoding (constrained).
score     Automatic scoring of the generated lines. Results are also reported without the clips
          that were used to refine the prompts.
"""

import argparse
import json
import re

import numpy as np
import pandas as pd

from gravattn.paths import PROCESSED, RESULTS, results_dir
from gravattn.prompts import END_OF_LIST, NO_DEVIATION, SYSTEM, line_header, user_prompt
from gravattn.protocol import load_predictions
from gravattn.rules import CODES, is_deviation
from gravattn.text_scoring import (
    stated_numbers,
    supported_numbers,
    wrong_criterion,
    wrong_direction,
)

MODELS = {
    "qwen-9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    "qwen-vl-2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
}
CONDITIONS = ("name", "evidence", "constrained")
LANGUAGES = ("en", "zh")
CODES_WITH_LIMIT = [c for c in CODES if c != "59"]
CLIPS_PER_TECHNIQUE = 10
MAX_NEW_TOKENS = 320
TOLERANCE = 0.51  # allows for rounding to integers
N_RESAMPLES = 4000

# The first selected clips (technique G08) were used to refine the prompts and decoding rules
N_TUNING_CLIPS = 6

# Proportion: (numerator, denominator)
MEASURES = {
    "numbers_supported": ("numbers_supported", "numbers"),
    "wrong_direction": ("wrong_direction", "lines_supported"),
    "wrong_criterion": ("wrong_criterion", "lines_supported"),
    "omitted": ("omitted", "detected"),
    "unsupported_code": ("unsupported", "lines"),
}


def deviation_probability(pred, value, participant):
    """Probability of a deviation given the residuals of the other participants.

    Every other participant has the same weight.
    """
    out = np.full(pred.shape, np.nan)
    for c in CODES_WITH_LIMIT:
        k = CODES.index(c)
        known = np.isfinite(value[:, k])
        residual = value[:, k] - pred[:, k]
        names = np.unique(participant[known])
        for p in names:
            i = np.flatnonzero(known & (participant == p))
            share = []
            for other in names[names != p]:
                r = residual[known & (participant == other)]
                share.append(is_deviation(c, pred[i, k][:, None] + r[None]).mean(1))
            out[i, k] = np.mean(share, 0)
    return out


def interval_half_widths(value):
    """Median half-width of the hierarchical 80% interval of the network for each code."""
    paths = sorted((RESULTS / "coverage").glob("taijiquan_network_*.csv"))
    table = pd.concat([pd.read_csv(p, dtype={"code": str}) for p in paths])
    table = table[table.scheme == "C"].replace(np.inf, np.nan)
    sd = np.nanstd(value, 0)
    return {c: table[table.code == c].half_width.median() * sd[i] for i, c in enumerate(CODES)}


def select_clips(items, rng):
    """Ten clips per technique, spread over the number of detected deviations."""
    selected = []
    for technique in sorted({x["technique"] for x in items}):
        group = [x for x in items if x["technique"] == technique]
        group = [group[i] for i in rng.permutation(len(group))]
        rank, seen = [], {}
        for x in group:
            n = len(x["detected"])
            rank.append(seen.get(n, 0))
            seen[n] = rank[-1] + 1
        order = sorted(range(len(group)), key=rank.__getitem__)
        selected += [group[i] for i in order[:CLIPS_PER_TECHNIQUE]]
    return selected


def run_evidence():
    with np.load(PROCESSED / "taijiquan.npz") as z:
        clips, participant = z["clip"].astype(str), z["participant"]
        value, deviation = z["value"], z["deviation"]
    labels = pd.read_csv(RESULTS / "quality_control" / "labels.csv", dtype={"code": str})
    time = labels.set_index(["clip", "code"]).kinect_time
    pred = load_predictions("taijiquan", "ours")["value"].mean(0)
    probability = deviation_probability(pred, value, participant)
    half_width = interval_half_widths(value)
    items = []
    for i, clip in enumerate(clips):
        applicable = [c for c in CODES_WITH_LIMIT if np.isfinite(value[i, CODES.index(c)])]
        detected = []
        for c in applicable:
            k = CODES.index(c)
            if is_deviation(c, pred[i, k]) == 1:
                detected.append(
                    {
                        "code": c,
                        "value": float(pred[i, k]),
                        "prob": float(probability[i, k]),
                        "half_width": float(half_width[c]),
                        "time": float(time[clip, c]),
                        "reference_value": float(value[i, k]),
                        "reference_deviation": int(deviation[i, k]),
                    }
                )
        if applicable:
            items.append({"clip": clip, "technique": clip[9:12], "detected": detected})
    selected = select_clips(items, np.random.default_rng(5))
    path = results_dir("explanations") / "evidence.json"
    path.write_text(json.dumps(selected, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(selected)} of {len(items)} clips selected")


def run_generation(name, n_clips=None, batch_size=12):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
    )

    from gravattn.decoding import ConstrainedDecoding, LineMachine, Vocabulary

    repository, revision = MODELS[name]
    vision = "VL" in repository  # used with text input only
    model_class = AutoModelForImageTextToText if vision else AutoModelForCausalLM
    template_options = {} if vision else {"enable_thinking": False}
    tokenizer = AutoTokenizer.from_pretrained(repository, revision=revision, padding_side="left")
    model = model_class.from_pretrained(
        repository, revision=revision, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    if tokenizer.chat_template is None:
        processor = AutoProcessor.from_pretrained(repository, revision=revision)
        tokenizer.chat_template = processor.chat_template
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    end_of_turn = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos = model.generation_config.eos_token_id
    eos = {*(eos if isinstance(eos, list) else [eos]), end_of_turn}
    vocabulary = Vocabulary(tokenizer, model.get_output_embeddings().weight.shape[0], "cuda")
    vocabularies = {"en": vocabulary.without_chinese(), "zh": vocabulary}

    def machine(clip, lang):
        headers = {d["code"]: line_header(d, lang) for d in clip["detected"]}
        closing = END_OF_LIST if headers else NO_DEVIATION
        return LineMachine(tokenizer, headers, closing[lang])

    def generate(batch, lang, condition):
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM[lang]},
                    {"role": "user", "content": user_prompt(clip, lang, condition)},
                ],
                tokenize=False,
                add_generation_prompt=True,
                **template_options,
            )
            for clip in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to("cuda")
        length = inputs.input_ids.shape[1]
        processors = []
        if condition == "constrained":
            machines = [machine(clip, lang) for clip in batch]
            processors = [ConstrainedDecoding(machines, vocabularies[lang], end_of_turn, length)]
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                logits_processor=processors,
                eos_token_id=list(eos),
                pad_token_id=tokenizer.pad_token_id,
            )
        texts = tokenizer.batch_decode(output[:, length:], skip_special_tokens=True)
        return [t.strip() for t in texts]

    out = results_dir("explanations")
    clips = json.loads((out / "evidence.json").read_text(encoding="utf-8"))[:n_clips]
    rows = []
    for condition in CONDITIONS:
        for lang in LANGUAGES:
            for i in range(0, len(clips), batch_size):
                batch = clips[i : i + batch_size]
                for clip, text in zip(batch, generate(batch, lang, condition)):
                    rows.append((name, condition, lang, clip["clip"], text))
            print(f"{name}, {condition}, {lang}", flush=True)
    table = pd.DataFrame(rows, columns=["model", "condition", "lang", "clip", "text"])
    suffix = f"_first{n_clips}" if n_clips else ""
    path = out / f"texts_{name}{suffix}.json"
    table.to_json(path, orient="records", force_ascii=False, indent=1)


def score_text(text, detected, lang):
    """Counts for one text and a record for every line that explains a detected deviation."""
    detected = {d["code"]: d for d in detected}
    counts = dict.fromkeys(
        "numbers numbers_supported lines lines_supported wrong_direction wrong_criterion".split(), 0
    )
    cited, lines = [], []
    for line in text.splitlines():
        m = re.match(r"\W*(?:code|编码)?\s*(\d\d[a-c]?)\b", line, re.IGNORECASE)
        if not m:
            continue
        code = m[1]
        cited.append(code)
        numbers = stated_numbers(line, code)
        counts["numbers"] += len(numbers)
        if code not in detected:
            continue
        d = detected[code]
        supported = np.array(supported_numbers(d))
        counts["numbers_supported"] += sum(
            bool((np.abs(supported - v) <= TOLERANCE).any()) for v in numbers
        )
        direction, criterion = wrong_direction(line, d, lang), wrong_criterion(line, d, lang)
        counts["lines_supported"] += 1
        counts["wrong_direction"] += direction
        counts["wrong_criterion"] += criterion
        lines.append((code, int(direction), int(criterion), line.strip()))
    counts["lines"] = len(cited)
    counts["detected"] = len(detected)
    counts["omitted"] = len(set(detected) - set(cited))
    counts["unsupported"] = sum(c not in detected for c in cited)
    return counts, lines


def summarize(scores):
    """Proportions with percentile intervals over clips, by language and for both languages."""
    rng = np.random.default_rng(0)
    groups = [(key, g) for key, g in scores.groupby(["model", "condition", "lang"])]
    groups += [((*key, "both"), g) for key, g in scores.groupby(["model", "condition"])]
    rows = []
    for (model, condition, lang), g in groups:
        columns = sorted({c for pair in MEASURES.values() for c in pair})
        by_clip = g.groupby("clip")[columns].sum()
        index = rng.integers(0, len(by_clip), (N_RESAMPLES, len(by_clip)))
        row = {"model": model, "condition": condition, "lang": lang, "texts": len(g)}
        for name, (numerator, denominator) in MEASURES.items():
            a, b = by_clip[numerator].values, by_clip[denominator].values
            row[name] = row[f"{name}_lo"] = row[f"{name}_hi"] = np.nan
            if b.sum():
                with np.errstate(invalid="ignore"):
                    resampled = a[index].sum(1) / b[index].sum(1)
                row[name] = a.sum() / b.sum()
                row[f"{name}_lo"], row[f"{name}_hi"] = np.nanquantile(resampled, [0.025, 0.975])
        rows.append(row)
    return pd.DataFrame(rows)


def run_scoring():
    out = results_dir("explanations")
    evidence = json.loads((out / "evidence.json").read_text(encoding="utf-8"))
    evidence = {x["clip"]: x["detected"] for x in evidence}
    texts = pd.concat([pd.read_json(out / f"texts_{m}.json") for m in MODELS])
    scores, lines = [], []
    for r in texts.itertuples():
        counts, scored = score_text(r.text, evidence[r.clip], r.lang)
        key = {"model": r.model, "condition": r.condition, "lang": r.lang, "clip": r.clip}
        scores.append({**key, **counts})
        names = ("code", "wrong_direction", "wrong_criterion", "line")
        lines += [{**key, **dict(zip(names, x))} for x in scored]
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(lines).to_csv(out / "lines.csv", index=False, encoding="utf-8")
    summary = summarize(scores)
    summary.to_csv(out / "summary.csv", index=False)
    tuning_clips = list(evidence)[:N_TUNING_CLIPS]
    without_tuning = summarize(scores[~scores["clip"].isin(tuning_clips)])
    without_tuning.to_csv(out / "summary_without_tuning_clips.csv", index=False)
    for table in (summary, without_tuning):
        shown = table[table.lang == "both"]
        print(shown[["model", "condition", "texts", *MEASURES]].round(3).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["evidence", "generate", "score"])
    parser.add_argument("model", nargs="?", choices=list(MODELS))
    parser.add_argument("--clips", type=int, help="generate texts for the first clips only")
    args = parser.parse_args()
    if args.step == "generate":
        if args.model is None:
            parser.error("generate requires a model")
        run_generation(args.model, args.clips)
    else:
        {"evidence": run_evidence, "score": run_scoring}[args.step]()


if __name__ == "__main__":
    main()
