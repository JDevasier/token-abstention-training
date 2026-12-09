"""Score completed SQuAD 2.0 and WikiEvents transfer runs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from eval_null_transfer import ROOT, describe, load_examples, normalize_squad, squad_f1


SEEDS = (42, 43, 44)
SYSTEMS = {
    "base": ["base"],
    **{name: [f"{name}_s{seed}" for seed in SEEDS] for name in ("tat", "eos", "int25", "fullseq")},
}
MODES = ("greedy", "span")
METRICS = (
    "raw_false_fill", "raw_false_abstain", "false_fill", "false_abstain",
    "positive_exact", "positive_f1", "exact", "f1", "micro_exact_f1",
    "exact_candidate_coverage",
)


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator != 0)


def concordance(observations):
    """Count empty/present pairs ranked correctly by the empty margin, with half credit for ties."""
    labels, margins = map(np.asarray, zip(*observations))
    positives, negatives = labels.sum(), (~labels).sum()
    return (rankdata(margins)[labels].sum() - positives * (positives + 1) / 2,
            positives * negatives)


def score_file(path, task, gold, groups, width):
    accumulators = {mode: np.zeros((len(groups), len(METRICS), 2)) for mode in MODES}
    observed = set()
    margins = []
    matched = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            result = json.loads(line)
            row = gold.get(result["id"])
            if row is None or row.id in observed or result["gold"] != row.gold:
                raise ValueError(f"Unexpected or changed example {result['id']} in {path}")
            if result["group"] != row.group:
                raise ValueError(f"Mismatched group for {row.id} in {path}")
            if any(result["predictions"][mode].keys() != row.gold.keys() for mode in MODES):
                raise ValueError(f"Mismatched role inventory for {row.id} in {path}")
            observed.add(row.id)
            match_group = (row.group, row.source) if task == "squad" else row.id
            for key, values in row.gold.items():
                positive = bool(values)
                observation = (not positive, result["empty_margin"][key])
                margins.append(observation)
                matched[match_group].append(observation)
                for mode in MODES:
                    pred = result["predictions"][mode][key]
                    if len(pred["token_ids"]) != width or pred["all_null"] != all(
                        token == result["null_id"] for token in pred["token_ids"]
                    ):
                        raise ValueError(f"Invalid raw token record for {row.id}/{key} in {path}")
                    if task == "squad":
                        text = normalize_squad(pred["text"])
                        refs = list(filter(None, map(normalize_squad, values))) or [""]
                        exact = float(text in refs)
                        f1 = max(squad_f1(text, ref) for ref in refs)
                        single_span = positive
                        micro_num = micro_den = 0
                    else:
                        is_match = bool(pred["text"]) and (pred["text"] in values)
                        exact = f1 = float(is_match)
                        single_span = (len(values) == 1) if task == "wikievents" else positive
                        tp = int(is_match)
                        fp = int(bool(pred["text"]) and not is_match)
                        fn = int(positive and not is_match)
                        micro_num = 2 * tp
                        micro_den = 2 * tp + fp + fn
                    empty = not pred["text"]
                    raw_empty = pred["all_null"]
                    # WikiEvents exact extraction is measured on single-filler roles.
                    # Its binary role-presence metrics also include multi-filler roles.
                    accumulators[mode][groups[row.group]] += (
                        (not positive and not raw_empty, not positive),
                        (positive and raw_empty, positive),
                        (not positive and not empty, not positive),
                        (positive and empty, positive),
                        (single_span * exact, single_span),
                        (single_span * f1 if task == "squad" else 0,
                         single_span and task == "squad"),
                        (exact, task == "squad"),
                        (f1, task == "squad"),
                        (micro_num, micro_den),
                        (single_span and result["exact_candidate"][key], single_span),
                    )
    if observed != gold.keys():
        raise ValueError(f"{path} contains {len(observed)} of {len(gold)} expected examples")
    correct, pairs = concordance(margins)
    matched_correct, matched_pairs = np.sum([concordance(group) for group in matched.values()], axis=0)
    return accumulators, float(correct / pairs), float(matched_correct / matched_pairs)


def as_percent(values):
    return {key: round(float(value) * 100, 4)
            for key, value in zip(METRICS, values) if np.isfinite(value)}


def point_estimate(totals):
    return divide(totals[..., 0], totals[..., 1])


def analyze(task, rows, output, width, bootstrap):
    groups = {name: idx for idx, name in enumerate(sorted({row.group for row in rows}))}
    gold = {row.id: row for row in rows}
    files = {arm: score_file(output / task / f"{arm}.jsonl", task, gold, groups, width)
             for arms in SYSTEMS.values() for arm in arms}
    weights = np.random.default_rng(42).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=bootstrap
    )
    results = {"counts": describe(rows, task), "decoding": {}}
    for mode in MODES:
        pooled = {system: np.mean([files[arm][0][mode] for arm in arms], axis=0)
                  for system, arms in SYSTEMS.items()}
        points = {system: point_estimate(stats.sum(axis=0)) for system, stats in pooled.items()}
        resampled = {system: point_estimate(np.einsum("bg,gms->bms", weights, stats))
                     for system, stats in pooled.items()}
        tables = {}
        for system, arms in SYSTEMS.items():
            tables[system] = as_percent(points[system])
            tables[system]["span_margin_auc"] = round(100 * np.mean([files[a][1] for a in arms]), 4)
            tables[system]["matched_margin_auc"] = round(100 * np.mean([files[a][2] for a in arms]), 4)
            tables[system]["per_checkpoint"] = {
                arm: as_percent(point_estimate(files[arm][0][mode].sum(axis=0)))
                for arm in arms
            }
        comparisons = {}
        for control in ("base", "eos", "int25", "fullseq"):
            deltas = points["tat"] - points[control]
            samples = resampled["tat"] - resampled[control]
            comparisons[control] = {
                name: {"delta": round(float(delta) * 100, 4), "ci95": [
                    round(float(bound) * 100, 4)
                    for bound in np.nanquantile(samples[:, idx], [0.025, 0.975])
                ]}
                for idx, (name, delta) in enumerate(zip(METRICS, deltas)) if np.isfinite(delta)
            }
        results["decoding"][mode] = {"systems": tables, "tat_minus_control_pp": comparisons}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/null_transfer")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/null_transfer")
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--tasks", nargs="+", choices=("squad", "wikievents", "wdc_pave"),
                        default=None)
    args = parser.parse_args()
    if min(args.width, args.bootstrap) < 1:
        parser.error("Slot width and bootstrap replicates must be positive")
    tasks = args.tasks or [
        t for t in ("squad", "wikievents", "wdc_pave")
        if (args.output / t / "base.jsonl").exists()
    ]
    summary = {task: analyze(task, load_examples(args.data, task), args.output, args.width,
                             args.bootstrap)
               for task in tasks}
    destination = args.output / "metrics.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination)
    print(destination)


if __name__ == "__main__":
    main()
