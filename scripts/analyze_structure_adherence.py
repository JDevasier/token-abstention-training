"""Score JSON structural adherence before escaping or repairing FrameNet slot fills."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion.framenet import FrameInfoProvider


SEEDS = (42, 43, 44)
METRICS = ("structure_validity", "field_completeness", "schema_compliance")


def reject_constant(value):
    raise ValueError(f"Non-JSON constant {value}")


def score_response(text, required):
    # Preserve duplicate keys. JSON permits repeated member names, but the frame
    # schema requires each role exactly once.
    try:
        value = json.loads(text, object_pairs_hook=tuple, parse_constant=reject_constant)
    except ValueError:
        return False, 0, False
    if not isinstance(value, tuple):
        return True, 0, False

    counts = Counter(key for key, _ in value)
    complete = sum(key in required and counts[key] == 1 and isinstance(fill, str)
                   for key, fill in value)
    return True, complete, complete == len(required) == len(value)


def response_json(text):
    blocks = re.findall(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    return blocks[-1] if blocks else text.strip()


def score_run(path, provider, slot_field):
    examples = {}
    valid = complete = compliant = required_fields = 0
    with path.open() as stream:
        summary = json.loads(next(stream))["__summary__"]
        key_set = summary.get("key_set")
        # The official S3 export omits key_set. Its raw slot map is checked
        # against the full inventory for every example below.
        if slot_field == "raw":
            if summary.get("format") != "json_complete":
                raise ValueError(f"Expected JSON-Complete AR output in {path}")
        elif key_set != "all" and (key_set is not None or slot_field != "raw_slots"):
            raise ValueError(f"Expected the full role inventory in {path}")
        for line in stream:
            row = json.loads(line)
            idx = row["idx"]
            if idx in examples:
                raise ValueError(f"Duplicate example {idx} in {path}")
            examples[idx] = (row["frame"], row["gold"])
            keys = frozenset(provider.fe_names(row["frame"]))
            slots = row[slot_field]
            if not keys:
                raise ValueError(f"Empty frame inventory for example {idx} in {path}")
            if slot_field != "raw" and (
                slots.keys() - keys or (slot_field == "raw_slots" and slots.keys() != keys)
            ):
                raise ValueError(f"Mismatched template keys for example {idx} in {path}")
            if "total_masks" in row and row["total_masks"] != int(summary["budget"]) * len(keys):
                raise ValueError(f"Unexpected mask count for example {idx} in {path}")

            if slot_field == "raw":
                text = response_json(slots)
            else:
                # Infilling supplies the keys; unescaped fills remain visible to the parser.
                body = ", ".join(f'{json.dumps(key)}: "{slots.get(key, "").strip()}"'
                                 for key in sorted(keys))
                text = "{" + body + "}"
            is_valid, num_complete, is_compliant = score_response(text, keys)
            valid += is_valid
            complete += num_complete
            compliant += is_compliant
            required_fields += len(keys)
    if len(examples) != summary["n"]:
        raise ValueError(f"Incomplete run {path}")
    return examples, {
        "examples": len(examples), "required_fields": required_fields,
        "valid_objects_or_values": valid, "complete_fields": complete, "compliant_objects": compliant,
        "structure_validity": 100 * valid / len(examples),
        "field_completeness": 100 * complete / required_fields,
        "schema_compliance": 100 * compliant / len(examples),
    }


def aggregate(runs):
    return {
        "mean": {key: mean(r[key] for r in runs.values()) for key in METRICS},
        "stdev": {key: stdev(r[key] for r in runs.values()) for key in METRICS}
        if len(runs) > 1 else {},
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--include-constrained-ar", action="store_true",
                        help="Also require and score the four schema-constrained AR runs")
    args = parser.parse_args()
    root = args.outputs
    structure = root / "structure_adherence"
    sources = {
        "ar_zero_shot": ("raw", {"42": root / "ar_qwen25_7b/zs_jc.jsonl"}),
        "ar_sft": ("raw", {str(seed): root / f"ar_qwen25_7b/jc_s{seed}.jsonl"
                           for seed in SEEDS}),
        "zero_shot": ("pred", {"42": structure / "zero_shot.jsonl"}),
        "sft": ("pred", {str(seed): root / f"ft_illada_fullseq_s{seed}/all_b20_1step.jsonl"
                         for seed in SEEDS}),
        "tat": ("pred", {str(seed): root / f"ft_illada_null_trail_s{seed}/all_b20_1step_span.jsonl"
                         for seed in SEEDS}),
        "dreamon": ("raw_slots", {str(seed): structure / f"dreamon_s{seed}.jsonl" for seed in SEEDS}),
    }
    if args.include_constrained_ar:
        sources["ar_zero_shot_schema"] = ("raw", {
            "42": structure / "ar/zero_shot_schema.jsonl",
        })
        sources["ar_sft_schema"] = ("raw", {
            str(seed): structure / f"ar/sft_s{seed}_schema.jsonl" for seed in SEEDS
        })
    for budget, steps in ((10, 1), (10, 8), (16, 16)):
        setting = f"b{budget}_s{steps}"
        sources[f"s3_illada_{setting}"] = (
            "raw_slots", {"saved": root / f"s3_ctrlgen_illada/s3_all_{setting}.jsonl"},
        )
    sources["s3_llada15_b16_s16"] = ("raw_slots", {
        "saved": root / "s3_ctrlgen_llada15/s3_llada15_framenet_b16_s16.jsonl",
    })
    provider = FrameInfoProvider()
    expected, _ = score_run(root / "zs_illada/all_b10_pad.jsonl", provider, "pred")
    if len(expected) != 500:
        raise ValueError("Expected the 500-example FrameNet comparison sample")
    models = {}
    for name, (slot_field, paths) in sources.items():
        runs = {}
        for seed, path in paths.items():
            examples, metrics = score_run(path, provider, slot_field)
            if examples != expected:
                raise ValueError(f"Sample does not match the FrameNet comparison sample in {path}")
            runs[seed] = metrics | {"source": str(path.relative_to(root))}
        models[name] = aggregate(runs)
    path = structure / "metrics.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(models, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    print(path)
    for name, result in models.items():
        print(name, " ".join(f"{result['mean'][key]:.1f}" for key in METRICS))


if __name__ == "__main__":
    main()
