"""Evaluate Qwen JSON generation on the diffusion cross-task splits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze_structure_adherence import response_json, score_response
from eval_null_transfer import describe, load_examples, normalize_squad, squad_f1
from eval_s3_transfer import stratified_squad_sample
from span_diffusion.templates import parse_filled


def format_prompt(row):
    schema = json.dumps({key: "" for key in sorted(row.gold)}, ensure_ascii=False)
    return (row.prompt + '\n\nInclude every schema key exactly once with a string value. '
            'Use "" for empty values.\nOutput schema:\n```json\n' + schema + '\n```')


def score_records(records, task):
    valid = complete = compliant = fields = 0
    empty = false_fill = present = false_abstain = 0
    positive_count = positive_exact = positive_f1 = all_exact = all_f1 = 0
    micro_num = micro_den = 0
    for record in records:
        gold, pred = record["gold"], record["pred"]
        sv, fc, sc = score_response(response_json(record["raw"]), set(gold))
        valid += sv
        complete += fc
        compliant += sc
        fields += len(gold)
        for key, values in gold.items():
            text = pred.get(key, "")
            positive = bool(values)
            empty += not positive
            false_fill += not positive and bool(text)
            present += positive
            false_abstain += positive and not text
            if task == "squad":
                normalized = normalize_squad(text)
                refs = list(filter(None, map(normalize_squad, values))) or [""]
                exact = normalized in refs
                f1 = max(squad_f1(normalized, ref) for ref in refs)
                all_exact += exact
                all_f1 += f1
                if positive:
                    positive_count += 1
                    positive_exact += exact
                    positive_f1 += f1
            else:
                is_match = bool(text) and (text in values)
                single_span = (len(values) == 1) if task == "wikievents" else positive
                if single_span:
                    positive_count += 1
                    positive_exact += is_match
                tp = int(is_match)
                fp = int(bool(text) and not is_match)
                fn = int(positive and not is_match)
                micro_num += 2 * tp
                micro_den += 2 * tp + fp + fn
    ratios = {
        "structure_validity": (valid, len(records)),
        "field_completeness": (complete, fields),
        "schema_compliance": (compliant, len(records)),
        "false_fill": (false_fill, empty),
        "false_abstain": (false_abstain, present),
        "positive_exact": (positive_exact, positive_count),
    }
    if task == "squad":
        ratios.update(positive_f1=(positive_f1, positive_count),
                      exact=(all_exact, len(records)), f1=(all_f1, len(records)))
    else:
        ratios["micro_exact_f1"] = (micro_num, micro_den)
    return {
        "examples": len(records), "required_fields": fields,
        "empty_slots": empty, "present_slots": present,
        **{key: 100 * numerator / denominator for key, (numerator, denominator) in ratios.items()
           if denominator},
    }


def batches(inputs, size, token_budget):
    batch = []
    for row, ids in sorted(inputs, key=lambda item: len(item[1])):
        if batch and (len(batch) >= size or (len(batch) + 1) * len(ids) > token_budget):
            yield batch
            batch = []
        batch.append((row, ids))
    if batch:
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/null_transfer")
    parser.add_argument("--task", choices=("squad", "wikievents", "wdc_pave"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-kind", choices=("base", "sft"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--constrain-schema", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch_size, args.max_batch_tokens, args.max_new_tokens, args.limit or 1) < 1:
        parser.error("Batch sizes, token budgets and limits must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    rows = load_examples(args.data, args.task)
    matched_ids = ({row.id for row in stratified_squad_sample(rows)}
                   if args.task == "squad" else set())
    if args.limit:
        rows = (stratified_squad_sample(rows, args.limit) if args.task == "squad"
                else rows[:args.limit])
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = [
        (row, tokenizer.apply_chat_template(
            [{"role": "user", "content": format_prompt(row)}],
            add_generation_prompt=True, tokenize=True,
        ))
        for row in rows
    ]
    print(json.dumps({"task": args.task, **describe(rows, args.task),
                      "max_prompt_tokens": max(len(ids) for _, ids in inputs)}), flush=True)
    if args.dry_run:
        return

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", local_files_only=True,
    )
    model.eval()
    model.config.use_cache = True
    if any(len(ids) + args.max_new_tokens > model.config.max_position_embeddings
           for _, ids in inputs):
        raise ValueError("An input plus the generation budget exceeds the model context window")
    schema_compiler = None
    constraint_backend = None
    if args.constrain_schema:
        from span_diffusion.ar_constraints import (
            build_schema_compiler,
            constraint_backend_label,
        )
        schema_compiler = build_schema_compiler(tokenizer, vocab_size=model.config.vocab_size)
        constraint_backend = constraint_backend_label()

    records = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with partial.open("w") as stream, torch.inference_mode():
        for batch in batches(inputs, args.batch_size, args.max_batch_tokens):
            enc = tokenizer.pad({"input_ids": [ids for _, ids in batch]},
                                padding=True, return_tensors="pt").to(model.device)
            prefix_length = enc["input_ids"].shape[1]
            kwargs = {}
            if args.constrain_schema:
                kwargs["logits_processor"] = [
                    schema_compiler.build_logits_processor([set(row.gold) for row, _ in batch])
                ]
            generated = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                **kwargs,
            )
            for (row, ids), sequence in zip(batch, generated):
                tokens = sequence[prefix_length:].tolist()
                terminated = tokenizer.eos_token_id in tokens
                if terminated:
                    tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
                raw = tokenizer.decode(tokens, skip_special_tokens=True)
                record = {
                    "id": row.id, "group": row.group, "gold": row.gold,
                    "raw": raw, "pred": parse_filled(raw, tokenizer),
                    "prompt_tokens": len(ids), "generated_tokens": len(tokens),
                    "hit_token_limit": not terminated and len(tokens) == args.max_new_tokens,
                }
                records.append(record)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{args.task}: {len(records)}/{len(rows)}", flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if {record["id"] for record in records} != {row.id for row in rows}:
        raise ValueError("Predictions do not cover the requested split")
    metrics = score_records(records, args.task)
    if args.limit == 4 and args.constrain_schema and metrics["schema_compliance"] != 100:
        raise ValueError("The constrained GPU smoke check produced a noncompliant response")
    summary = {
        "task": args.task, "model": args.model, "model_kind": args.model_kind,
        "seed": args.seed, "constrain_schema": args.constrain_schema,
        "constraint_backend": constraint_backend,
        "batch_size": args.batch_size, "max_batch_tokens": args.max_batch_tokens,
        "max_new_tokens": args.max_new_tokens, "seconds": elapsed,
        "ms_per_example": 1000 * elapsed / len(records),
        "hit_token_limit": sum(record["hit_token_limit"] for record in records),
        "metrics": metrics,
    }
    matched = [record for record in records if record["id"] in matched_ids]
    if len(matched) == 500:
        summary["matched_500"] = score_records(matched, args.task)
    complete = args.output.with_suffix(".complete")
    with complete.open("w") as output, partial.open() as predictions:
        output.write(json.dumps({"__summary__": summary}, allow_nan=False) + "\n")
        for line in predictions:
            output.write(line)
    complete.replace(args.output)
    partial.unlink()
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
