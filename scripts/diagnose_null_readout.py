"""Cross iLLaDA's learned hidden states with EOS and dedicated-null scoring rows."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

from eval_null_transfer import (
    ROOT,
    build_candidate_spans,
    build_span_candidate_matrix,
    load_examples,
    normalize_squad,
    prepare_inputs,
    squad_f1,
)


TASKS = ("squad", "wikievents")
ARMS = tuple((state, seed) for state in ("tat", "eos") for seed in (42, 43, 44))
READOUTS = ("null", "eos", "pretrained_eos", "pad")
WIDTH = 20


def checkpoint(state, seed):
    prefix = {"tat": "illada_null_trail", "eos": "illada_eos"}[state]
    return ROOT / f"experiments/phase4_dynamic_length/output/{prefix}_s{seed}/checkpoint-final"


def load_token_rows(seed, eos_id, pad_id, null_id):
    from safetensors import safe_open

    key = "model.embed_tokens.weight"
    rows = {}
    for state in ("tat", "eos"):
        path = checkpoint(state, seed)
        shard = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"][key]
        with safe_open(path / shard, framework="pt", device="cpu") as weights:
            table = weights.get_slice(key)
            rows[state] = {idx: table[idx:idx + 1].clone() for idx in (eos_id, pad_id, null_id)}
    if not rows["tat"][pad_id].equal(rows["eos"][pad_id]):
        raise ValueError("The pretrained PAD row differs between checkpoints")
    return (rows["tat"][null_id], rows["eos"][eos_id],
            rows["tat"][eos_id], rows["tat"][pad_id])


def predict(model, tokenizer, inputs, blank_rows, null_id, state, batch_size):
    import torch
    from torch.nn.functional import linear

    head = model.get_output_embeddings()
    device = model.device
    positions = torch.arange(WIDTH, device=device)
    eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
    forbidden = {eos_id, pad_id, tokenizer.mask_token_id, null_id}
    blank_rows = torch.cat(blank_rows).to(device=device, dtype=head.weight.dtype)

    @lru_cache(maxsize=1600)
    def candidates(source):
        spans = build_candidate_spans(tokenizer, source, WIDTH)
        spans = [span for span in spans if forbidden.isdisjoint(span)]
        if not spans:
            raise ValueError("The source does not provide any eligible nonempty span")
        return build_span_candidate_matrix(spans, WIDTH, pad_id, allow_empty=False)

    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start:start + batch_size]
            length = max(len(ids) for _, _, ids, _ in batch)
            ids = torch.tensor([ids + [eos_id] * (length - len(ids))
                                for _, _, ids, _ in batch], device=device)
            attention = torch.tensor([[1] * len(ids) + [0] * (length - len(ids))
                                      for _, _, ids, _ in batch], device=device)
            keep = sorted({p for _, _, _, mask in batch for p in mask})
            by_pos = {p: i for i, p in enumerate(keep)}
            hidden = model.get_decoder()(input_ids=ids, attention_mask=attention).last_hidden_state
            hidden = hidden[:, keep, :]
            logits = head(hidden)
            readouts = dict(zip(READOUTS, linear(hidden, blank_rows).unbind(dim=-1)))
            readouts["pad"] = logits[..., pad_id]
            native = "eos" if state == "eos" else "pretrained_eos"
            readouts[native] = logits[..., eos_id]
            if state == "tat":
                readouts["null"] = logits[..., null_id]
            for i, (example, plan, _, mask) in enumerate(batch):
                idx = [by_pos[p] for p in mask]
                slot_logits = logits[i, idx].reshape(-1, WIDTH, logits.shape[-1])
                mat, lens = (tensor.to(device) for tensor in candidates(example.source))
                content = slot_logits[:, positions, mat]
                content_mask = positions < lens[:, None]
                alternatives = {}
                # Each alternative replaces only the row used to score the blank.
                # Trailing blank scores cancel when comparing a span with the empty value.
                for name, values in readouts.items():
                    blanks = values[i, idx].reshape(-1, WIDTH)
                    diff = (content.float() - blanks[:, None, :].float()).masked_fill(~content_mask, 0)
                    best, chosen = diff.sum(dim=-1).max(dim=-1)
                    best_spans = mat[chosen].tolist()
                    lengths = lens[chosen].tolist()
                    alternatives[name] = {
                        key: {"margin": -margin, "best_span": tokenizer.decode(tokens[:length],
                               skip_special_tokens=True).strip()}
                        for key, margin, tokens, length in zip(plan.keys, best.tolist(), best_spans,
                                                               lengths)
                    }
                yield {"id": example.id, "predictions": alternatives}


def run(state, seed, data, output, batch_size, limit):
    from transformers import AutoTokenizer

    from span_diffusion.models import load_model_and_tokenizer

    path = checkpoint(state, seed)
    model, tokenizer = load_model_and_tokenizer(str(path))
    model.eval()
    other_tokenizer = AutoTokenizer.from_pretrained(str(checkpoint(
        "eos" if state == "tat" else "tat", seed)), trust_remote_code=True)
    tat_tokenizer = tokenizer if state == "tat" else other_tokenizer
    null_id = tat_tokenizer.convert_tokens_to_ids("<|null|>")
    if not model.config.tie_word_embeddings or null_id in (None, tokenizer.unk_token_id):
        raise ValueError("Expected tied iLLaDA embeddings and a registered dedicated token")
    rows = load_token_rows(seed, tokenizer.eos_token_id, tokenizer.pad_token_id, null_id)
    for task in reversed(TASKS):
        examples = load_examples(data, task)[:limit]
        settings = (examples, WIDTH, model.config.max_position_embeddings)
        inputs = prepare_inputs(tokenizer, *settings)
        other_inputs = prepare_inputs(other_tokenizer, *settings)
        if any(a[2] != b[2] or null_id in a[2] for a, b in zip(inputs, other_inputs)):
            raise ValueError("Matched prompts must have identical tokens and no dedicated null")
        path = output / task / f"{state}_s{seed}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        print(f"{task}: {len(inputs)} examples", flush=True)
        with partial.open("w") as stream:
            for i, result in enumerate(predict(model, tokenizer, inputs, rows, null_id, state,
                                                batch_size), 1):
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                if i % 500 == 0:
                    stream.flush()
                    print(f"{task}: {i}/{len(inputs)}", flush=True)
        partial.replace(path)


def summarize(data, output):
    import numpy as np
    from scipy.stats import rankdata

    report = {}
    for task in TASKS:
        examples = {r.id: r for r in load_examples(data, task)}
        report[task] = {}
        for state, seed in ARMS:
            with (output / task / f"{state}_s{seed}.jsonl").open() as stream:
                results = [json.loads(line) for line in stream]
            if len(results) != len(examples) or {r["id"] for r in results} != examples.keys():
                raise ValueError(f"Incomplete prediction file for {task} {state} {seed}")
            for token in READOUTS:
                scores, negatives, exact, f1 = [], [], [], []
                for result in results:
                    for role, gold in examples[result["id"]].gold.items():
                        pred = result["predictions"][token][role]
                        margin = pred["margin"]
                        text = "" if margin >= 0 else pred["best_span"]
                        scores.append(margin)
                        negatives.append(not gold)
                        if task == "squad":
                            refs = list(filter(None, map(normalize_squad, gold))) or [""]
                            f1.append(max(squad_f1(normalize_squad(text), ref) for ref in refs))
                        elif len(gold) == 1:
                            exact.append(text in gold)
                scores, negatives = np.asarray(scores), np.asarray(negatives)
                n, p = negatives.sum(), (~negatives).sum()
                auc = (rankdata(scores)[negatives].sum() - n * (n + 1) / 2) / (n * p)
                results_by_seed = report[task].setdefault(f"{state}_state_{token}_row", {})
                results_by_seed[seed] = {
                    "false_fill": (scores[negatives] < 0).mean(),
                    "false_abstention": (scores[~negatives] >= 0).mean(),
                    "auc": auc, "f1" if task == "squad" else "exact": np.mean(f1 or exact),
                }
    path = output / "summary.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-index", type=int, choices=range(len(ARMS)))
    parser.add_argument("--data", type=Path, default=ROOT / "data/null_transfer")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/null_transfer/readout")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.arm_index is None:
        summarize(args.data, args.output)
    else:
        run(*ARMS[args.arm_index], args.data, args.output, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
