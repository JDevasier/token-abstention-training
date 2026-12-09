"""Evaluate frozen iLLaDA checkpoints on extractive QA and event argument filling."""

from __future__ import annotations

import argparse
import json
import re
import string
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion.infill import build_candidate_spans, build_span_candidate_matrix
from span_diffusion.templates import build_mask_plan, reconstruct_from_masks


@dataclass
class Example:
    id: str
    group: str
    source: str
    prompt: str
    gold: dict[str, list[str]]


def read_squad(path):
    for article in json.loads(path.read_text())["data"]:
        for paragraph in article["paragraphs"]:
            source = paragraph["context"]
            for qa in paragraph["qas"]:
                answers = [a["text"] for a in qa["answers"]]
                if bool(answers) == qa["is_impossible"]:
                    raise ValueError(f"Inconsistent answerability for {qa['id']}")
                prompt = (
                    'Answer the question using an exact text span from the passage. '
                    'Leave the "answer" value empty if the passage does not support an answer. '
                    'Return the result in a JSON code block.\n\n'
                    f"Passage:\n{source}\n\nQuestion: {qa['question']}"
                )
                yield Example(qa["id"], article["title"], source, prompt, {"answer": answers})


def read_wikievents(path, ontology):
    schema = json.loads(ontology.read_text())
    # This subtype occurs in the release but has no ontology entry. Use the roles
    # of its published RequestCommand parent variant for the whole event.
    schema["Contact.RequestCommand.Correspondence"] = schema["Contact.RequestCommand.Unspecified"]
    with path.open() as stream:
        for line in stream:
            doc = json.loads(line)
            tokens = doc["tokens"]
            source = " ".join(tokens)
            entities = {e["id"]: e for e in doc["entity_mentions"]}
            for event in doc["event_mentions"]:
                event_type = event["event_type"]
                roles = sorted(set(schema[event_type]["roles"]))
                gold = {role: [] for role in roles}
                for arg in event["arguments"]:
                    entity = entities[arg["entity_id"]]
                    span = " ".join(tokens[entity["start"]:entity["end"]])
                    gold[arg["role"]].append(span)
                trigger = event["trigger"]
                start, end = trigger["start"], trigger["end"]
                marked = " ".join([*tokens[:start], "[TRIGGER]", *tokens[start:end],
                                   "[/TRIGGER]", *tokens[end:]])
                prompt = (
                    "Fill the listed roles for the event at the marked trigger. "
                    "Use exact text spans from the document. If more than one span fills a role, "
                    "give one. Leave a role empty when the document does not provide a filler. "
                    "Return the result in a JSON code block.\n\n"
                    f"Event type: {event_type}\nRoles: {', '.join(roles)}\n\nDocument:\n{marked}"
                )
                yield Example(event["id"], doc["doc_id"], source, prompt, gold)


def read_wdc_pave(path):
    with path.open() as stream:
        for line in stream:
            doc = json.loads(line)
            title = (doc.get("input_title") or "").strip()
            desc = (doc.get("input_description") or "").strip()
            source = f"Title: {title}\nDescription: {desc}" if desc else f"Title: {title}"
            attrs = sorted(doc["target_scores"].keys())
            gold = {
                attr: [
                    val for val, meta in doc["target_scores"][attr].items()
                    if val != "n/a" and meta.get("score", 0) > 0
                ]
                for attr in attrs
            }
            prompt = (
                "Extract the listed attributes for this product using exact text spans from the product text. "
                "If more than one span fills an attribute, give one. "
                "Leave an attribute empty when the product text does not provide a value. "
                "Return the result in a JSON code block.\n\n"
                f"Category: {doc['category']}\nAttributes: {', '.join(attrs)}\n\nProduct:\n{source}"
            )
            yield Example(str(doc["id"]), str(doc.get("cluster_id", doc["id"])), source, prompt, gold)


def load_examples(data, task):
    if task == "squad":
        rows = list(read_squad(data / "squad-dev-v2.0.json"))
    elif task == "wikievents":
        rows = list(read_wikievents(data / "wikievents-test.jsonl", data / "wikievents-roles.json"))
    elif task == "wdc_pave":
        rows = list(read_wdc_pave(data / "wdc_pave-test.jsonl"))
    else:
        raise ValueError(f"Unknown task: {task}")
    if not rows or len({row.id for row in rows}) != len(rows):
        raise ValueError(f"Empty split or duplicate example IDs for {task}")
    return rows


def describe(rows, task):
    counts = Counter(len(values) for row in rows for values in row.gold.values())
    return {"examples": len(rows), "groups": len({row.group for row in rows}),
            "empty_slots": counts[0], "present_slots": sum(counts.values()) - counts[0],
            "multi_filler_slots": sum(n for k, n in counts.items() if k > 1)
            if task in ("wikievents", "wdc_pave") else 0}


def prepare_inputs(tokenizer, rows, width, max_positions):
    inputs = []
    for row in rows:
        plan = build_mask_plan(tokenizer, {}, list(row.gold), width, row.source)
        messages = [{"role": "user", "content": row.prompt},
                    {"role": "assistant", "content": plan.skeleton}]
        rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=False,
                                                 tokenize=False)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        positions = [i for i, token_id in enumerate(ids) if token_id == tokenizer.mask_token_id]
        if len(positions) != plan.total_masks or len(ids) > max_positions:
            raise ValueError(f"Invalid input for {row.id}: {len(ids)} tokens, {len(positions)} masks")
        inputs.append((row, plan, ids, positions))
    # Similar input lengths reduce right padding and the set of projected positions.
    return sorted(inputs, key=lambda item: len(item[2]))


def predict(model, tokenizer, inputs, batch_size, width, null_id):
    import torch

    device = model.device
    pos = torch.arange(width, device=device)

    @lru_cache(maxsize=1600)
    def candidates(source):
        spans = build_candidate_spans(tokenizer, source, width)
        forbidden = {tokenizer.mask_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id, null_id}
        spans = [span for span in spans if forbidden.isdisjoint(span)]
        matrix, _ = build_span_candidate_matrix(spans, width, null_id)
        return matrix, set(spans)

    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start:start + batch_size]
            length = max(len(ids) for _, _, ids, _ in batch)
            token_ids = torch.tensor([ids + [tokenizer.eos_token_id] * (length - len(ids))
                                      for _, _, ids, _ in batch], device=device)
            attention = torch.tensor([[1] * len(ids) + [0] * (length - len(ids))
                                      for _, _, ids, _ in batch], device=device)
            keep = sorted({p for _, _, _, positions in batch for p in positions})
            kept_index = {p: i for i, p in enumerate(keep)}
            logits = model(token_ids, attention_mask=attention,
                           logits_to_keep=torch.tensor(keep, device=device)).logits
            if logits.shape[1] != len(keep):
                raise RuntimeError("Model did not honor masked-position projection")
            for i, (row, plan, ids, positions) in enumerate(batch):
                slots = logits[i, [kept_index[p] for p in positions]].reshape(-1, width,
                                                                             logits.shape[-1])
                greedy = slots.argmax(dim=-1).tolist()
                matrix, spans = candidates(row.source)
                matrix = matrix.to(device)
                # For equal-width hypotheses the softmax normalizers cancel from
                # the joint log-probability difference, including the empty row.
                scores = slots[:, pos, matrix].float().sum(dim=-1)
                constrained = matrix[scores.argmax(dim=-1)].tolist()
                margins = (scores[:, 0] - scores[:, 1:].amax(dim=-1)).tolist()
                predictions = {}
                for mode, values in (("greedy", greedy), ("span", constrained)):
                    sequence = ids.copy()
                    for p, token in zip(positions, (t for slot in values for t in slot)):
                        sequence[p] = token
                    filled = reconstruct_from_masks(tokenizer, ids, sequence, plan.keys,
                                                    plan.budgets, skip_ids=(null_id,))
                    predictions[mode] = {
                        key: {"text": filled.get(key, ""), "token_ids": tokens,
                              "all_null": all(t == null_id for t in tokens)}
                        for key, tokens in zip(plan.keys, values)
                    }
                yield {
                    "id": row.id, "group": row.group, "gold": row.gold, "null_id": null_id,
                    "predictions": predictions,
                    "empty_margin": dict(zip(plan.keys, margins)),
                    "exact_candidate": {
                        key: any(tuple(tokenizer.encode(value, add_special_tokens=False)) in spans
                                 for value in values)
                        for key, values in row.gold.items() if values
                    },
                }


def run(args, rows):
    from span_diffusion.models import load_model_and_tokenizer

    model, tokenizer = load_model_and_tokenizer(args.model)
    model.eval()
    null_id = (tokenizer.eos_token_id if args.null_token == "eos"
               else tokenizer.convert_tokens_to_ids(args.null_token))
    if null_id is None or null_id in (tokenizer.unk_token_id, tokenizer.mask_token_id):
        raise ValueError(f"Invalid abstention token {args.null_token} for {args.model}")
    inputs = prepare_inputs(tokenizer, rows, args.width, model.config.max_position_embeddings)
    print(f"{args.task}: {len(inputs)} examples, maximum input length {len(inputs[-1][2])}",
          flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    with partial.open("w") as stream:
        for i, prediction in enumerate(predict(model, tokenizer, inputs, args.batch_size,
                                               args.width, null_id), 1):
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                stream.flush()
                print(f"{args.task}: {i}/{len(inputs)}", flush=True)
    partial.replace(args.output)


def normalize_squad(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def squad_f1(prediction, reference):
    pred = prediction.split()
    ref = reference.split()
    if not pred or not ref:
        return float(pred == ref)
    overlap = sum((Counter(pred) & Counter(ref)).values())
    return 2 * overlap / (len(pred) + len(ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/null_transfer")
    parser.add_argument("--task", choices=("squad", "wikievents", "wdc_pave"), required=True)
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--null-token", default="<|null|>")
    parser.add_argument("--width", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    rows = load_examples(args.data, args.task)
    if args.inspect:
        print(json.dumps(describe(rows, args.task)))
        return
    if not args.model or not args.output or min(args.width, args.batch_size, args.limit or 1) < 1:
        parser.error("Supply a model, output path, and positive width, batch size and limit")
    run(args, rows[:args.limit])


if __name__ == "__main__":
    main()
