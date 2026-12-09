"""DreamOn baseline — FE identification with DreamOn's variable-length infilling.

DreamOn (Dream-org/DreamOn-v0-7B) grows/shrinks a masked region via `<expand>`/`<delete>` tokens,
so we do NOT commit a mask budget — we seed each value slot with a few masks and let the model
expand to the needed length (its whole selling point: matches oracle-length infilling).

DreamOn's `diffusion_generate` fills a single prefix+`[mask]*k`+suffix hole. Our JSON has several
value slots, so we fill them **one slot at a time**, left to right: the prefix is the prompt plus the
JSON built so far up to `"key": "`, the suffix is `", ...rest of skeleton... }`. Later slots see the
earlier fills. This is the faithful per-slot analog of our fixed-budget infilling, minus the budget.

GPU code — mirrors references/DreamOn/demo/quickstart.py. Not run in the CPU test suite.

    python experiments/phase4_dynamic_length/run_dreamon.py \
        --model Dream-org/DreamOn-v0-7B \
        --data data/fsp/os_test.pkl \
        --key-set gold --seed-masks 2 --limit 500 --output outputs/dreamon_gold.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import PROMPT_TEMPLATE, select_keys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Dream-org/DreamOn-v0-7B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--frame-descriptions-csv", default=None)
    ap.add_argument("--extra-frames-dir", default=None)
    ap.add_argument("--key-set", choices=["gold", "core", "all"], default="all")
    ap.add_argument("--seed-masks", type=int, default=2,
                    help="Initial masks per slot; DreamOn expands/contracts from here")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=None,
                    help="Evaluate a random sample of this many examples (see --sample-seed)")
    ap.add_argument("--sample-seed", type=int, default=0,
                    help="Seed for the --limit random subsample (default 0)")
    ap.add_argument("--seed", type=int, default=None, help="Seed for DreamOn sampling")
    ap.add_argument("--record-raw-slots", action="store_true",
                    help="Save decoded slot text before quote truncation for structural evaluation")
    ap.add_argument("--output", default=None)
    return ap.parse_args()


def generated_slot_ids(sequence, prefix_ids, suffix_ids, inactive_ids):
    """Recover the active fill from DreamOn's fixed-length return buffer."""
    if sequence[:len(prefix_ids)] != prefix_ids:
        raise ValueError("DreamOn changed the fixed prefix")
    for start in range(len(sequence) - len(suffix_ids), len(prefix_ids) - 1, -1):
        stop = start + len(suffix_ids)
        if sequence[start:stop] == suffix_ids and all(t in inactive_ids for t in sequence[stop:]):
            return sequence[len(prefix_ids):start]
    raise ValueError("DreamOn output is missing its fixed suffix")


def main():
    args = parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda").eval()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    enc = lambda s: tok.encode(s, add_special_tokens=False)

    def infill_slot(prefix_text, suffix_text):
        """Grow a masked region and return the evaluation fill and optional raw text."""
        prefix = [tok.bos_token_id] + enc(prefix_text)
        middle = [tok.mask_token_id] * args.seed_masks
        suffix = enc(suffix_text) + [tok.eos_token_id]
        input_ids = torch.LongTensor([prefix + middle + suffix]).to("cuda")
        out = model.diffusion_generate(
            input_ids, temperature=args.temperature, alg="entropy", alg_temp=0,
            top_p=args.top_p, max_new_tokens=args.max_new_tokens,
            return_dict_in_generate=True, output_history=False, number_transfer_tokens=1,
        )
        seq = out.sequences[0].tolist()
        # Retain quote truncation for the text fed back into subsequent slots.
        text = tok.decode(seq[len(prefix):len(seq) - len(suffix)], skip_special_tokens=True)
        raw = None
        if args.record_raw_slots:
            # The sampler uses zero padding when its EOS setting is unset.
            inactive = {0, tok.eos_token_id, tok.mask_token_id, model.generation_config.eos_token_id}
            ids = generated_slot_ids(seq, prefix, suffix, inactive)
            raw = tok.decode(ids, skip_special_tokens=True)
        return text.split('"', 1)[0].strip(), raw

    examples = load_examples(args.data)
    examples = subsample(examples, args.limit, args.sample_seed)
    provider = FrameInfoProvider(
        args.frame_descriptions_csv,
        extra_frames_dir=args.extra_frames_dir,
    )

    predictions, gold_list, inventories, recorded_slots = [], [], [], []
    t0 = time.time()
    for n, ex in enumerate(examples, 1):
        gold = {fe.name: fe.text for fe in ex.fes}
        if args.key_set == "gold":
            keys = select_keys("gold", gold)
            inv = set(gold)
        else:
            core = args.key_set == "core"
            invnames = provider.fe_names(ex.frame, core_only=core)
            keys = select_keys(args.key_set, gold, invnames)
            inv = set(provider.fe_names(ex.frame, core_only=False))
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame), input_sentence=ex.highlighted()
        )
        header = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
        ) if tok.chat_template else prompt + "\n"

        # Fill slots left to right, growing the JSON string incrementally.
        filled: dict[str, str] = {}
        raw_slots: dict[str, str] = {}
        for i, k in enumerate(keys):
            done = ", ".join(f'{json.dumps(kk)}: "{filled[kk]}"' for kk in keys[:i] if kk in filled)
            prefix_text = f'{header}```json\n{{{done}{", " if done else ""}{json.dumps(k)}: "'
            suffix_text = '"}\n```'
            val, raw = infill_slot(prefix_text, suffix_text)
            if args.record_raw_slots:
                raw_slots[k] = raw
            if val:
                filled[k] = val
        if args.record_raw_slots:
            recorded_slots.append(raw_slots)
        predictions.append(filled)
        gold_list.append(gold)
        inventories.append(inv)
        if n % 20 == 0:
            print(f"  {n}/{len(examples)}  ({time.time()-t0:.1f}s)", flush=True)

    result = ev.score(predictions, gold_list, inventories)
    summary = {
        "model": args.model, "method": "dreamon", "key_set": args.key_set,
        "seed_masks": args.seed_masks, "n": result.n_examples,
        "exact": result.exact, "partial": result.partial,
        "valid_json_rate": result.valid_json_rate,
        "hallucinated_fe_rate": result.hallucinated_fe_rate,
        "seconds": round(time.time() - t0, 1),
    }
    if args.seed is not None:
        summary["sampling_seed"] = args.seed
    print("\n=== RESULT ===")
    print(json.dumps(summary, indent=2))
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(json.dumps({"__summary__": summary}) + "\n")
            for i, (ex, p, g) in enumerate(zip(examples, predictions, gold_list)):
                record = {"idx": ex.idx, "frame": ex.frame, "gold": g, "pred": p}
                if args.record_raw_slots:
                    record["raw_slots"] = recorded_slots[i]
                f.write(json.dumps(record) + "\n")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
