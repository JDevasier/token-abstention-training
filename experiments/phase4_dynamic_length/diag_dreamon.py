"""DreamOn edit-trajectory and seed-length diagnostic on os_dev (n=200).

Logs step-by-step slot lengths, <expand> vs. <delete>
trajectories on gold-present vs. absent slots, and evaluates seed_masks in {2, 4} on
fine-tuned DreamOn (seed 42) to distinguish premature deletion from under-expansion.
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
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/fsp/os_dev.pkl")
    ap.add_argument("--seed-masks", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda").eval()
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    mask_id = tok.mask_token_id
    eos_id = tok.eos_token_id

    examples = subsample(load_examples(args.data), args.limit, args.sample_seed)
    provider = FrameInfoProvider(None)

    slot_stats = {
        "gold_short_1_3": {"n": 0, "empty": 0, "ever_expanded": 0, "shrank_from_seed": 0, "max_len_sum": 0, "final_len_sum": 0, "steps_sum": 0},
        "gold_long_4p": {"n": 0, "empty": 0, "ever_expanded": 0, "shrank_from_seed": 0, "max_len_sum": 0, "final_len_sum": 0, "steps_sum": 0},
        "absent": {"n": 0, "empty": 0, "ever_expanded": 0, "shrank_from_seed": 0, "max_len_sum": 0, "final_len_sum": 0, "steps_sum": 0},
    }

    preds, golds, invs = [], [], []
    t0 = time.time()
    for idx_i, ex in enumerate(examples, 1):
        gold = {fe.name: fe.text for fe in ex.fes}
        inv = set(provider.fe_names(ex.frame, core_only=False))
        keys = select_keys("all", gold, provider.fe_names(ex.frame, core_only=False))
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame),
            input_sentence=ex.highlighted(),
        )
        header = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False
        ) if tok.chat_template else prompt + "\n"

        filled: dict[str, str] = {}
        for i, k in enumerate(keys):
            done = ", ".join(f'{json.dumps(kk)}: "{filled[kk]}"' for kk in keys[:i] if kk in filled)
            prefix_text = f'{header}```json\n{{{done}{", " if done else ""}{json.dumps(k)}: "'
            suffix_text = '"}\n```'
            prefix = [tok.bos_token_id] + enc(prefix_text)
            middle = [mask_id] * args.seed_masks
            suffix = enc(suffix_text) + [eos_id]
            input_ids = torch.LongTensor([prefix + middle + suffix]).to("cuda")
            out = model.diffusion_generate(
                input_ids, temperature=args.temperature, alg="entropy", alg_temp=0,
                top_p=args.top_p, max_new_tokens=args.max_new_tokens,
                return_dict_in_generate=True, output_history=True, number_transfer_tokens=1,
            )
            seq = out.sequences[0].tolist()
            gen = seq[len(prefix) : len(seq) - len(suffix)]
            text = tok.decode(gen, skip_special_tokens=True)
            cut = text.find('"')
            if cut != -1:
                text = text[:cut]
            val = text.strip()
            if val:
                filled[k] = val

            # Trajectory lengths from out.history (each h is a 1D tensor of length current_window_length)
            hist = getattr(out, "history", None) or []
            mid_lens = [args.seed_masks]
            n_del_events = 0
            n_exp_events = 0
            for h in hist:
                hseq = h.tolist() if hasattr(h, "tolist") else list(h)
                ml = max(0, len(hseq) - len(prefix) - len(suffix))
                if ml < mid_lens[-1]:
                    n_del_events += 1
                elif ml > mid_lens[-1]:
                    n_exp_events += 1
                mid_lens.append(ml)
            final_len = len(gen)
            max_len = max([final_len, *mid_lens])
            # Each forward pass appends 1 snapshot before edits + 1 per delete/expand event
            n_steps = max(1, len(hist) - n_del_events - n_exp_events)

            if k not in gold:
                bkt = "absent"
            else:
                n_words = len(ev._norm(gold[k]).split())
                bkt = "gold_short_1_3" if n_words <= 3 else "gold_long_4p"
            st = slot_stats[bkt]
            st["n"] += 1
            st["empty"] += int(not val)
            st["ever_expanded"] += int(max_len > args.seed_masks)
            st["shrank_from_seed"] += int(final_len < args.seed_masks)
            st["max_len_sum"] += max_len
            st["final_len_sum"] += final_len
            st["steps_sum"] += n_steps

        preds.append(filled)
        golds.append(gold)
        invs.append(inv)
        if idx_i % 25 == 0 or idx_i == len(examples):
            print(f"  diag {idx_i}/{len(examples)} ({time.time()-t0:.1f}s)", flush=True)

    res = ev.score(preds, golds, invs)
    summary_stats = {}
    for bkt, st in slot_stats.items():
        n = max(1, st["n"])
        summary_stats[bkt] = {
            "n": st["n"],
            "empty_rate": round(st["empty"] / n, 4),
            "ever_expanded_rate": round(st["ever_expanded"] / n, 4),
            "shrank_from_seed_rate": round(st["shrank_from_seed"] / n, 4),
            "mean_max_len": round(st["max_len_sum"] / n, 2),
            "mean_final_len": round(st["final_len_sum"] / n, 2),
            "mean_steps_per_slot": round(st["steps_sum"] / n, 2),
        }
    out_obj = {
        "model": args.model,
        "data": args.data,
        "seed_masks": args.seed_masks,
        "n": res.n_examples,
        "exact": res.exact,
        "partial": res.partial,
        "trajectory": summary_stats,
        "seconds": round(time.time() - t0, 1),
    }
    print("\n=== DREAMON DIAGNOSTIC ===")
    print(json.dumps(out_obj, indent=2))
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    Path(args.output).write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
