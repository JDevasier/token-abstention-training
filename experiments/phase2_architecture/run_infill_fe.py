"""Frame-element identification via JSON infilling with a masked diffusion LM (dllm).

Poses FE identification as infilling: the assistant JSON has fixed FE-name keys and masked
values; the MDLM fills only the values. Supports the decoding-steps knob and the
key-set / mask-budget knobs.

Example (LLaDA, oracle keys + oracle length, all-at-once decode):
    python experiments/phase2_architecture/run_infill_fe.py \
        --model GSAI-ML/LLaDA-8B-Instruct \
        --data data/fsp/os_test.pkl \
        --key-set gold --budget oracle --steps 1 --limit 200 \
        --output outputs/llada_gold_oracle_s1.jsonl

Dry run (no GPU/model; prints the first prompt + skeleton and exits):
    python experiments/phase2_architecture/run_infill_fe.py --data <pkl> --dry-run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Make src/ importable without an editable install.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import (
    PROMPT_TEMPLATE,
    build_mask_plan,
    compute_fe_priors,
    padding_diagnostics,
    parse_filled,
    reconstruct_freeform,
    reconstruct_from_masks,
    select_keys,
)


def _aggregate_padding(items) -> dict:
    """Summarize fixed-budget padding behavior across all value slots.

    A slot is "used" if it produced content (a present FE). We report how much of the
    budget was consumed and how often the two Method-1 failure modes fire:
      content_after_pad_rate : span silently truncated (content emitted after a pad)
      saturated_rate         : no pad at all -> budget may have clipped a longer span
    """
    slots = [d for it in items for d in it.get("diag", [])]
    if not slots:
        return {}
    used_slots = [d for d in slots if d["used"] > 0]
    n = len(slots)
    nu = max(1, len(used_slots))
    uniq_budgets = {d["budget"] for d in slots}
    budget = next(iter(uniq_budgets)) if len(uniq_budgets) == 1 else round(
        sum(d["budget"] for d in slots) / n, 2
    )
    return {
        "budget": budget,
        "n_slots": n,
        "mean_used_tokens": round(sum(d["used"] for d in used_slots) / nu, 2),
        "mean_fill_ratio": round(sum(d["used"] / d["budget"] for d in used_slots) / nu, 3),
        "content_after_pad_rate": round(sum(d["content_after_pad"] for d in slots) / n, 4),
        "saturated_rate": round(sum(d["saturated"] for d in used_slots) / nu, 4),
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--data", required=True, help="Path to os_*.pkl split")
    ap.add_argument("--frame-descriptions-csv", default=None,
                    help="Optional Devasier frame_descriptions CSV for exact prompt parity")
    ap.add_argument("--extra-frames-dir", default=None,
                    help="Optional directory of custom FrameNet-format XML frame definitions "
                         "(e.g., Arslan et al. 2020 fact-checking frames)")
    ap.add_argument("--key-set", choices=["gold", "core", "all"], default="all",
                    help="gold=oracle FE keys; core/all=frame's FE inventory (exercises nulls)")
    ap.add_argument("--budget", default="oracle",
                    help="'oracle' (gold span token length), 'prior' (empirical per-FE median from "
                         "--prior-data), or an int mask budget per value")
    ap.add_argument("--prior-data", default=None,
                    help="Training split pkl (e.g. data/fsp/os_train.pkl) used when --budget prior")
    ap.add_argument("--prior-min-freq", type=float, default=0.0,
                    help="When --budget prior, keep only candidate FEs with training presence rate "
                         ">= this threshold (0.0 keeps all candidate FEs; 0.5 = majority pruning)")
    ap.add_argument("--steps", type=int, default=1,
                    help="Absolute denoising steps (whole batch). 1 => all-at-once. Ignored if "
                         "--tokens-per-step is set.")
    ap.add_argument("--tokens-per-step", default=None,
                    help="reveal ~this many masks per step, computed PER EXAMPLE as "
                         "steps=ceil(N/k). Int k, or 'all'/'N' for k=N (=> 1 step, all-at-once). "
                         "Overrides --steps.")
    ap.add_argument("--block-size", type=int, default=4096,
                    help="Set >= sequence length to keep one block so --steps is a global knob")
    ap.add_argument("--remasking", choices=["low_confidence", "random"], default="low_confidence")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="Evaluate a random sample of this many examples (see --sample-seed)")
    ap.add_argument("--sample-seed", type=int, default=0,
                    help="Seed for the --limit random subsample (default 0)")
    ap.add_argument("--output", default=None, help="JSONL of per-example predictions")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    # --- null-fix method selection ---
    ap.add_argument("--null-fix", choices=["pad", "whitespace", "null_token"], default="pad",
                    help="pad=Method1 (EOS pad, strip); whitespace=Method2 (unquoted masks, "
                         "model pads with spaces, valid JSON); null_token=Method8 (requires a "
                         "<null>-fine-tuned model)")
    ap.add_argument("--null-token", default="<|null|>",
                    help="The <null> token string for --null-fix null_token")
    ap.add_argument("--constrain-to-sentence", action="store_true",
                    help="Copy constraint: restrict value tokens to {sentence tokens} + terminators "
                         "(copy constraint). Use with --null-fix pad or null_token (quote mode).")
    ap.add_argument("--constrain-to-span", action="store_true",
                    help="Sequence-level copy constraint: restrict each value slot to exact "
                         "contiguous word substrings of the input sentence (strict-trailing MAP).")
    ap.add_argument("--span-score", choices=["joint", "mean_tok"], default="joint",
                    help="Scoring rule for --constrain-to-span: 'joint' = exact joint log-prob "
                         "over span + trailing abstention; 'mean_tok' = length-normalized span "
                         "log-prob (no abstention; for zero-shot gold-FE localization).")
    ap.add_argument("--forbid-null", action="store_true",
                    help="Mask out the abstention token (<|null|>) during decoding (and disable "
                         "empty candidates under --constrain-to-span). Used for oracle-gold "
                         "localization controls.")
    return ap.parse_args()


_MODE = {"pad": "quote", "whitespace": "whitespace", "null_token": "quote"}


def build_items(args):
    """Return list of dicts: {example, keys, gold, plan-inputs} — model-independent part."""
    examples = load_examples(args.data)
    examples = subsample(examples, args.limit, args.sample_seed)
    provider = FrameInfoProvider(
        args.frame_descriptions_csv,
        extra_frames_dir=args.extra_frames_dir,
    )

    items = []
    for ex in examples:
        gold = {fe.name: fe.text for fe in ex.fes}
        if args.key_set == "gold":
            keys = select_keys("gold", gold)
            inventory = set(gold)
        else:
            core_only = args.key_set == "core"
            inv_names = provider.fe_names(ex.frame, core_only=core_only)
            keys = select_keys(args.key_set, gold, inv_names)
            inventory = set(provider.fe_names(ex.frame, core_only=False))
        prompt = PROMPT_TEMPLATE.format(
            frame_info=provider.description(ex.frame),
            input_sentence=ex.highlighted(),
        )
        items.append(
            {"ex": ex, "gold": gold, "keys": keys, "prompt": prompt, "inventory": inventory}
        )
    return items


def main():
    args = parse_args()
    items = build_items(args)

    if args.dry_run:
        it = items[0]
        print("=== PROMPT (user turn) ===\n" + it["prompt"])
        print("\n=== KEYS ===", it["keys"])
        print("=== GOLD ===", it["gold"])
        print("\n(Load a tokenizer to see the masked skeleton; --dry-run skips model load.)")
        print(f"\nTotal examples: {len(items)}")
        return

    import torch  # noqa
    import transformers
    import dllm
    from span_diffusion.models import load_model_and_tokenizer

    transformers.set_seed(args.seed)
    model, tokenizer = load_model_and_tokenizer(args.model)
    model = model.eval()
    sampler = dllm.core.samplers.MDLMSampler(model=model, tokenizer=tokenizer)
    cfg = dllm.core.samplers.MDLMSamplerConfig(
        steps=args.steps,
        block_size=args.block_size,
        temperature=args.temperature,
        remasking=args.remasking,
    )

    mode = _MODE[args.null_fix]
    # <null> handling (TAT): the fine-tuned model's tokenizer already has the token.
    # <null> is allowed under the copy constraint and *skipped* (treated as "") anywhere in the slot
    # rather than truncating, so both trailing and interior <null>s reconstruct cleanly.
    null_id = None
    extra_allowed = ()
    skip_null = ()
    if args.null_fix == "null_token":
        null_id = tokenizer.convert_tokens_to_ids(args.null_token)
        assert null_id is not None and null_id != tokenizer.unk_token_id, (
            f"{args.null_token!r} not in tokenizer; pass a --model fine-tuned with the null token"
        )
        extra_allowed = (null_id,)
        skip_null = (null_id,)
    if args.constrain_to_sentence and args.constrain_to_span:
        raise SystemExit("Pass at most one of --constrain-to-sentence and --constrain-to-span")
    if args.constrain_to_sentence or args.forbid_null:
        from span_diffusion.infill import build_allowed_ids, constrained_infill
        if args.constrain_to_sentence and mode not in ("quote", "whitespace"):
            raise SystemExit(
                "--constrain-to-sentence requires --null-fix pad, whitespace, or null_token"
            )
    forbidden_ids: tuple[int, ...] = ()
    if args.forbid_null and null_id is not None:
        forbidden_ids = (null_id,)
        extra_allowed = tuple(t for t in extra_allowed if t != null_id)
    span_pad_ids: tuple[int, ...] = ()
    if args.constrain_to_span:
        from span_diffusion.infill import span_constrained_infill
        if mode != "quote":
            raise SystemExit("--constrain-to-span requires quote mode (--null-fix pad or null_token)")
        if args.null_fix == "null_token":
            span_pad_ids = (null_id,)
        else:
            p_ids = [
                t for t in (getattr(tokenizer, "eos_token_id", None), getattr(tokenizer, "pad_token_id", None))
                if t is not None
            ]
            # Deduplicate preserving order (eos_token_id first as canonical fill id)
            span_pad_ids = tuple(dict.fromkeys(p_ids))
            assert span_pad_ids, "Tokenizer has neither eos_token_id nor pad_token_id"
    # Whitespace-mode masks are unquoted: under the copy constraint the model must still be able
    # to emit its own `"`, in-span `,`, and the bare `null` literal, none of which the sentence
    # scan guarantees.
    constrain_extra_literals = ('"', ",", "null") if mode == "whitespace" else ()

    priors = None
    if args.budget == "prior":
        if not args.prior_data:
            raise SystemExit("--budget prior requires --prior-data (e.g. data/fsp/os_train.pkl)")
        train_examples = load_examples(args.prior_data)
        priors = compute_fe_priors(train_examples, tokenizer)
        print(
            f"Computed empirical FE priors from {args.prior_data} "
            f"(global_median={priors.global_len}, min_freq={args.prior_min_freq})",
            flush=True,
        )

    # Build masked skeletons + tokenized inputs.
    for it in items:
        keys_for_ex = it["keys"]
        budget_arg = args.budget
        if priors is not None:
            if args.prior_min_freq > 0.0:
                keys_for_ex = [
                    k for k in keys_for_ex
                    if priors.freq_for(it["ex"].frame, k) >= args.prior_min_freq
                ]
            budget_arg = {k: priors.budget_for(it["ex"].frame, k) for k in keys_for_ex}
        plan = build_mask_plan(
            tokenizer, it["gold"], keys_for_ex, budget_arg, it["ex"].text, mode=mode
        )
        it["plan"] = plan
        if plan.total_masks == 0:
            it["input_ids"] = []
            it["steps"] = 0
            continue
        messages = [
            {"role": "user", "content": it["prompt"]},
            {"role": "assistant", "content": plan.skeleton},
        ]
        # Render to a string then encode. This is robust across transformers versions;
        # apply_chat_template(tokenize=True) silently mistokenizes the custom LLaDA
        # template on some newer releases, which would corrupt the mask positions.
        rendered = tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=False
        )
        it["input_ids"] = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        n_masks = it["input_ids"].count(tokenizer.mask_token_id)
        assert n_masks == plan.total_masks, (
            f"tokenized mask count {n_masks} != planned {plan.total_masks}; "
            "the mask token is not being tokenized atomically"
        )
        # Per-example denoising steps. tokens_per_step k -> steps = ceil(N/k);
        # k='all'/'N' -> 1 step. Otherwise use the fixed absolute --steps.
        if args.tokens_per_step is None:
            it["steps"] = args.steps
        elif str(args.tokens_per_step).lower() in ("all", "n"):
            it["steps"] = 1
        else:
            k = int(args.tokens_per_step)
            it["steps"] = max(1, math.ceil(n_masks / k))

    # Group by (steps) so a batch shares a step budget, then batch within each group.
    from collections import defaultdict
    groups: dict[int, list] = defaultdict(list)
    for it in items:
        if it["plan"].total_masks == 0:
            it["pred"] = {}
            continue
        groups[it["steps"]].append(it)

    preds: list[dict] = []
    t0 = time.time()
    done = 0
    for steps_val, group in groups.items():
      for start in range(0, len(group), args.batch_size):
        batch = group[start : start + args.batch_size]
        inputs = [it["input_ids"] for it in batch]
        if args.constrain_to_span:
            seqs = span_constrained_infill(
                model,
                tokenizer,
                inputs,
                slot_budgets_list=[it["plan"].budgets for it in batch],
                sentences=[it["ex"].text for it in batch],
                steps=steps_val,
                pad_ids=span_pad_ids,
                allow_empty=(args.span_score != "mean_tok") and (not args.forbid_null),
                score_mode=args.span_score,
                remasking=args.remasking,
            )
        elif args.constrain_to_sentence:  # Copy constraint: per-example copy constraint
            allowed = [
                build_allowed_ids(
                    tokenizer, it["ex"].text, extra_ids=extra_allowed,
                    extra_literals=constrain_extra_literals,
                )
                for it in batch
            ]
            seqs = constrained_infill(
                model, tokenizer, inputs, steps=steps_val, allowed_ids=allowed,
                forbidden_ids=forbidden_ids,
                temperature=args.temperature, remasking=args.remasking,
            )
        elif forbidden_ids:
            seqs = constrained_infill(
                model, tokenizer, inputs, steps=steps_val, allowed_ids=None,
                forbidden_ids=forbidden_ids,
                temperature=args.temperature, remasking=args.remasking,
            )
        else:
            seqs = sampler.infill(inputs, cfg, steps=steps_val, return_dict=True).sequences.tolist()
        for it, seq in zip(batch, seqs):
            plan = it["plan"]
            if mode == "whitespace":
                # Whitespace mode: masks are unquoted. Recover per-key by position (immune to one
                # slot's malformed quote breaking every other key), falling back to whole-
                # object JSON parsing only if the mask count didn't line up.
                pred = reconstruct_freeform(tokenizer, it["input_ids"], seq, plan.keys, plan.budgets)
                if not pred and it["input_ids"].count(tokenizer.mask_token_id) != sum(plan.budgets):
                    pred = parse_filled(tokenizer.decode(seq), tokenizer)
            else:
                pred = reconstruct_from_masks(
                    tokenizer, it["input_ids"], seq, plan.keys, plan.budgets,
                    skip_ids=skip_null,
                )
                # Note: an empty dict `{}` is a VALID prediction when all slots emit `<null>`/EOS.
                # Only fall back to lenient JSON parsing if mask counts failed to align.
                if not pred and it["input_ids"].count(tokenizer.mask_token_id) != sum(plan.budgets):
                    pad_toks = (args.null_token,) if args.null_fix == "null_token" else ()
                    pred = parse_filled(tokenizer.decode(seq), tokenizer, pad_tokens=pad_toks)
            it["pred"] = pred
            if args.budget != "oracle" and mode != "whitespace":
                it["diag"] = padding_diagnostics(
                    tokenizer, it["input_ids"], seq, plan.keys, plan.budgets,
                    skip_ids=skip_null,
                )
        done += len(batch)
        print(f"  {done}/{len(items)} (steps={steps_val})  ({(time.time()-t0):.1f}s)", flush=True)

    predictions = [it["pred"] for it in items]
    gold = [it["gold"] for it in items]
    inventories = [it["inventory"] for it in items]
    result = ev.score(predictions, gold, inventories)

    steps_used = [it["steps"] for it in items]
    masks_used = [it["plan"].total_masks for it in items]
    summary = {
        "model": args.model,
        "key_set": args.key_set,
        "budget": args.budget,
        "tokens_per_step": args.tokens_per_step,  # None if fixed --steps was used
        "steps": args.steps if args.tokens_per_step is None else "per-example",
        "mean_steps": round(sum(steps_used) / len(steps_used), 2),
        "mean_masks": round(sum(masks_used) / len(masks_used), 2),
        "forward_passes": sum(steps_used),  # cost proxy: one model call per step
        "null_fix": args.null_fix,
        "constrain_to_sentence": args.constrain_to_sentence,
        "constrain_to_span": args.constrain_to_span,
        "span_score": args.span_score if args.constrain_to_span else None,
        "n": result.n_examples,
        "exact": result.exact,
        "partial": result.partial,
        "valid_json_rate": result.valid_json_rate,
        "hallucinated_fe_rate": result.hallucinated_fe_rate,
        "seconds": round(time.time() - t0, 1),
    }
    if args.budget != "oracle":
        summary["padding"] = _aggregate_padding(items)
    print("\n=== RESULT ===")
    print(json.dumps(summary, indent=2))

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(json.dumps({"__summary__": summary}) + "\n")
            for it in items:
                f.write(
                    json.dumps(
                        {
                            "idx": it["ex"].idx,
                            "frame": it["ex"].frame,
                            "gold": it["gold"],
                            "pred": it["pred"],
                            "total_masks": it["plan"].total_masks,
                        }
                    )
                    + "\n"
                )
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
