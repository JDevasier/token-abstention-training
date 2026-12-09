"""Show real inputs/outputs for the FE-infilling task WITHOUT a GPU or model weights.

Builds the actual prompt + masked JSON skeleton my pipeline produces for real FrameNet
examples, then *simulates* the model filling the mask positions (using the gold spans, or a
perturbed span) to demonstrate value reconstruction and scoring end to end. The fills are
simulated — only the templates/tokenization/reconstruction/eval are real.

Needs: pandas, transformers, nltk (+ `python -m nltk.downloader framenet_v17`). Only the
LLaDA *tokenizer* is downloaded (a few MB), not the 16 GB weights.

    python experiments/phase2_architecture/show_examples.py \
        --data data/fsp/os_test.pkl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import (
    PROMPT_TEMPLATE,
    build_mask_plan,
    padding_diagnostics,
    reconstruct_from_masks,
    select_keys,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--frame", default="Giving")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.add_special_tokens({"mask_token": "<|mdm_mask|>"})  # mirror dllm.get_tokenizer
    MASK, EOS = tok.mask_token_id, tok.eos_token_id
    enc = lambda s: list(tok(s, add_special_tokens=False)["input_ids"])

    exs = load_examples(args.data)
    ex = next(e for e in exs if e.frame == args.frame)
    prov = FrameInfoProvider()
    gold = {fe.name: fe.text for fe in ex.fes}
    keys = select_keys("gold", gold)

    def simulate_fill(plan, vals):
        """Render skeleton -> tokens, then fill each key's mask run. A value may be a
        string (encoded then EOS-padded to the budget), a raw token-id list (injected
        verbatim, e.g. to stage a content-after-pad failure), or absent/None (all EOS =>
        parsed as null)."""
        msgs = [
            {"role": "user", "content": "(prompt omitted)"},
            {"role": "assistant", "content": plan.skeleton},
        ]
        rendered = tok.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)
        input_ids = enc(rendered)
        out = list(input_ids)
        pos = [i for i, t in enumerate(input_ids) if t == MASK]
        c = 0
        for k, b in zip(plan.keys, plan.budgets):
            grp = pos[c : c + b]
            c += b
            v = vals.get(k)
            if v is None:
                ids = [EOS] * b
            elif isinstance(v, list):
                ids = (v + [EOS] * b)[:b]
            else:
                ids = enc(v)[:b] + [EOS] * max(0, b - len(enc(v)))
            for p, t in zip(grp, ids):
                out[p] = t
        return input_ids, out

    def run(plan, vals, inv=None):
        ii, oo = simulate_fill(plan, vals)
        rec = reconstruct_from_masks(tok, ii, oo, plan.keys, plan.budgets)
        r = ev.score([rec], [gold], [inv] if inv else None)
        line = f"  recon: {rec}\n  exact F1: {r.exact['f1']:.3f} | partial F1: {r.partial['f1']:.3f}"
        if inv:
            line += f" | valid: {r.valid_json_rate:.2f} | hallucinated_FE: {r.hallucinated_fe_rate:.2f}"
        print(line)

    # ---- the real prompt ----
    prompt = PROMPT_TEMPLATE.format(
        frame_info=prov.description(ex.frame), input_sentence=ex.highlighted()
    )
    print("=" * 80)
    print("USER PROMPT (real)")
    print("=" * 80)
    print(prompt)

    planA = build_mask_plan(tok, gold, keys, "oracle", ex.text)
    print("=" * 80)
    print("ASSISTANT SKELETON — gold keys, oracle length (real)")
    print("=" * 80)
    print(planA.skeleton)
    print(f"keys={planA.keys}  budgets(tokens)={planA.budgets}  total_masks={planA.total_masks}")

    print("\n--- CASE A: model fills correctly (simulated) ---")
    print(f"  gold : {gold}")
    run(planA, gold)

    print("\n--- CASE B: model predicts a wrong Recipient span (simulated) ---")
    wrong = dict(gold)
    # drop a leading token from the multi-token FE to show exact vs partial
    rk = next((k for k in gold if len(gold[k].split()) > 1), None)
    if rk:
        wrong[rk] = " ".join(gold[rk].split()[1:])
        print(f"  predicts {rk!r} = {wrong[rk]!r}  (gold {gold[rk]!r})")
    run(planA, wrong)

    # ---- oracle vs fixed-N with padding ----
    def show_pad(plan, vals):
        ii, oo = simulate_fill(plan, vals)
        rec = reconstruct_from_masks(tok, ii, oo, plan.keys, plan.budgets)
        diag = padding_diagnostics(tok, ii, oo, plan.keys, plan.budgets)
        r = ev.score([rec], [gold])
        print(f"  recon: {rec}")
        for d in diag:
            print(
                f"    slot {d['key']:<10} budget={d['budget']:>2} used={d['used']:>2}"
                f"  content_after_pad={d['content_after_pad']}  saturated={d['saturated']}"
            )
        print(f"  exact F1: {r.exact['f1']:.3f} | partial F1: {r.partial['f1']:.3f}")

    N = 8
    planN = build_mask_plan(tok, gold, keys, N, ex.text)
    print("\n" + "=" * 80)
    print(f"CASE C: fixed budget={N} masks/value + padding (deployable; no length leak)")
    print("=" * 80)
    print(f"skeleton has {planN.total_masks} masks ({len(keys)} keys x {N}); oracle used "
          f"only {planA.total_masks}")
    print(f"--- C1: model fills the right spans, then EOS-pads the surplus ---")
    print(f"  gold : {gold}")
    show_pad(planN, gold)

    print(f"\n--- C2: FAILURE MODE — model emits a pad *between* content tokens ---")
    # 'to' <EOS> 'Goodwill' <EOS>...  -> Method-1 truncation keeps only 'to'
    broken = {"Donor": gold["Donor"],
              "Recipient": enc("to") + [EOS] + enc("Goodwill")}
    print("  Recipient tokens injected: 'to' <EOS> 'Goodwill'  (gold 'to Goodwill')")
    show_pad(planN, broken)

    all_keys = select_keys("all", gold, prov.fe_names(ex.frame))
    planD = build_mask_plan(tok, gold, all_keys, N, ex.text)
    print("\n" + "=" * 80)
    print(f"CASE D: ALL {len(all_keys)} FE keys, fixed budget={N} (null + length problem together)")
    print("=" * 80)
    print(f"total_masks={planD.total_masks} (model must fill {len(gold)}, null the other "
          f"{len(all_keys) - len(gold)})")
    run(planD, gold, inv=set(prov.fe_names(ex.frame)))


if __name__ == "__main__":
    main()
