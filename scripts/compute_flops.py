"""Compute exact analytical forward-pass FLOPs per example for all evaluated models
on the unified 500-example os_test split.

Following standard Transformer FLOP accounting (2 FLOPs per multiply-add; Kaplan et al., 2020;
Hoffmann et al., 2022):
  - Single bidirectional MDLM forward pass of sequence length T:
      FLOPs_bidir(T) = L * [ 2*T*(d^2*(2 + 2*n_kv/n_h) + 3*d*d_ff) + 4*T^2*d ] + 2*T*d*V
  - KV-cached causal AR pass with prompt length P and G generated tokens:
      Prefill: L * [ 2*P*(d^2*(2 + 2*n_kv/n_h) + 3*d*d_ff) + 2*P^2*d ] + 2*d*V
      Decode (g=0..G-1): sum_g { L * [ 2*(d^2*(2 + 2*n_kv/n_h) + 3*d*d_ff) + 4*(P+g+1)*d ] + 2*d*V }

Writes `outputs/flops_summary.json`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.templates import PROMPT_TEMPLATE, build_mask_plan, compute_fe_priors, select_keys


CFGS = {
    "illada": dict(L=32, d=4096, d_ff=14336, nh=32, nkv=8, V=155136),
    "llada": dict(L=32, d=4096, d_ff=12288, nh=32, nkv=32, V=126464),
    "dreamon": dict(L=28, d=3584, d_ff=18944, nh=28, nkv=4, V=152064),
    "qwen25_7b": dict(L=28, d=3584, d_ff=18944, nh=28, nkv=4, V=152064),
}


def fwd_flops(cfg: dict, seq_len: int) -> float:
    L, d, d_ff, nh, nkv, V = cfg["L"], cfg["d"], cfg["d_ff"], cfg["nh"], cfg["nkv"], cfg["V"]
    lin_per_layer = 2 * seq_len * (d * d * (2 + 2 * nkv / nh) + 3 * d * d_ff)
    attn_per_layer = 4 * (seq_len ** 2) * d
    lm_head = 2 * seq_len * d * V
    return L * (lin_per_layer + attn_per_layer) + lm_head


def ar_kv_flops(cfg: dict, prompt_len: int, gen_len: int) -> float:
    """Exact analytical FLOPs for causal KV-cached AR prefill (P) + decode (G tokens)."""
    L, d, d_ff, nh, nkv, V = cfg["L"], cfg["d"], cfg["d_ff"], cfg["nh"], cfg["nkv"], cfg["V"]
    lin_per_tok = 2 * (d * d * (2 + 2 * nkv / nh) + 3 * d * d_ff)
    total_toks = prompt_len + gen_len
    lin_total = L * total_toks * lin_per_tok
    # Causal prefill attention: 2 * L * P^2 * d
    # KV-cached decode attention: sum_{g=0}^{G-1} 4 * L * (P + g + 1) * d
    attn_prefill = 2 * L * (prompt_len ** 2) * d
    attn_decode = 4 * L * d * (gen_len * prompt_len + gen_len * (gen_len + 1) // 2)
    # LM head evaluated once at end of prefill + once per generated token
    lm_head = 2 * (1 + gen_len) * d * V
    return lin_total + attn_prefill + attn_decode + lm_head


def main():
    toks = {
        "illada": AutoTokenizer.from_pretrained(
            str(ROOT / "experiments/phase4_dynamic_length/output/illada_null_trail_s42/checkpoint-final"),
            trust_remote_code=True,
        ),
        "llada": AutoTokenizer.from_pretrained(
            str(ROOT / "experiments/phase4_dynamic_length/output/llada_null_trail_s42/checkpoint-final"),
            trust_remote_code=True,
        ),
        "dreamon": AutoTokenizer.from_pretrained(
            str(ROOT / "experiments/phase4_dynamic_length/output/dreamon_ft/checkpoint-final"),
            trust_remote_code=True,
        ),
    }

    examples = subsample(load_examples(str(ROOT / "data/fsp/os_test.pkl")), 500, 0)
    provider = FrameInfoProvider(None)

    out: dict[str, dict] = {}

    for mname in ["illada", "llada"]:
        tok = toks[mname]
        cfg = CFGS[mname]
        for setting, key_set, budget, scheds in [
            ("gold_oracle", "gold", "oracle", [("s8", lambda m: 8)]),
            ("gold_b10", "gold", "10", [("s8", lambda m: 8)]),
            (
                "all_b10",
                "all",
                "10",
                [
                    ("tps1", lambda m: max(1, m)),
                    ("tps4", lambda m: max(1, math.ceil(m / 4))),
                    ("b10_s8", lambda m: 8),
                    ("tpsall", lambda m: 1),
                ],
            ),
            ("all_b20", "all", "20", [("b20_s8", lambda m: 8), ("b20_tpsall", lambda m: 1)]),
        ]:
            seq_lens, masks = [], []
            for ex in examples:
                gold = {fe.name: fe.text for fe in ex.fes}
                keys = select_keys(
                    key_set,
                    gold,
                    None if key_set == "gold" else provider.fe_names(ex.frame, core_only=False),
                )
                prompt = PROMPT_TEMPLATE.format(
                    frame_info=provider.description(ex.frame),
                    input_sentence=ex.highlighted(),
                )
                plan = build_mask_plan(tok, gold, keys, budget, ex.text, mode="quote")
                rendered = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": plan.skeleton}],
                    add_generation_prompt=False,
                    tokenize=False,
                )
                seq_lens.append(len(tok(rendered, add_special_tokens=False)["input_ids"]))
                masks.append(plan.total_masks)
            mean_T = sum(seq_lens) / len(seq_lens)
            for sname, sfn in scheds:
                tflops = sum(sfn(m) * fwd_flops(cfg, T) for T, m in zip(seq_lens, masks)) / len(examples) / 1e12
                mean_st = sum(sfn(m) for m in masks) / len(examples)
                key = f"{mname}_{setting}_{sname}" if setting.startswith("gold_") else f"{mname}_{sname}"
                out[key] = {
                    "mean_seq_len": round(mean_T, 1),
                    "mean_steps": round(mean_st, 2),
                    "tflops_per_ex": round(tflops, 2),
                }
                print(f"{key:<26} | mean_T={mean_T:6.1f} | steps={mean_st:5.1f} | TFLOPs/ex={tflops:7.2f}")

    # iLLaDA Variant 1 (empirical per-FE priors)
    tok = toks["illada"]
    cfg = CFGS["illada"]
    train_examples = load_examples(str(ROOT / "data/fsp/os_train.pkl"))
    priors = compute_fe_priors(train_examples, tok)
    for key_out, min_freq in [("illada_prior_all_s8", 0.0), ("illada_prior_prune50_s8", 0.5)]:
        seq_lens, steps_list = [], []
        for ex in examples:
            gold = {fe.name: fe.text for fe in ex.fes}
            keys = select_keys("all", gold, provider.fe_names(ex.frame, core_only=False))
            if min_freq > 0.0:
                keys = [k for k in keys if priors.freq_for(ex.frame, k) >= min_freq]
            bmap = {k: priors.budget_for(ex.frame, k) for k in keys}
            plan = build_mask_plan(tok, gold, keys, bmap, ex.text, mode="quote")
            if plan.total_masks == 0:
                seq_lens.append(0)
                steps_list.append(0)
                continue
            prompt = PROMPT_TEMPLATE.format(
                frame_info=provider.description(ex.frame),
                input_sentence=ex.highlighted(),
            )
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": plan.skeleton}],
                add_generation_prompt=False,
                tokenize=False,
            )
            seq_lens.append(len(tok(rendered, add_special_tokens=False)["input_ids"]))
            steps_list.append(8)
        nz = [T for T in seq_lens if T > 0]
        mean_T = sum(nz) / max(1, len(nz))
        mean_st = sum(steps_list) / len(examples)
        tflops = sum(st * fwd_flops(cfg, T) for T, st in zip(seq_lens, steps_list) if st > 0) / len(examples) / 1e12
        out[key_out] = {
            "mean_seq_len": round(mean_T, 1),
            "mean_steps": round(mean_st, 2),
            "tflops_per_ex": round(tflops, 2),
        }
        print(f"{key_out:<26} | mean_T={mean_T:6.1f} | steps={mean_st:5.1f} | TFLOPs/ex={tflops:7.2f}")

    # Unquoted (whitespace) mode on iLLaDA
    for setting, budget, scheds in [
        (
            "ws_b10",
            "10",
            [
                ("ws_tps1", lambda m: max(1, m)),
                ("ws_tps4", lambda m: max(1, math.ceil(m / 4))),
                ("ws_b10_s8", lambda m: 8),
                ("ws_tpsall", lambda m: 1),
            ],
        ),
        ("ws_b20", "20", [("ws_b20_s8", lambda m: 8)]),
    ]:
        seq_lens, masks = [], []
        for ex in examples:
            gold = {fe.name: fe.text for fe in ex.fes}
            keys = select_keys("all", gold, provider.fe_names(ex.frame, core_only=False))
            prompt = PROMPT_TEMPLATE.format(
                frame_info=provider.description(ex.frame),
                input_sentence=ex.highlighted(),
            )
            plan = build_mask_plan(tok, gold, keys, budget, ex.text, mode="whitespace")
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": plan.skeleton}],
                add_generation_prompt=False,
                tokenize=False,
            )
            seq_lens.append(len(tok(rendered, add_special_tokens=False)["input_ids"]))
            masks.append(plan.total_masks)
        mean_T = sum(seq_lens) / len(seq_lens)
        for sname, sfn in scheds:
            tflops = sum(sfn(m) * fwd_flops(cfg, T) for T, m in zip(seq_lens, masks)) / len(examples) / 1e12
            mean_st = sum(sfn(m) for m in masks) / len(examples)
            key = f"illada_{sname}"
            out[key] = {
                "mean_seq_len": round(mean_T, 1),
                "mean_steps": round(mean_st, 2),
                "tflops_per_ex": round(tflops, 2),
            }
            print(f"{key:<26} | mean_T={mean_T:6.1f} | steps={mean_st:5.1f} | TFLOPs/ex={tflops:7.2f}")

    # Matched KV-cached Qwen2.5-7B-Instruct AR (JSON-Complete)
    qcfg = CFGS["qwen25_7b"]
    for k, rel in [
        ("ar_qwen_zs", "outputs/ar_qwen25_7b/zs_jc.jsonl"),
        ("ar_qwen_s42", "outputs/ar_qwen25_7b/jc_s42.jsonl"),
        ("ar_qwen_s43", "outputs/ar_qwen25_7b/jc_s43.jsonl"),
        ("ar_qwen_s44", "outputs/ar_qwen25_7b/jc_s44.jsonl"),
    ]:
        p = ROOT / rel
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            f.readline()
            rows = [json.loads(l) for l in f]
        tflops = sum(ar_kv_flops(qcfg, r["prompt_tokens"], r["gen_tokens"]) for r in rows) / len(rows) / 1e12
        mean_p = sum(r["prompt_tokens"] for r in rows) / len(rows)
        mean_g = sum(r["gen_tokens"] for r in rows) / len(rows)
        out[k] = {
            "mean_prompt_tokens": round(mean_p, 1),
            "mean_gen_tokens": round(mean_g, 1),
            "mean_steps": round(1 + mean_g, 2),
            "tflops_per_ex": round(tflops, 2),
        }
        print(f"{k:<26} | mean_P={mean_p:6.1f} G={mean_g:5.1f} | steps={1+mean_g:5.1f} | TFLOPs/ex={tflops:7.2f}")

    ar_seeds = [out[f"ar_qwen_{s}"] for s in ["s42", "s43", "s44"] if f"ar_qwen_{s}" in out]
    if ar_seeds:
        out["ar_qwen_jc"] = {
            "mean_prompt_tokens": round(sum(x["mean_prompt_tokens"] for x in ar_seeds) / len(ar_seeds), 1),
            "mean_gen_tokens": round(sum(x["mean_gen_tokens"] for x in ar_seeds) / len(ar_seeds), 1),
            "mean_steps": round(sum(x["mean_steps"] for x in ar_seeds) / len(ar_seeds), 2),
            "tflops_per_ex": round(sum(x["tflops_per_ex"] for x in ar_seeds) / len(ar_seeds), 2),
        }
        print(
            f"{'ar_qwen_jc (3-seed)':<26} | mean_G={out['ar_qwen_jc']['mean_gen_tokens']:5.1f} "
            f"| steps={out['ar_qwen_jc']['mean_steps']:5.1f} | TFLOPs/ex={out['ar_qwen_jc']['tflops_per_ex']:7.2f}"
        )

    # DreamOn conservative analytical lower-bound FLOPs across ZS + all 3 FT seeds
    tok = toks["dreamon"]
    cfg = CFGS["dreamon"]
    enc = lambda s: tok.encode(s, add_special_tokens=False)

    def _dreamon_flops(rel_path: str, key_set: str) -> dict:
        with (ROOT / rel_path).open(encoding="utf-8") as f:
            f.readline()
            rows = [json.loads(l) for l in f]
        tot_flops = 0.0
        tot_steps = 0
        tot_T = 0
        n_slots = 0
        for ex, row in zip(examples, rows):
            gold = {fe.name: fe.text for fe in ex.fes}
            keys = select_keys(
                key_set,
                gold,
                None if key_set == "gold" else provider.fe_names(ex.frame, core_only=False),
            )
            prompt = PROMPT_TEMPLATE.format(
                frame_info=provider.description(ex.frame),
                input_sentence=ex.highlighted(),
            )
            header = (
                tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                if tok.chat_template
                else prompt + "\n"
            )
            pred = row["pred"]
            filled = {}
            for i, k in enumerate(keys):
                done = ", ".join(f'{json.dumps(kk)}: "{filled[kk]}"' for kk in keys[:i] if kk in filled)
                prefix_text = f'{header}```json\n{{{done}{", " if done else ""}{json.dumps(k)}: "'
                suffix_text = '"}\n```'
                T_slot = (1 + len(enc(prefix_text))) + 2 + (len(enc(suffix_text)) + 1) + 32
                val = pred.get(k, "")
                k_toks = len(enc(val)) if val else 0
                slot_steps = max(2, 2 * k_toks - 2)
                tot_steps += slot_steps
                tot_flops += slot_steps * fwd_flops(cfg, T_slot)
                tot_T += T_slot
                n_slots += 1
                if val:
                    filled[k] = val
        return {
            "mean_seq_len": round(tot_T / max(1, n_slots), 1),
            "mean_steps": round(tot_steps / len(examples), 2),
            "tflops_per_ex": round(tot_flops / len(examples) / 1e12, 2),
        }

    for k, rel, ks in [
        ("zs_dreamon_gold", "outputs/zs_dreamon/gold.jsonl", "gold"),
        ("zs_dreamon_all", "outputs/zs_dreamon/all.jsonl", "all"),
        ("ft_dreamon_s42_gold", "outputs/ft_dreamon/gold.jsonl", "gold"),
        ("ft_dreamon_s43_gold", "outputs/ft_dreamon_s43/gold.jsonl", "gold"),
        ("ft_dreamon_s44_gold", "outputs/ft_dreamon_s44/gold.jsonl", "gold"),
        ("ft_dreamon_s42_all", "outputs/ft_dreamon/all.jsonl", "all"),
        ("ft_dreamon_s43_all", "outputs/ft_dreamon_s43/all.jsonl", "all"),
        ("ft_dreamon_s44_all", "outputs/ft_dreamon_s44/all.jsonl", "all"),
    ]:
        out[k] = _dreamon_flops(rel, ks)
        print(
            f"{k:<26} | mean_T={out[k]['mean_seq_len']:6.1f} | steps={out[k]['mean_steps']:5.1f} "
            f"| TFLOPs/ex={out[k]['tflops_per_ex']:7.2f}"
        )

    for reg in ["gold", "all"]:
        seeds = [out[f"ft_dreamon_{s}_{reg}"] for s in ["s42", "s43", "s44"]]
        out[f"ft_dreamon_{reg}"] = {
            "mean_seq_len": round(sum(x["mean_seq_len"] for x in seeds) / 3, 1),
            "mean_steps": round(sum(x["mean_steps"] for x in seeds) / 3, 2),
            "tflops_per_ex": round(sum(x["tflops_per_ex"] for x in seeds) / 3, 2),
        }
        print(
            f"ft_dreamon_{reg:<15} | 3-seed mean steps={out[f'ft_dreamon_{reg}']['mean_steps']:5.1f} "
            f"| TFLOPs/ex={out[f'ft_dreamon_{reg}']['tflops_per_ex']:7.2f}"
        )

    out_path = ROOT / "outputs" / "flops_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
