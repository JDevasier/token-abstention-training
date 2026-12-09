"""Comprehensive statistical analysis across all zero-shot, multi-seed TAT (<|null|>),
supervised <[EOS]> control, Unquoted SFT, Full-Seq SFT, DreamOn-FT, matched Qwen2.5-7B AR,
copy-constrained, best-effort parser, and full os_test (n=6,223) runs.

Computes:
  1. Per-run Exact/Partial P/R/F1 + 95% sentence-clustered bootstrap CIs (B=10,000 over
     unique sentences; 397 sentences on the 500-example split).
  2. Best-effort post-hoc parser evaluation for zero-shot runs (separating schema/quote bleed
     on Gold N=10 from genuine absent-slot abstention failure on All FEs N=10).
  3. Cross-seed aggregates (mean, sample std ddof=1) over seeds {42, 43, 44} for every
     (model, recipe, decoding) cell, including role-level metrics (absent-FE FPR, present-FE
     recall, conditional exact match | present).
  4. Two-sided sentence-clustered paired bootstrap tests (B=10,000), both single-seed and
     3-seed mean-delta, PLUS paired difference-in-differences (DiD) bootstrap CIs for the
     alignment x parallelism interaction (delta_1step - delta_1tok/step).
  5. Mutually exclusive error taxonomy + length-stratified recall (1-3w, 4-10w, 11+w).

Writes `outputs/analysis_summary.json`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import load_examples, subsample
from span_diffusion.framenet import FrameInfoProvider

NULL_LITERALS = {
    "", "none", "null", "n/a", "na", "nil", "empty", "missing", "absent", "-", "--",
}
_CUT_RE = re.compile(r'["{}\n`]')


def load_run(path: str | Path, clean_null: bool = True):
    p = Path(path)
    with p.open(encoding="utf-8") as f:
        summary = json.loads(f.readline())["__summary__"]
        rows = [json.loads(line) for line in f]
    if clean_null:
        for r in rows:
            r["pred"] = {k: v for k, v in r["pred"].items() if "<|null|>" not in v}
    return summary, rows


def best_effort_clean_rows(rows: list[dict]) -> list[dict]:
    """Post-hoc best-effort parser: truncate each slot value at the first quote/brace/newline/backtick
    and discard empty or null-like literal strings (None, null, N/A, etc.)."""
    cleaned = []
    for r in rows:
        new_pred = {}
        for k, v in r["pred"].items():
            s = _CUT_RE.split(v, maxsplit=1)[0].strip()
            s_norm = s.lower().strip(" ,;.:")
            if s_norm in NULL_LITERALS:
                continue
            new_pred[k] = s
        cleaned.append({**r, "pred": new_pred})
    return cleaned


def _per_example_counts(rows):
    """Return per-example arrays (ex_tp, ex_fp, ex_fn, pa_tp, pa_fp, pa_fn)."""
    n = len(rows)
    out = np.zeros((n, 6), dtype=np.float64)
    for i, r in enumerate(rows):
        res = ev.score([r["pred"]], [r["gold"]])
        out[i, 0] = res.exact["tp"]
        out[i, 1] = res.exact["fp"]
        out[i, 2] = res.exact["fn"]
        out[i, 3] = res.partial["tp"]
        out[i, 4] = res.partial["fp"]
        out[i, 5] = res.partial["fn"]
    return out


def _cluster_counts(rows, sent_by_idx: dict[int, str] | None):
    """Aggregate per-example counts into per-sentence cluster rows so resampling
    sentence clusters with replacement is exact and fast."""
    ex_counts = _per_example_counts(rows)
    if sent_by_idx is None:
        return ex_counts, len(rows)
    cluster_map: dict[str, int] = {}
    cluster_rows = []
    for i, r in enumerate(rows):
        key = sent_by_idx.get(r["idx"], f"__idx_{r['idx']}")
        cid = cluster_map.get(key)
        if cid is None:
            cid = len(cluster_rows)
            cluster_map[key] = cid
            cluster_rows.append(np.zeros(6, dtype=np.float64))
        cluster_rows[cid] += ex_counts[i]
    return np.stack(cluster_rows, axis=0), len(cluster_rows)


def _aligned_cluster_counts(rows_list: list[list[dict]], sent_by_idx: dict[int, str]):
    """Align multiple runs on common example IDs and aggregate into matched sentence clusters."""
    common = sorted(
        set.intersection(*[{r["idx"] for r in rows} for rows in rows_list])
    )
    cluster_order: list[str] = []
    cluster_map: dict[str, int] = {}
    idx_to_cid: list[int] = []
    for ex_id in common:
        s = sent_by_idx.get(ex_id, f"__idx_{ex_id}")
        cid = cluster_map.get(s)
        if cid is None:
            cid = len(cluster_order)
            cluster_map[s] = cid
            cluster_order.append(s)
        idx_to_cid.append(cid)
    n_clusters = len(cluster_order)
    cid_arr = np.array(idx_to_cid, dtype=np.int64)

    out_arrays = []
    for rows in rows_list:
        by_id = {r["idx"]: r for r in rows}
        ex_c = _per_example_counts([by_id[i] for i in common])
        cl_c = np.zeros((n_clusters, 6), dtype=np.float64)
        np.add.at(cl_c, cid_arr, ex_c)
        out_arrays.append(cl_c)
    return out_arrays, len(common), n_clusters


def _f1_from_counts(tp, fp, fn):
    p = np.where(tp + fp > 0, tp / np.maximum(1, tp + fp), 0.0)
    r = np.where(tp + fn > 0, tp / np.maximum(1, tp + fn), 0.0)
    return np.where(p + r > 0, 2 * p * r / np.maximum(1e-12, p + r), 0.0)


def bootstrap_ci(rows, sent_by_idx: dict[int, str] | None = None, n_boot: int = 10000, seed: int = 0) -> dict:
    cl_counts, n_clusters = _cluster_counts(rows, sent_by_idx)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot = cl_counts[idx].sum(axis=1)

    tot = cl_counts.sum(axis=0)
    ex_f1 = float(_f1_from_counts(tot[0], tot[1], tot[2]))
    pa_f1 = float(_f1_from_counts(tot[3], tot[4], tot[5]))
    ex_p = float(tot[0] / max(1, tot[0] + tot[1]))
    ex_r = float(tot[0] / max(1, tot[0] + tot[2]))
    pa_p = float(tot[3] / max(1, tot[3] + tot[4]))
    pa_r = float(tot[3] / max(1, tot[3] + tot[5]))

    ex_boot = _f1_from_counts(boot[:, 0], boot[:, 1], boot[:, 2])
    pa_boot = _f1_from_counts(boot[:, 3], boot[:, 4], boot[:, 5])
    return {
        "n": len(rows),
        "n_sentences": n_clusters,
        "exact_p": ex_p,
        "exact_r": ex_r,
        "exact_f1": ex_f1,
        "exact_ci95": [float(np.percentile(ex_boot, 2.5)), float(np.percentile(ex_boot, 97.5))],
        "partial_p": pa_p,
        "partial_r": pa_r,
        "partial_f1": pa_f1,
        "partial_ci95": [float(np.percentile(pa_boot, 2.5)), float(np.percentile(pa_boot, 97.5))],
    }


def paired_bootstrap_test(rows_a, rows_b, sent_by_idx: dict[int, str], n_boot: int = 10000, seed: int = 0) -> dict:
    """Two-sided sentence-clustered paired bootstrap test (B vs A: delta = F1(B) - F1(A))."""
    (ca, cb), n_paired, n_clusters = _aligned_cluster_counts([rows_a, rows_b], sent_by_idx)

    ta, tb = ca.sum(axis=0), cb.sum(axis=0)
    obs_ex = float(_f1_from_counts(tb[0], tb[1], tb[2]) - _f1_from_counts(ta[0], ta[1], ta[2]))
    obs_pa = float(_f1_from_counts(tb[3], tb[4], tb[5]) - _f1_from_counts(ta[3], ta[4], ta[5]))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    ba = ca[idx].sum(axis=1)
    bb = cb[idx].sum(axis=1)
    d_ex = _f1_from_counts(bb[:, 0], bb[:, 1], bb[:, 2]) - _f1_from_counts(ba[:, 0], ba[:, 1], ba[:, 2])
    d_pa = _f1_from_counts(bb[:, 3], bb[:, 4], bb[:, 5]) - _f1_from_counts(ba[:, 3], ba[:, 4], ba[:, 5])

    p_ex = float(min(1.0, 2.0 * min((d_ex <= 0).mean(), (d_ex >= 0).mean())))
    p_pa = float(min(1.0, 2.0 * min((d_pa <= 0).mean(), (d_pa >= 0).mean())))
    return {
        "n_paired": n_paired,
        "n_sentences": n_clusters,
        "delta_exact_f1": obs_ex,
        "delta_exact_ci95": [float(np.percentile(d_ex, 2.5)), float(np.percentile(d_ex, 97.5))],
        "p_exact": p_ex,
        "delta_partial_f1": obs_pa,
        "delta_partial_ci95": [float(np.percentile(d_pa, 2.5)), float(np.percentile(d_pa, 97.5))],
        "p_partial": p_pa,
    }


def paired_multiseed_bootstrap(list_a, list_b, sent_by_idx: dict[int, str], n_boot: int = 10000, seed: int = 0) -> dict:
    """Sentence-clustered paired bootstrap across K seeds: resamples unique sentences jointly
    across all K seeds and tests whether the mean-across-seeds delta (B - A) differs from zero."""
    assert len(list_a) == len(list_b) and len(list_a) > 0
    K = len(list_a)
    arrs, n_paired, n_clusters = _aligned_cluster_counts(list_a + list_b, sent_by_idx)
    ca_list, cb_list = arrs[:K], arrs[K:]

    per_seed_d_ex, per_seed_d_pa = [], []
    for ca, cb in zip(ca_list, cb_list):
        ta, tb = ca.sum(axis=0), cb.sum(axis=0)
        per_seed_d_ex.append(float(_f1_from_counts(tb[0], tb[1], tb[2]) - _f1_from_counts(ta[0], ta[1], ta[2])))
        per_seed_d_pa.append(float(_f1_from_counts(tb[3], tb[4], tb[5]) - _f1_from_counts(ta[3], ta[4], ta[5])))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    d_ex = np.zeros(n_boot, dtype=np.float64)
    d_pa = np.zeros(n_boot, dtype=np.float64)
    for ca, cb in zip(ca_list, cb_list):
        ba = ca[idx].sum(axis=1)
        bb = cb[idx].sum(axis=1)
        d_ex += _f1_from_counts(bb[:, 0], bb[:, 1], bb[:, 2]) - _f1_from_counts(ba[:, 0], ba[:, 1], ba[:, 2])
        d_pa += _f1_from_counts(bb[:, 3], bb[:, 4], bb[:, 5]) - _f1_from_counts(ba[:, 3], ba[:, 4], ba[:, 5])
    d_ex /= K
    d_pa /= K

    p_ex = float(min(1.0, 2.0 * min((d_ex <= 0).mean(), (d_ex >= 0).mean())))
    p_pa = float(min(1.0, 2.0 * min((d_pa <= 0).mean(), (d_pa >= 0).mean())))
    return {
        "n_paired": n_paired,
        "n_sentences": n_clusters,
        "n_seeds": K,
        "per_seed_delta_exact": per_seed_d_ex,
        "mean_delta_exact_f1": float(np.mean(per_seed_d_ex)),
        "delta_exact_ci95": [float(np.percentile(d_ex, 2.5)), float(np.percentile(d_ex, 97.5))],
        "p_exact": p_ex,
        "per_seed_delta_partial": per_seed_d_pa,
        "mean_delta_partial_f1": float(np.mean(per_seed_d_pa)),
        "delta_partial_ci95": [float(np.percentile(d_pa, 2.5)), float(np.percentile(d_pa, 97.5))],
        "p_partial": p_pa,
    }


def paired_multiseed_did_bootstrap(
    list_a_lo, list_b_lo, list_a_hi, list_b_hi,
    sent_by_idx: dict[int, str], n_boot: int = 10000, seed: int = 0,
) -> dict:
    """Sentence-clustered paired difference-in-differences bootstrap across K seeds:
    DiD = mean_k [ (F1(b_hi) - F1(a_hi)) - (F1(b_lo) - F1(a_lo)) ]."""
    K = len(list_a_lo)
    assert len(list_b_lo) == K and len(list_a_hi) == K and len(list_b_hi) == K
    arrs, n_paired, n_clusters = _aligned_cluster_counts(
        list_a_lo + list_b_lo + list_a_hi + list_b_hi, sent_by_idx
    )
    alo, blo, ahi, bhi = arrs[0:K], arrs[K:2 * K], arrs[2 * K:3 * K], arrs[3 * K:4 * K]

    per_seed_did_ex, per_seed_did_pa = [], []
    for c_al, c_bl, c_ah, c_bh in zip(alo, blo, ahi, bhi):
        t_al, t_bl, t_ah, t_bh = c_al.sum(0), c_bl.sum(0), c_ah.sum(0), c_bh.sum(0)
        d_hi_ex = _f1_from_counts(t_bh[0], t_bh[1], t_bh[2]) - _f1_from_counts(t_ah[0], t_ah[1], t_ah[2])
        d_lo_ex = _f1_from_counts(t_bl[0], t_bl[1], t_bl[2]) - _f1_from_counts(t_al[0], t_al[1], t_al[2])
        d_hi_pa = _f1_from_counts(t_bh[3], t_bh[4], t_bh[5]) - _f1_from_counts(t_ah[3], t_ah[4], t_ah[5])
        d_lo_pa = _f1_from_counts(t_bl[3], t_bl[4], t_bl[5]) - _f1_from_counts(t_al[3], t_al[4], t_al[5])
        per_seed_did_ex.append(float(d_hi_ex - d_lo_ex))
        per_seed_did_pa.append(float(d_hi_pa - d_lo_pa))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    did_ex = np.zeros(n_boot, dtype=np.float64)
    did_pa = np.zeros(n_boot, dtype=np.float64)
    for c_al, c_bl, c_ah, c_bh in zip(alo, blo, ahi, bhi):
        b_al, b_bl = c_al[idx].sum(1), c_bl[idx].sum(1)
        b_ah, b_bh = c_ah[idx].sum(1), c_bh[idx].sum(1)
        d_hi_ex = _f1_from_counts(b_bh[:, 0], b_bh[:, 1], b_bh[:, 2]) - _f1_from_counts(b_ah[:, 0], b_ah[:, 1], b_ah[:, 2])
        d_lo_ex = _f1_from_counts(b_bl[:, 0], b_bl[:, 1], b_bl[:, 2]) - _f1_from_counts(b_al[:, 0], b_al[:, 1], b_al[:, 2])
        d_hi_pa = _f1_from_counts(b_bh[:, 3], b_bh[:, 4], b_bh[:, 5]) - _f1_from_counts(b_ah[:, 3], b_ah[:, 4], b_ah[:, 5])
        d_lo_pa = _f1_from_counts(b_bl[:, 3], b_bl[:, 4], b_bl[:, 5]) - _f1_from_counts(b_al[:, 3], b_al[:, 4], b_al[:, 5])
        did_ex += (d_hi_ex - d_lo_ex)
        did_pa += (d_hi_pa - d_lo_pa)
    did_ex /= K
    did_pa /= K

    p_ex = float(min(1.0, 2.0 * min((did_ex <= 0).mean(), (did_ex >= 0).mean())))
    p_pa = float(min(1.0, 2.0 * min((did_pa <= 0).mean(), (did_pa >= 0).mean())))
    return {
        "n_paired": n_paired,
        "n_sentences": n_clusters,
        "n_seeds": K,
        "per_seed_did_exact": per_seed_did_ex,
        "mean_did_exact_f1": float(np.mean(per_seed_did_ex)),
        "did_exact_ci95": [float(np.percentile(did_ex, 2.5)), float(np.percentile(did_ex, 97.5))],
        "p_exact": p_ex,
        "per_seed_did_partial": per_seed_did_pa,
        "mean_did_partial_f1": float(np.mean(per_seed_did_pa)),
        "did_partial_ci95": [float(np.percentile(did_pa, 2.5)), float(np.percentile(did_pa, 97.5))],
        "p_partial": p_pa,
    }


def error_taxonomy(rows, inv_size_by_idx: dict[int, int] | None = None) -> dict:
    """Decompose all gold and predicted FE slots into mutually exclusive error buckets
    plus role-level abstention / conditional-extraction metrics."""
    exact_tp = 0
    boundary_trunc = 0
    boundary_over = 0
    boundary_shift = 0
    wrong_span = 0
    missed_fe = 0
    spurious_fe = 0
    total_absent = 0

    by_len = {"short_1_3": [0, 0, 0], "mid_4_10": [0, 0, 0], "long_11p": [0, 0, 0]}

    for r in rows:
        gold, pred = r["gold"], r["pred"]
        if inv_size_by_idx is not None and r["idx"] in inv_size_by_idx:
            total_absent += max(0, inv_size_by_idx[r["idx"]] - len(gold))
        for k, g in gold.items():
            gw = ev._norm(g).split()
            bkt = "short_1_3" if len(gw) <= 3 else ("mid_4_10" if len(gw) <= 10 else "long_11p")
            by_len[bkt][2] += 1
            if k not in pred:
                missed_fe += 1
                continue
            p = pred[k]
            if ev._norm(p) == ev._norm(g):
                exact_tp += 1
                by_len[bkt][0] += 1
                by_len[bkt][1] += 1
            elif ev._toks(p) & ev._toks(g):
                by_len[bkt][1] += 1
                gs, ps = ev._toks(g), ev._toks(p)
                if ps < gs:
                    boundary_trunc += 1
                elif gs < ps:
                    boundary_over += 1
                else:
                    boundary_shift += 1
            else:
                wrong_span += 1
        for k in pred:
            if k not in gold:
                spurious_fe += 1

    total_gold = exact_tp + boundary_trunc + boundary_over + boundary_shift + wrong_span + missed_fe
    detected_gold = total_gold - missed_fe
    return {
        "total_gold": total_gold,
        "total_absent": total_absent,
        "exact_tp": exact_tp,
        "boundary_trunc": boundary_trunc,
        "boundary_over": boundary_over,
        "boundary_shift": boundary_shift,
        "wrong_span": wrong_span,
        "missed_fe": missed_fe,
        "spurious_fe": spurious_fe,
        "present_fe_recall": detected_gold / max(1, total_gold),
        "cond_exact_given_present": exact_tp / max(1, detected_gold),
        "absent_fe_fpr": spurious_fe / max(1, total_absent) if total_absent else None,
        "recall_by_word_len": {
            k: {
                "n": v[2],
                "exact_recall": v[0] / max(1, v[2]),
                "partial_recall": v[1] / max(1, v[2]),
            }
            for k, v in by_len.items()
        },
    }


def _seed_agg(keys: list[str], stats: dict, role_by_key: dict | None = None) -> dict:
    ex = [stats[k]["exact_f1"] for k in keys]
    pa = [stats[k]["partial_f1"] for k in keys]
    ms = [stats[k]["ms_per_ex"] for k in keys]
    sat = [stats[k]["saturated_rate"] for k in keys if stats[k]["saturated_rate"] is not None]
    inr = [stats[k]["interior_null_rate"] for k in keys if stats[k]["interior_null_rate"] is not None]
    out = {
        "seeds": keys,
        "n_seeds": len(keys),
        "exact_f1_values": ex,
        "exact_f1_mean": float(np.mean(ex)),
        "exact_f1_std": float(np.std(ex, ddof=1)) if len(ex) > 1 else 0.0,
        "partial_f1_values": pa,
        "partial_f1_mean": float(np.mean(pa)),
        "partial_f1_std": float(np.std(pa, ddof=1)) if len(pa) > 1 else 0.0,
        "ms_per_ex_mean": float(np.mean(ms)),
        "saturated_rate_mean": float(np.mean(sat)) if sat else None,
        "interior_null_rate_mean": float(np.mean(inr)) if inr else None,
    }
    if role_by_key is not None and all(k in role_by_key for k in keys):
        fprs = [role_by_key[k]["absent_fe_fpr"] for k in keys if role_by_key[k]["absent_fe_fpr"] is not None]
        precs = [role_by_key[k]["present_fe_recall"] for k in keys]
        conds = [role_by_key[k]["cond_exact_given_present"] for k in keys]
        out["absent_fe_fpr_mean"] = float(np.mean(fprs)) if fprs else None
        out["present_fe_recall_mean"] = float(np.mean(precs))
        out["cond_exact_given_present_mean"] = float(np.mean(conds))
    return out


def main():
    # Sentence & FE-inventory maps keyed by original os_test index (ex.idx in 0..6222),
    # which matches row["idx"] in both n=500 subsampled and n=6,223 full JSONLs.
    full_test = load_examples(str(ROOT / "data/fsp/os_test.pkl"))
    sub500 = subsample(full_test, 500, 0)
    provider = FrameInfoProvider(None)

    sent_by_idx = {ex.idx: ex.text for ex in full_test}
    inv_by_idx = {ex.idx: len(provider.fe_names(ex.frame, core_only=False)) for ex in full_test}
    sub500_sents = len({ex.text for ex in sub500})
    sub500_absent = sum(len(provider.fe_names(ex.frame, core_only=False)) - len(ex.fes) for ex in sub500)

    print(
        f"Loaded os_test: n=500 spans {sub500_sents} unique sentences ({sub500_absent} absent slots); "
        f"full n={len(full_test)} spans {len(set(sent_by_idx.values()))} unique sentences."
    )

    runs_spec = {
        # Zero-shot (n=500)
        "zs_illada_gold": "outputs/zs_illada/gold_oracle.jsonl",
        "zs_illada_gold_b10": "outputs/zs_illada/gold_b10_pad.jsonl",
        "zs_illada_gold_b10_copy": "outputs/zs_illada/gold_b10_pad_constrained.jsonl",
        "zs_illada_gold_b10_span_joint": "outputs/zs_illada/gold_b10_span_joint.jsonl",
        "zs_illada_gold_b10_span_meantok": "outputs/zs_illada/gold_b10_span_meantok.jsonl",
        "zs_illada_all_b10": "outputs/zs_illada/all_b10_pad.jsonl",
        "zs_illada_all_b10_copy": "outputs/zs_illada/all_b10_pad_constrained.jsonl",
        "zs_illada_all_b10_span_joint": "outputs/zs_illada/all_b10_span_joint.jsonl",
        "zs_illada_prior_all": "outputs/zs_illada_baselines/prior_all_pad.jsonl",
        "zs_illada_prior_all_copy": "outputs/zs_illada_baselines/prior_all_pad_constrained.jsonl",
        "zs_illada_prior_prune50": "outputs/zs_illada_baselines/prior_prune50_pad.jsonl",
        "zs_illada_prior_prune50_copy": "outputs/zs_illada_baselines/prior_prune50_pad_constrained.jsonl",
        "zs_illada_ws_b10": "outputs/zs_illada_baselines/ws_all_b10.jsonl",
        "zs_illada_ws_b10_copy": "outputs/zs_illada_baselines/ws_all_b10_constrained.jsonl",
        "zs_llada_gold": "outputs/zs_llada/gold_oracle.jsonl",
        "zs_llada_gold_b10": "outputs/zs_llada/gold_b10_pad.jsonl",
        "zs_llada_gold_b10_copy": "outputs/zs_llada/gold_b10_pad_constrained.jsonl",
        "zs_llada_all_b10": "outputs/zs_llada/all_b10_pad.jsonl",
        "zs_llada_all_b10_copy": "outputs/zs_llada/all_b10_pad_constrained.jsonl",
        "zs_dreamon_gold": "outputs/zs_dreamon/gold.jsonl",
        "zs_dreamon_all": "outputs/zs_dreamon/all.jsonl",
        # Matched Qwen2.5-7B-Instruct AR (JSON-Complete, exact 500 IDs)
        "ar_qwen_zs": "outputs/ar_qwen25_7b/zs_jc.jsonl",
        "ar_qwen_s42": "outputs/ar_qwen25_7b/jc_s42.jsonl",
        "ar_qwen_s43": "outputs/ar_qwen25_7b/jc_s43.jsonl",
        "ar_qwen_s44": "outputs/ar_qwen25_7b/jc_s44.jsonl",
        # DreamOn FT (3 seeds, n=500)
        "ft_dreamon_s42_gold": "outputs/ft_dreamon/gold.jsonl",
        "ft_dreamon_s42_all": "outputs/ft_dreamon/all.jsonl",
        "ft_dreamon_s43_gold": "outputs/ft_dreamon_s43/gold.jsonl",
        "ft_dreamon_s43_all": "outputs/ft_dreamon_s43/all.jsonl",
        "ft_dreamon_s44_gold": "outputs/ft_dreamon_s44/gold.jsonl",
        "ft_dreamon_s44_all": "outputs/ft_dreamon_s44/all.jsonl",
        # Fixed copy-constrained FT evals (seed 42)
        "ft_illada_int25_b10_s8_copy": "outputs/ft_illada_null_int25/all_b10_constrained.jsonl",
        "ft_illada_int25_b20_s8_copy": "outputs/ft_illada_null_int25/all_b20_constrained.jsonl",
        "ft_illada_int25_tpsall_copy": "outputs/ft_illada_null_int25/tps_b10_constrained/tps_all.jsonl",
        "ft_llada_int25_b10_s8_copy": "outputs/ft_llada_null_int25/all_b10_constrained.jsonl",
        "ft_llada_int25_b20_s8_copy": "outputs/ft_llada_null_int25/all_b20_constrained.jsonl",
        "ft_llada_int25_tpsall_copy": "outputs/ft_llada_null_int25/tps_b10_constrained/tps_all.jsonl",
        "ft_llada_trail_b10_s8_copy": "outputs/ft_llada_null_trail/all_b10_constrained.jsonl",
        "ft_llada_trail_b20_s8_copy": "outputs/ft_llada_null_trail/all_b20_constrained.jsonl",
        "ft_llada_trail_tpsall_copy": "outputs/ft_llada_null_trail/tps_b10_constrained/tps_all.jsonl",
        # Full os_test (n=6,223, seed 42)
        "ft_illada_trail_full_1step": "outputs/ft_illada_null_trail_s42/full_os_test/all_b10_1step.jsonl",
        "ft_illada_trail_full_1step_span": "outputs/ft_illada_null_trail_s42/full_os_test/all_b10_1step_span.jsonl",
        "ft_illada_trail_full_b20_1step_span": "outputs/ft_illada_null_trail_s42/full_os_test/all_b20_1step_span.jsonl",
        "ft_illada_trail_full_b10_s8": "outputs/ft_illada_null_trail_s42/full_os_test/all_b10_s8.jsonl",
        "ft_illada_trail_full_b20_s8": "outputs/ft_illada_null_trail_s42/full_os_test/all_b20_s8.jsonl",
    }

    families = {
        "ft_illada_int25": {
            "s42": "outputs/ft_illada_null_int25",
            "s43": "outputs/ft_illada_null_int25_s43",
            "s44": "outputs/ft_illada_null_int25_s44",
        },
        "ft_illada_trail": {
            "s42": "outputs/ft_illada_null_trail_s42",
            "s43": "outputs/ft_illada_null_trail_s43",
            "s44": "outputs/ft_illada_null_trail_s44",
        },
        "ft_illada_eos": {
            "s42": "outputs/ft_illada_eos_s42",
            "s43": "outputs/ft_illada_eos_s43",
            "s44": "outputs/ft_illada_eos_s44",
        },
        "ft_llada_int25": {
            "s42": "outputs/ft_llada_null_int25",
            "s43": "outputs/ft_llada_null_int25_s43",
            "s44": "outputs/ft_llada_null_int25_s44",
        },
        "ft_llada_trail": {
            "s42": "outputs/ft_llada_null_trail",
            "s43": "outputs/ft_llada_null_trail_s43",
            "s44": "outputs/ft_llada_null_trail_s44",
        },
        "ft_illada_unquoted": {
            "s42": "outputs/ft_illada_unquoted_s42",
            "s43": "outputs/ft_illada_unquoted_s43",
            "s44": "outputs/ft_illada_unquoted_s44",
        },
        "ft_illada_fullseq": {
            "s42": "outputs/ft_illada_fullseq_s42",
            "s43": "outputs/ft_illada_fullseq_s43",
            "s44": "outputs/ft_illada_fullseq_s44",
        },
    }
    regimes = {
        "b10_s8": "all_b10.jsonl",
        "b10_s8_span": "all_b10_span.jsonl",
        "b20_s8": "all_b20.jsonl",
        "b20_s8_span": "all_b20_span.jsonl",
        "tps1": "tps_b10/tps_1.jsonl",
        "tps4": "tps_b10/tps_4.jsonl",
        "tpsall": "tps_b10/tps_all.jsonl",
        "tpsall_span": "tps_b10/tps_all_span.jsonl",
        "b20_1step": "all_b20_1step.jsonl",
        "b20_1step_span": "all_b20_1step_span.jsonl",
        "b20_tps4": "tps_b20/tps_4.jsonl",
        "b20_tps1": "tps_b20/tps_1.jsonl",
        "b20_tps4_span": "tps_b20/tps_4_span.jsonl",
        "b20_tps1_span": "tps_b20/tps_1_span.jsonl",
    }
    for fam, seed_dirs in families.items():
        for sd, d in seed_dirs.items():
            for reg, rel in regimes.items():
                key = f"{fam}_{sd}_{reg}"
                runs_spec[key] = f"{d}/{rel}"
                if sd == "s42":
                    runs_spec[f"{fam}_{reg}"] = f"{d}/{rel}"

    loaded = {}
    stats = {}
    role_stats = {}
    for name, rel in runs_spec.items():
        p = ROOT / rel
        if not p.is_file():
            continue
        summ, rows = load_run(p, clean_null=True)
        loaded[name] = (summ, rows)
        ci = bootstrap_ci(rows, sent_by_idx=sent_by_idx)
        pad = summ.get("padding", {})
        tx = error_taxonomy(rows, inv_size_by_idx=inv_by_idx)
        role_stats[name] = {
            "present_fe_recall": tx["present_fe_recall"],
            "cond_exact_given_present": tx["cond_exact_given_present"],
            "absent_fe_fpr": tx["absent_fe_fpr"],
        }
        stats[name] = {
            **ci,
            "seconds": summ["seconds"],
            "ms_per_ex": round(1000.0 * summ["seconds"] / max(1, ci["n"]), 1),
            "mean_steps": summ.get("mean_steps"),
            "forward_passes": summ.get("forward_passes"),
            "saturated_rate": pad.get("saturated_rate"),
            "interior_null_rate": pad.get("content_after_pad_rate"),
            "mean_used_tokens": pad.get("mean_used_tokens"),
            "valid_json_rate": summ.get("valid_json_rate"),
            "strict_valid_json_rate": summ.get("strict_valid_json_rate"),
            "hallucinated_fe_rate": summ.get("hallucinated_fe_rate"),
            "present_fe_recall": tx["present_fe_recall"],
            "cond_exact_given_present": tx["cond_exact_given_present"],
            "absent_fe_fpr": tx["absent_fe_fpr"],
        }

    # --- Best-effort post-hoc parser evaluation for zero-shot runs ---
    best_effort = {}
    be_keys = [
        "zs_illada_gold_b10", "zs_illada_gold_b10_copy",
        "zs_llada_gold_b10", "zs_llada_gold_b10_copy",
        "zs_illada_all_b10", "zs_illada_all_b10_copy",
        "zs_llada_all_b10", "zs_llada_all_b10_copy",
        "zs_illada_prior_all", "zs_illada_prior_prune50",
        "zs_illada_ws_b10", "zs_illada_ws_b10_copy",
        "zs_dreamon_gold", "zs_dreamon_all",
    ]
    print("\n=== BEST-EFFORT POST-HOC PARSER (Zero-Shot Runs, sentence-clustered CI) ===")
    for k in be_keys:
        if k not in loaded:
            continue
        _, rows = loaded[k]
        be_rows = best_effort_clean_rows(rows)
        ci = bootstrap_ci(be_rows, sent_by_idx=sent_by_idx)
        tx = error_taxonomy(be_rows, inv_size_by_idx=inv_by_idx)
        best_effort[k] = {
            **ci,
            "present_fe_recall": tx["present_fe_recall"],
            "cond_exact_given_present": tx["cond_exact_given_present"],
            "absent_fe_fpr": tx["absent_fe_fpr"],
            "spurious_fe": tx["spurious_fe"],
        }
        fpr_s = f"{tx['absent_fe_fpr']*100:.1f}%" if tx["absent_fe_fpr"] is not None else "n/a"
        print(
            f"  {k:<26} | raw ex={stats[k]['exact_f1']:.3f} pa={stats[k]['partial_f1']:.3f} "
            f"-> BE ex={ci['exact_f1']:.3f} [{ci['exact_ci95'][0]:.3f},{ci['exact_ci95'][1]:.3f}] "
            f"pa={ci['partial_f1']:.3f} | FPR={fpr_s}"
        )

    # --- Cross-seed aggregates ---
    multiseed = {}
    print("\n=== MULTI-SEED SUMMARY (mean ± std across seeds 42, 43, 44) ===")
    for fam in [
        "ft_illada_trail", "ft_illada_eos", "ft_illada_int25",
        "ft_llada_trail", "ft_llada_int25",
        "ft_illada_unquoted", "ft_illada_fullseq",
    ]:
        print(f"\n[{fam}]")
        for reg in [
            "tps1", "tps4", "b10_s8", "b10_s8_span", "b20_s8", "b20_s8_span",
            "tpsall", "tpsall_span", "b20_1step", "b20_1step_span",
            "b20_tps4", "b20_tps1", "b20_tps4_span", "b20_tps1_span",
        ]:
            ks = [f"{fam}_{sd}_{reg}" for sd in ["s42", "s43", "s44"] if f"{fam}_{sd}_{reg}" in stats]
            if not ks:
                continue
            agg = _seed_agg(ks, stats, role_stats)
            multiseed[f"{fam}_{reg}"] = agg
            vals_str = ", ".join(f"{v:.3f}" for v in agg["exact_f1_values"])
            sat_str = f"{agg['saturated_rate_mean']:.3f}" if agg["saturated_rate_mean"] is not None else "n/a  "
            fpr_str = f"{agg['absent_fe_fpr_mean']*100:4.1f}%" if agg.get("absent_fe_fpr_mean") is not None else " n/a "
            print(
                f"  {reg:<7} | exF1={agg['exact_f1_mean']:.3f} ± {agg['exact_f1_std']:.3f} ({vals_str}) "
                f"| paF1={agg['partial_f1_mean']:.3f} ± {agg['partial_f1_std']:.3f} "
                f"| sat={sat_str} | FPR={fpr_str} presR={agg['present_fe_recall_mean']:.3f} condEx={agg['cond_exact_given_present_mean']:.3f} "
                f"| {agg['ms_per_ex_mean']:6.1f} ms/ex"
            )

    print("\n[ft_dreamon (n=500)]")
    for reg in ["gold", "all"]:
        ks = [f"ft_dreamon_{sd}_{reg}" for sd in ["s42", "s43", "s44"] if f"ft_dreamon_{sd}_{reg}" in stats]
        agg = _seed_agg(ks, stats, role_stats)
        multiseed[f"ft_dreamon_{reg}"] = agg
        vals_str = ", ".join(f"{v:.3f}" for v in agg["exact_f1_values"])
        print(
            f"  {reg:<7} | exF1={agg['exact_f1_mean']:.3f} ± {agg['exact_f1_std']:.3f} ({vals_str}) "
            f"| paF1={agg['partial_f1_mean']:.3f} ± {agg['partial_f1_std']:.3f} "
            f"| FPR={agg['absent_fe_fpr_mean']*100:4.1f}% presR={agg['present_fe_recall_mean']:.3f} condEx={agg['cond_exact_given_present_mean']:.3f} "
            f"| {agg['ms_per_ex_mean']:6.1f} ms/ex"
        )

    print("\n[ar_qwen25_7b (JSON-Complete, n=500)]")
    ar_ks = [f"ar_qwen_{sd}" for sd in ["s42", "s43", "s44"] if f"ar_qwen_{sd}" in stats]
    if ar_ks:
        agg = _seed_agg(ar_ks, stats, role_stats)
        multiseed["ar_qwen_jc"] = agg
        vals_str = ", ".join(f"{v:.3f}" for v in agg["exact_f1_values"])
        print(
            f"  jc_sft  | exF1={agg['exact_f1_mean']:.3f} ± {agg['exact_f1_std']:.3f} ({vals_str}) "
            f"| paF1={agg['partial_f1_mean']:.3f} ± {agg['partial_f1_std']:.3f} "
            f"| FPR={agg['absent_fe_fpr_mean']*100:4.1f}% presR={agg['present_fe_recall_mean']:.3f} condEx={agg['cond_exact_given_present_mean']:.3f} "
            f"| {agg['ms_per_ex_mean']:6.1f} ms/ex"
        )

    print("\n[full_os_test (n=6,223, TAT iLLaDA s42)]")
    for k in [
        "ft_illada_trail_full_1step",
        "ft_illada_trail_full_1step_span",
        "ft_illada_trail_full_b20_1step_span",
        "ft_illada_trail_full_b10_s8",
        "ft_illada_trail_full_b20_s8",
    ]:
        if k in stats:
            s = stats[k]
            print(
                f"  {k:<30} | exF1={s['exact_f1']:.3f} [{s['exact_ci95'][0]:.3f},{s['exact_ci95'][1]:.3f}] "
                f"| paF1={s['partial_f1']:.3f} | sat={s['saturated_rate']:.3f} "
                f"| FPR={s['absent_fe_fpr']*100:.1f}% presR={s['present_fe_recall']:.3f} condEx={s['cond_exact_given_present']:.3f} "
                f"| {s['ms_per_ex']:.1f} ms/ex"
            )

    # --- Single-seed sentence-clustered paired bootstrap tests ---
    pairs = [
        ("oracle_illada_vs_llada", "zs_llada_gold", "zs_illada_gold"),
        ("zs_illada_copy_gain", "zs_illada_all_b10", "zs_illada_all_b10_copy"),
        ("zs_llada_copy_gain", "zs_llada_all_b10", "zs_llada_all_b10_copy"),
        ("copy_illada_b10_s8", "ft_illada_int25_b10_s8", "ft_illada_int25_b10_s8_copy"),
        ("copy_illada_b20_s8", "ft_illada_int25_b20_s8", "ft_illada_int25_b20_s8_copy"),
        ("copy_illada_tpsall", "ft_illada_int25_tpsall", "ft_illada_int25_tpsall_copy"),
        ("copy_llada_trail_b10_s8", "ft_llada_trail_b10_s8", "ft_llada_trail_b10_s8_copy"),
        ("copy_llada_trail_tpsall", "ft_llada_trail_tpsall", "ft_llada_trail_tpsall_copy"),
    ]
    tests = {}
    print("\n=== SINGLE-SEED SENTENCE-CLUSTERED PAIRED BOOTSTRAP TESTS ===")
    for label, a, b in pairs:
        if a in loaded and b in loaded:
            res = paired_bootstrap_test(loaded[a][1], loaded[b][1], sent_by_idx)
            tests[label] = res
            print(
                f"  {label:<30} | dEx={res['delta_exact_f1']:+.3f} CI=[{res['delta_exact_ci95'][0]:+.3f},{res['delta_exact_ci95'][1]:+.3f}] (p={res['p_exact']:.4f}) "
                f"| dPa={res['delta_partial_f1']:+.3f} (p={res['p_partial']:.4f})"
            )

    # --- 3-seed sentence-clustered paired bootstrap tests ---
    ms_pairs = [
        # Alignment ablation (TAT strict trailing vs 25% interior)
        ("ms_illada_trail_vs_int25_tps1", "ft_illada_int25", "ft_illada_trail", "tps1"),
        ("ms_illada_trail_vs_int25_tps4", "ft_illada_int25", "ft_illada_trail", "tps4"),
        ("ms_illada_trail_vs_int25_b10_s8", "ft_illada_int25", "ft_illada_trail", "b10_s8"),
        ("ms_illada_trail_vs_int25_b20_s8", "ft_illada_int25", "ft_illada_trail", "b20_s8"),
        ("ms_illada_trail_vs_int25_tpsall", "ft_illada_int25", "ft_illada_trail", "tpsall"),
        ("ms_illada_trail_vs_int25_tpsall_span", "ft_illada_int25", "ft_illada_trail", "tpsall_span"),
        ("ms_llada_trail_vs_int25_tps1", "ft_llada_int25", "ft_llada_trail", "tps1"),
        ("ms_llada_trail_vs_int25_tps4", "ft_llada_int25", "ft_llada_trail", "tps4"),
        ("ms_llada_trail_vs_int25_b10_s8", "ft_llada_int25", "ft_llada_trail", "b10_s8"),
        ("ms_llada_trail_vs_int25_b20_s8", "ft_llada_int25", "ft_llada_trail", "b20_s8"),
        ("ms_llada_trail_vs_int25_tpsall", "ft_llada_int25", "ft_llada_trail", "tpsall"),
        # Backbone comparison
        ("ms_illada_vs_llada_trail_tps1", "ft_llada_trail", "ft_illada_trail", "tps1"),
        ("ms_illada_vs_llada_trail_b10_s8", "ft_llada_trail", "ft_illada_trail", "b10_s8"),
        ("ms_illada_vs_llada_trail_tpsall", "ft_llada_trail", "ft_illada_trail", "tpsall"),
        # TAT (<|null|>) vs Supervised native <[EOS]> control
        ("ms_tat_vs_eos_tps1", "ft_illada_eos", "ft_illada_trail", "tps1"),
        ("ms_tat_vs_eos_tps4", "ft_illada_eos", "ft_illada_trail", "tps4"),
        ("ms_tat_vs_eos_b10_s8", "ft_illada_eos", "ft_illada_trail", "b10_s8"),
        ("ms_tat_vs_eos_b20_s8", "ft_illada_eos", "ft_illada_trail", "b20_s8"),
        ("ms_tat_vs_eos_tpsall", "ft_illada_eos", "ft_illada_trail", "tpsall"),
        # TAT vs Unquoted JSON SFT & Full-Seq MDLM SFT
        ("ms_tat_vs_unquoted_tps1", "ft_illada_unquoted", "ft_illada_trail", "tps1"),
        ("ms_tat_vs_unquoted_tps4", "ft_illada_unquoted", "ft_illada_trail", "tps4"),
        ("ms_tat_vs_unquoted_b10_s8", "ft_illada_unquoted", "ft_illada_trail", "b10_s8"),
        ("ms_tat_vs_unquoted_b20_s8", "ft_illada_unquoted", "ft_illada_trail", "b20_s8"),
        ("ms_tat_vs_unquoted_tpsall", "ft_illada_unquoted", "ft_illada_trail", "tpsall"),
        ("ms_tat_vs_fullseq_tps1", "ft_illada_fullseq", "ft_illada_trail", "tps1"),
        ("ms_tat_vs_fullseq_tps4", "ft_illada_fullseq", "ft_illada_trail", "tps4"),
        ("ms_tat_vs_fullseq_b10_s8", "ft_illada_fullseq", "ft_illada_trail", "b10_s8"),
        ("ms_tat_vs_fullseq_b20_s8", "ft_illada_fullseq", "ft_illada_trail", "b20_s8"),
        ("ms_tat_vs_fullseq_tpsall", "ft_illada_fullseq", "ft_illada_trail", "tpsall"),
    ]
    ms_tests = {}
    print("\n=== 3-SEED SENTENCE-CLUSTERED PAIRED BOOTSTRAP TESTS (B=10,000, 397 sentences) ===")
    for label, fa, fb, reg in ms_pairs:
        ka = [f"{fa}_{sd}_{reg}" for sd in ["s42", "s43", "s44"]]
        kb = [f"{fb}_{sd}_{reg}" for sd in ["s42", "s43", "s44"]]
        if not (all(k in loaded for k in ka) and all(k in loaded for k in kb)):
            continue
        res = paired_multiseed_bootstrap([loaded[k][1] for k in ka], [loaded[k][1] for k in kb], sent_by_idx)
        ms_tests[label] = res
        sd_str = ", ".join(f"{v:+.3f}" for v in res["per_seed_delta_exact"])
        print(
            f"  {label:<34} | dEx={res['mean_delta_exact_f1']:+.3f} ({sd_str}) "
            f"CI=[{res['delta_exact_ci95'][0]:+.3f},{res['delta_exact_ci95'][1]:+.3f}] p={res['p_exact']:.4f} "
            f"| dPa={res['mean_delta_partial_f1']:+.3f} p={res['p_partial']:.4f}"
        )

    # Budget expansion N=20 vs N=10
    for fam in [
        "ft_illada_trail", "ft_illada_eos", "ft_illada_int25",
        "ft_llada_trail", "ft_llada_int25",
        "ft_illada_unquoted", "ft_illada_fullseq",
    ]:
        ka = [f"{fam}_{sd}_b10_s8" for sd in ["s42", "s43", "s44"]]
        kb = [f"{fam}_{sd}_b20_s8" for sd in ["s42", "s43", "s44"]]
        if not (all(k in loaded for k in ka) and all(k in loaded for k in kb)):
            continue
        res = paired_multiseed_bootstrap([loaded[k][1] for k in ka], [loaded[k][1] for k in kb], sent_by_idx)
        ms_tests[f"ms_{fam}_b20_vs_b10"] = res
        print(
            f"  {'ms_' + fam + '_b20_vs_b10':<34} | dEx={res['mean_delta_exact_f1']:+.3f} "
            f"CI=[{res['delta_exact_ci95'][0]:+.3f},{res['delta_exact_ci95'][1]:+.3f}] p={res['p_exact']:.4f} "
            f"| dPa={res['mean_delta_partial_f1']:+.3f} p={res['p_partial']:.4f}"
        )

    # Cross-family comparisons (DreamOn, ZS, Matched AR Qwen2.5-7B)
    drm_all_3 = [loaded[f"ft_dreamon_{sd}_all"][1] for sd in ["s42", "s43", "s44"]]
    zs_drm_3 = [loaded["zs_dreamon_all"][1]] * 3
    il_t_tps1_3 = [loaded[f"ft_illada_trail_{sd}_tps1"][1] for sd in ["s42", "s43", "s44"]]
    il_t_b10_s8_3 = [loaded[f"ft_illada_trail_{sd}_b10_s8"][1] for sd in ["s42", "s43", "s44"]]
    il_t_b10_s8_span_3 = [loaded[f"ft_illada_trail_{sd}_b10_s8_span"][1] for sd in ["s42", "s43", "s44"]]
    il_t_b20_3 = [loaded[f"ft_illada_trail_{sd}_b20_s8"][1] for sd in ["s42", "s43", "s44"]]
    il_t_b20_span_3 = [loaded[f"ft_illada_trail_{sd}_b20_s8_span"][1] for sd in ["s42", "s43", "s44"]]
    il_t_1step_3 = [loaded[f"ft_illada_trail_{sd}_tpsall"][1] for sd in ["s42", "s43", "s44"]]
    il_t_1step_span_3 = [loaded[f"ft_illada_trail_{sd}_tpsall_span"][1] for sd in ["s42", "s43", "s44"]]
    il_t_b20_1step_3 = [loaded[f"ft_illada_trail_{sd}_b20_1step"][1] for sd in ["s42", "s43", "s44"]]
    il_t_b20_1step_span_3 = [loaded[f"ft_illada_trail_{sd}_b20_1step_span"][1] for sd in ["s42", "s43", "s44"]]
    ll_t_1step_3 = [loaded[f"ft_llada_trail_{sd}_tpsall"][1] for sd in ["s42", "s43", "s44"]]
    ll_t_1step_span_3 = [loaded[f"ft_llada_trail_{sd}_tpsall_span"][1] for sd in ["s42", "s43", "s44"]]
    il_i_1step_3 = [loaded[f"ft_illada_int25_{sd}_tpsall"][1] for sd in ["s42", "s43", "s44"]]
    il_i_1step_span_3 = [loaded[f"ft_illada_int25_{sd}_tpsall_span"][1] for sd in ["s42", "s43", "s44"]]
    zs_il_3 = [loaded["zs_illada_all_b10"][1]] * 3
    ar_qwen_3 = [loaded[f"ar_qwen_{sd}"][1] for sd in ["s42", "s43", "s44"]]

    for label, la, lb in [
        ("ms_dreamon_ft_vs_zs_all", zs_drm_3, drm_all_3),
        ("ms_illada_trail_tps1_vs_zs", zs_il_3, il_t_tps1_3),
        ("ms_illada_trail_tps1_vs_dreamon_all", drm_all_3, il_t_tps1_3),
        ("ms_illada_trail_1step_vs_dreamon_all", drm_all_3, il_t_1step_3),
        ("ms_tat_tps1_vs_ar_qwen", ar_qwen_3, il_t_tps1_3),
        ("ms_tat_b20_vs_ar_qwen", ar_qwen_3, il_t_b20_3),
        ("ms_tat_1step_vs_ar_qwen", ar_qwen_3, il_t_1step_3),
        # Contiguous-span MAP gains (paired 3-seed)
        ("ms_illada_trail_1step_span_vs_unconst", il_t_1step_3, il_t_1step_span_3),
        ("ms_illada_trail_b20_1step_span_vs_unconst", il_t_b20_1step_3, il_t_b20_1step_span_3),
        ("ms_illada_trail_b10_s8_span_vs_unconst", il_t_b10_s8_3, il_t_b10_s8_span_3),
        ("ms_illada_trail_b20_s8_span_vs_unconst", il_t_b20_3, il_t_b20_span_3),
        ("ms_llada_trail_1step_span_vs_unconst", ll_t_1step_3, ll_t_1step_span_3),
        ("ms_illada_int25_1step_span_vs_unconst", il_i_1step_3, il_i_1step_span_3),
        ("ms_tat_b20_1step_vs_b10_1step_unconst", il_t_1step_3, il_t_b20_1step_3),
        ("ms_tat_b20_1step_vs_b10_1step_span", il_t_1step_span_3, il_t_b20_1step_span_3),
        ("ms_tat_b20_1step_span_vs_tps1", il_t_tps1_3, il_t_b20_1step_span_3),
        ("ms_tat_b10_1step_span_vs_ar_qwen", ar_qwen_3, il_t_1step_span_3),
        ("ms_tat_b20_1step_span_vs_ar_qwen", ar_qwen_3, il_t_b20_1step_span_3),
        ("ms_tat_b20_s8_span_vs_ar_qwen", ar_qwen_3, il_t_b20_span_3),
    ]:
        res = paired_multiseed_bootstrap(la, lb, sent_by_idx)
        ms_tests[label] = res
        print(
            f"  {label:<34} | dEx={res['mean_delta_exact_f1']:+.3f} "
            f"CI=[{res['delta_exact_ci95'][0]:+.3f},{res['delta_exact_ci95'][1]:+.3f}] p={res['p_exact']:.4f} "
            f"| dPa={res['mean_delta_partial_f1']:+.3f} p={res['p_partial']:.4f}"
        )

    # --- Alignment x Parallelism Interaction DiD Bootstrap ---
    did_tests = {}
    print("\n=== ALIGNMENT x PARALLELISM INTERACTION (DiD, sentence-clustered) ===")
    for model, fa, fb in [
        ("illada", "ft_illada_int25", "ft_illada_trail"),
        ("llada", "ft_llada_int25", "ft_llada_trail"),
    ]:
        for hi_reg in ["tpsall", "b10_s8", "b20_s8"]:
            key = f"did_{model}_{hi_reg}_vs_tps1"
            res = paired_multiseed_did_bootstrap(
                [loaded[f"{fa}_{sd}_tps1"][1] for sd in ["s42", "s43", "s44"]],
                [loaded[f"{fb}_{sd}_tps1"][1] for sd in ["s42", "s43", "s44"]],
                [loaded[f"{fa}_{sd}_{hi_reg}"][1] for sd in ["s42", "s43", "s44"]],
                [loaded[f"{fb}_{sd}_{hi_reg}"][1] for sd in ["s42", "s43", "s44"]],
                sent_by_idx,
            )
            did_tests[key] = res
            print(
                f"  {key:<30} | DiD dEx={res['mean_did_exact_f1']:+.3f} "
                f"CI=[{res['did_exact_ci95'][0]:+.3f},{res['did_exact_ci95'][1]:+.3f}] p={res['p_exact']:.4f} "
                f"| DiD dPa={res['mean_did_partial_f1']:+.3f} p={res['p_partial']:.4f}"
            )

    # --- Error Taxonomy ---
    print("\n=== ERROR TAXONOMY (seed 42) ===")
    tax = {}
    tax_keys = [
        "ft_illada_trail_s42_tps1",
        "ft_illada_trail_s42_b10_s8",
        "ft_illada_trail_s42_b10_s8_span",
        "ft_illada_trail_s42_b20_s8",
        "ft_illada_trail_s42_b20_s8_span",
        "ft_illada_trail_s42_tpsall",
        "ft_illada_trail_s42_tpsall_span",
        "ft_illada_trail_s42_b20_1step",
        "ft_illada_trail_s42_b20_1step_span",
        "ft_illada_eos_s42_tps1",
        "ft_illada_eos_s42_b10_s8",
        "ft_illada_eos_s42_b20_s8",
        "ft_illada_eos_s42_tpsall",
        "ft_illada_int25_s42_tps1",
        "ft_illada_int25_s42_b10_s8",
        "ft_illada_int25_s42_b20_s8",
        "ft_illada_int25_s42_tpsall",
        "ft_illada_int25_s42_tpsall_span",
        "ft_llada_trail_s42_tps1",
        "ft_llada_trail_s42_b10_s8",
        "ft_llada_trail_s42_b20_s8",
        "ft_llada_trail_s42_tpsall",
        "ft_llada_trail_s42_tpsall_span",
        "ft_llada_int25_s42_tps1",
        "ft_illada_unquoted_s42_tps1",
        "ft_illada_unquoted_s42_b10_s8",
        "ft_illada_unquoted_s42_b20_s8",
        "ft_illada_unquoted_s42_tpsall",
        "ft_illada_fullseq_s42_tps1",
        "ft_illada_fullseq_s42_b10_s8",
        "ft_illada_fullseq_s42_b20_s8",
        "ft_illada_fullseq_s42_tpsall",
        "ar_qwen_s42",
        "ft_dreamon_s42_all",
        "ft_dreamon_s43_all",
        "ft_dreamon_s44_all",
        "zs_dreamon_all",
    ]
    for name in tax_keys:
        if name in loaded:
            t = error_taxonomy(loaded[name][1], inv_size_by_idx=inv_by_idx)
            tax[name] = t
            rl = t["recall_by_word_len"]
            print(
                f"  {name:<30} | TP={t['exact_tp']:3d} trunc={t['boundary_trunc']:2d} "
                f"over={t['boundary_over']:2d} shift={t['boundary_shift']:2d} wrong={t['wrong_span']:2d} "
                f"miss={t['missed_fe']:3d} spur={t['spurious_fe']:4d} "
                f"| presR={t['present_fe_recall']:.3f} condEx={t['cond_exact_given_present']:.3f} "
                f"| 1-3w={rl['short_1_3']['exact_recall']:.3f} 4-10w={rl['mid_4_10']['exact_recall']:.3f} "
                f"11+w={rl['long_11p']['exact_recall']:.3f}"
            )

    out_path = ROOT / "outputs" / "analysis_summary.json"
    out_path.write_text(
        json.dumps(
            {
                "stats": stats,
                "best_effort": best_effort,
                "multiseed": multiseed,
                "tests": tests,
                "multiseed_tests": ms_tests,
                "did_tests": did_tests,
                "taxonomy": tax,
            },
            indent=2,
        )
    )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
