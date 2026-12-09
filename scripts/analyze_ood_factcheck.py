"""Comprehensive OOD evaluation & sentence-clustered bootstrap analysis on Arslan et al. (2020)
fact-checking frames (`data/ood_factcheck/arslan_all.pkl`, n=2,774).

Computes for every model/schedule/seed across 5 slices:
  - all     : all 2,774 examples (17 frames, 2,246 unique sentences)
  - seen    : 1,871 examples across 8 FrameNet-1.7 frames present in os_train
  - unseen  : 903 examples across 9 frames with 0 examples in os_train (8 Arslan custom + Conditional_occurrence)
  - vote    : 105 Vote examples (ClaimLens 2024/2025 comparison)
  - oecd    : 516 examples across the 5 ClaimLens 2025 OECD frames

Also computes:
  - Per-frame Exact/Overlap F1 for all 17 frames
  - Span-length bucket recall (1-3w, 4-10w, 11+w)
  - Role-level diagnostics (absent-role FPR, present-role recall, conditional exact match)
  - ClaimLens-style FE exact accuracy and FE macro F1 on `vote` and `oecd`
  - Sentence-clustered paired bootstrap tests (B=10,000, two-sided) across 3 seeds
  - Paired Difference-in-Differences (DiD) for Trailing vs. 25% Interior across 1-step vs. 1-tok/step

Outputs:
  outputs/ood_factcheck/ood_analysis_summary.json
"""

from __future__ import annotations

import json
import math
import pickle
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.ood_factcheck import CLAIMLENS_OECD_FRAMES

OUT_ROOT = ROOT / "outputs" / "ood_factcheck"
CUSTOM_FRAMES = ROOT / "data" / "ood_factcheck" / "custom_frames"
DATA_PKL = ROOT / "data" / "ood_factcheck" / "arslan_all.pkl"


def _norm(s: str) -> str:
    return " ".join((s or "").lower().split())


def _token_f1(a: str, b: str) -> float:
    from collections import Counter
    pa, pb = _norm(a).split(), _norm(b).split()
    if not pa and not pb:
        return 1.0
    if not pa or not pb:
        return 0.0
    common = sum((Counter(pa) & Counter(pb)).values())
    return 2.0 * common / (len(pa) + len(pb))


def load_meta():
    with open(DATA_PKL, "rb") as f:
        df = pickle.load(f)
    prov = FrameInfoProvider(extra_frames_dir=str(CUSTOM_FRAMES))
    meta = {}
    for idx, row in df.iterrows():
        fname = row["frame"]
        meta[int(idx)] = {
            "frame": fname,
            "is_unseen": bool(row["is_unseen_frame"]),
            "in_oecd": bool(row["in_oecd_subset"]),
            "sent_id": str(row["sent_id"]),
            "text": row["text"],
            "inv": set(prov.fe_names(fname, core_only=False)),
        }
    return meta


def load_jsonl(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as f:
        first = json.loads(f.readline())
        summary = first.get("__summary__", {})
        rows = [json.loads(line) for line in f if line.strip()]
    return summary, rows


def score_rows(rows: list[dict], meta: dict[int, dict]) -> dict:
    tp_ex = fp_ex = fn_ex = 0
    tp_ov = fp_ov = fn_ov = 0
    abs_total = abs_fp = 0
    pres_total = pres_det = pres_exact = 0
    hall_keys = pred_keys = 0
    buckets = {"1-3w": [0, 0], "4-10w": [0, 0], "11+w": [0, 0]}

    # Per-FE counts for ClaimLens-style macro F1 and FE accuracy
    fe_tp = Counter()
    fe_fp = Counter()
    fe_fn = Counter()
    fe_slot_total = 0
    fe_slot_correct = 0

    for r in rows:
        m = meta[int(r["idx"])]
        inv = m["inv"]
        gold = r["gold"]
        pred = r["pred"]

        # Clean empty predictions
        pred_clean = {k: v for k, v in pred.items() if _norm(v)}
        for k in pred_clean:
            pred_keys += 1
            if k not in inv:
                hall_keys += 1

        # Present gold roles
        for k, gv in gold.items():
            pres_total += 1
            wc = len(gv.split())
            bname = "1-3w" if wc <= 3 else ("4-10w" if wc <= 10 else "11+w")
            buckets[bname][1] += 1
            pv = pred_clean.get(k, "")
            if not pv:
                fn_ex += 1
                fn_ov += 1
                fe_fn[k] += 1
            elif _norm(pv) == _norm(gv):
                tp_ex += 1
                tp_ov += 1
                pres_det += 1
                pres_exact += 1
                buckets[bname][0] += 1
                fe_tp[k] += 1
            else:
                fp_ex += 1
                fn_ex += 1
                fe_fp[k] += 1
                fe_fn[k] += 1
                pres_det += 1
                c = _token_f1(pv, gv)
                tp_ov += c
                fp_ov += 1.0 - c
                fn_ov += 1.0 - c

        # Absent candidate roles + hallucinated keys
        for k in inv:
            if k in gold:
                fe_slot_total += 1
                if _norm(pred_clean.get(k, "")) == _norm(gold[k]):
                    fe_slot_correct += 1
            else:
                abs_total += 1
                fe_slot_total += 1
                if k in pred_clean:
                    abs_fp += 1
                    fp_ex += 1
                    fp_ov += 1
                    fe_fp[k] += 1
                else:
                    fe_slot_correct += 1

        for k in pred_clean:
            if k not in inv and k not in gold:
                fp_ex += 1
                fp_ov += 1
                fe_fp[k] += 1

    def _f1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"p": round(p, 4), "r": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}

    # Macro F1 over all FEs appearing in gold or pred
    all_fe_names = sorted(set(fe_tp) | set(fe_fp) | set(fe_fn))
    fe_f1s = []
    for k in all_fe_names:
        fe_f1s.append(_f1(fe_tp[k], fe_fp[k], fe_fn[k])["f1"])
    macro_f1 = sum(fe_f1s) / len(fe_f1s) if fe_f1s else 0.0

    return {
        "n": len(rows),
        "exact": _f1(tp_ex, fp_ex, fn_ex),
        "overlap": _f1(tp_ov, fp_ov, fn_ov),
        "absent_fpr": round(abs_fp / max(1, abs_total), 4),
        "present_recall": round(pres_det / max(1, pres_total), 4),
        "cond_exact": round(pres_exact / max(1, pres_det), 4),
        "hallucinated_fe_rate": round(hall_keys / max(1, pred_keys), 4),
        "fe_slot_acc": round(fe_slot_correct / max(1, fe_slot_total), 4),
        "fe_macro_f1": round(macro_f1, 4),
        "length_recall": {
            b: round(c / max(1, t), 4) for b, (c, t) in buckets.items()
        },
        "length_counts": {b: t for b, (_, t) in buckets.items()},
    }


def slice_rows(rows: list[dict], meta: dict[int, dict]) -> dict[str, list[dict]]:
    return {
        "all": rows,
        "seen": [r for r in rows if not meta[int(r["idx"])]["is_unseen"]],
        "unseen": [r for r in rows if meta[int(r["idx"])]["is_unseen"]],
        "vote": [r for r in rows if meta[int(r["idx"])]["frame"] == "Vote"],
        "oecd": [r for r in rows if meta[int(r["idx"])]["in_oecd"]],
    }


def _per_sentence_counts(rows: list[dict], meta: dict[int, dict]) -> dict[str, tuple[int, int, int, int, int, int]]:
    """Aggregate (tp_ex, fp_ex, fn_ex, tp_ov, fp_ov, fn_ov) per unique sentence ID."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for r in rows:
        m = meta[int(r["idx"])]
        sid = m["sent_id"]
        c = out[sid]
        gold = r["gold"]
        pred = {k: v for k, v in r["pred"].items() if _norm(v)}
        for k, gv in gold.items():
            pv = pred.get(k, "")
            if not pv:
                c[2] += 1
                c[5] += 1
            elif _norm(pv) == _norm(gv):
                c[0] += 1
                c[3] += 1
            else:
                c[1] += 1
                c[2] += 1
                ov = _token_f1(pv, gv)
                c[3] += ov
                c[4] += 1.0 - ov
                c[5] += 1.0 - ov
        for k in pred:
            if k not in gold:
                c[1] += 1
                c[4] += 1
    return {k: tuple(v) for k, v in out.items()}


def paired_bootstrap_multiseed(
    seed_rows_a: list[list[dict]],
    seed_rows_b: list[list[dict]],
    meta: dict[int, dict],
    B: int = 10000,
    seed: int = 0,
) -> dict:
    """Two-sided sentence-clustered paired bootstrap for B - A averaged across seeds (vectorized)."""
    import numpy as np

    assert len(seed_rows_a) == len(seed_rows_b)
    n_seeds = len(seed_rows_a)
    per_a = [_per_sentence_counts(r, meta) for r in seed_rows_a]
    per_b = [_per_sentence_counts(r, meta) for r in seed_rows_b]
    sids = sorted(set(per_a[0].keys()) & set(per_b[0].keys()))
    n_s = len(sids)

    # Shape: (n_seeds, n_s, 6)
    arr_a = np.array([[per[sid] for sid in sids] for per in per_a], dtype=np.float64)
    arr_b = np.array([[per[sid] for sid in sids] for per in per_b], dtype=np.float64)

    def _f1_from_sums(sums, off):
        tp = sums[..., off]
        denom = 2.0 * tp + sums[..., off + 1] + sums[..., off + 2]
        return np.where(denom > 0, 2.0 * tp / denom, 0.0)

    sum_a = arr_a.sum(axis=1)  # (n_seeds, 6)
    sum_b = arr_b.sum(axis=1)
    obs_ex = float((_f1_from_sums(sum_b, 0) - _f1_from_sums(sum_a, 0)).mean())
    obs_ov = float((_f1_from_sums(sum_b, 3) - _f1_from_sums(sum_a, 3)).mean())

    rng = np.random.default_rng(seed)
    # Chunk B into batches of 1000 for tiny RAM footprint and instant matmul speed
    diffs_ex = np.empty(B, dtype=np.float64)
    diffs_ov = np.empty(B, dtype=np.float64)
    chunk = 1000
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        # Multinomial weights: (m, n_s) — exact bootstrap resample counts!
        w = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=m).astype(np.float64)
        # tensordot: (m, n_s) x (n_seeds, n_s, 6) -> (m, n_seeds, 6)
        sa = np.einsum("mn,snk->msk", w, arr_a)
        sb = np.einsum("mn,snk->msk", w, arr_b)
        diffs_ex[start : start + m] = (_f1_from_sums(sb, 0) - _f1_from_sums(sa, 0)).mean(axis=1)
        diffs_ov[start : start + m] = (_f1_from_sums(sb, 3) - _f1_from_sums(sa, 3)).mean(axis=1)

    diffs_ex.sort()
    diffs_ov.sort()
    p_ex = float(min(1.0, 2.0 * min(np.sum(diffs_ex >= 0), np.sum(diffs_ex <= 0)) / B))
    p_ov = float(min(1.0, 2.0 * min(np.sum(diffs_ov >= 0), np.sum(diffs_ov <= 0)) / B))
    return {
        "n_sentences": n_s,
        "delta_exact": round(obs_ex, 4),
        "ci_exact": [round(float(diffs_ex[int(0.025 * B)]), 4), round(float(diffs_ex[int(0.975 * B)]), 4)],
        "p_exact": round(p_ex, 4),
        "delta_overlap": round(obs_ov, 4),
        "ci_overlap": [round(float(diffs_ov[int(0.025 * B)]), 4), round(float(diffs_ov[int(0.975 * B)]), 4)],
        "p_overlap": round(p_ov, 4),
    }


def paired_did_multiseed(
    seq_a: list[list[dict]],
    seq_b: list[list[dict]],
    par_a: list[list[dict]],
    par_b: list[list[dict]],
    meta: dict[int, dict],
    B: int = 10000,
    seed: int = 0,
) -> dict:
    """Paired Difference-in-Differences: (par_b - par_a) - (seq_b - seq_a) (vectorized)."""
    import numpy as np

    p_sa = [_per_sentence_counts(r, meta) for r in seq_a]
    p_sb = [_per_sentence_counts(r, meta) for r in seq_b]
    p_pa = [_per_sentence_counts(r, meta) for r in par_a]
    p_pb = [_per_sentence_counts(r, meta) for r in par_b]
    sids = sorted(set(p_sa[0]) & set(p_sb[0]) & set(p_pa[0]) & set(p_pb[0]))
    n_s = len(sids)

    arrs = [
        np.array([[p[sid] for sid in sids] for p in plist], dtype=np.float64)
        for plist in (p_sa, p_sb, p_pa, p_pb)
    ]

    def _f1(sums):
        tp = sums[..., 0]
        d = 2.0 * tp + sums[..., 1] + sums[..., 2]
        return np.where(d > 0, 2.0 * tp / d, 0.0)

    obs_f1 = [_f1(a.sum(axis=1)).mean() for a in arrs]
    obs = float((obs_f1[3] - obs_f1[2]) - (obs_f1[1] - obs_f1[0]))

    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=np.float64)
    chunk = 1000
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        w = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=m).astype(np.float64)
        f = [_f1(np.einsum("mn,snk->msk", w, a)).mean(axis=1) for a in arrs]
        diffs[start : start + m] = (f[3] - f[2]) - (f[1] - f[0])

    diffs.sort()
    p_val = float(min(1.0, 2.0 * min(np.sum(diffs >= 0), np.sum(diffs <= 0)) / B))
    return {
        "n_sentences": n_s,
        "did_exact": round(obs, 4),
        "ci_exact": [round(float(diffs[int(0.025 * B)]), 4), round(float(diffs[int(0.975 * B)]), 4)],
        "p_exact": round(p_val, 4),
    }


def main():
    meta = load_meta()
    # Discover all available model runs
    specs = [
        ("Zero-Shot iLLaDA (1st N=10)", ["zs_illada/all_b10_1step.jsonl"]),
        ("Zero-Shot iLLaDA (1st N=10 +span)", ["zs_illada/all_b10_1step_span.jsonl"]),
        ("Zero-Shot Qwen2.5-7B AR", ["ar_qwen_zs/all_ar.jsonl"]),
        ("TAT iLLaDA (1st N=10)", [f"tat_illada_s{s}/all_b10_1step.jsonl" for s in (42, 43, 44)]),
        ("TAT iLLaDA (1st N=10 +span)", [f"tat_illada_s{s}/all_b10_1step_span.jsonl" for s in (42, 43, 44)]),
        ("TAT iLLaDA (1st N=20)", [f"tat_illada_s{s}/all_b20_1step.jsonl" for s in (42, 43, 44)]),
        ("TAT iLLaDA (1st N=20 +span)", [f"tat_illada_s{s}/all_b20_1step_span.jsonl" for s in (42, 43, 44)]),
        ("TAT iLLaDA (8st N=20 +span)", [f"tat_illada_s{s}/all_b20_8step_span.jsonl" for s in (42, 43, 44)]),
        ("25% Interior iLLaDA (1st N=10)", [f"int25_illada_s{s}/all_b10_1step.jsonl" for s in (42, 43, 44)]),
        ("25% Interior iLLaDA (1st N=10 +span)", [f"int25_illada_s{s}/all_b10_1step_span.jsonl" for s in (42, 43, 44)]),
        ("25% Interior iLLaDA (1st N=20)", [f"int25_illada_s{s}/all_b20_1step.jsonl" for s in (42, 43, 44)]),
        ("25% Interior iLLaDA (1st N=20 +span)", [f"int25_illada_s{s}/all_b20_1step_span.jsonl" for s in (42, 43, 44)]),
        ("Native-EOS iLLaDA (1st N=10)", [f"eos_illada_s{s}/all_b10_1step.jsonl" for s in (42, 43, 44)]),
        ("Native-EOS iLLaDA (1st N=20)", [f"eos_illada_s{s}/all_b20_1step.jsonl" for s in (42, 43, 44)]),
        ("Native-EOS iLLaDA (1st N=20 +span)", [f"eos_illada_s{s}/all_b20_1step_span.jsonl" for s in (42, 43, 44)]),
        ("Full-Seq SFT iLLaDA (1st N=10)", [f"fullseq_illada_s{s}/all_b10_1step.jsonl" for s in (42, 43, 44)]),
        ("Full-Seq SFT iLLaDA (1st N=20)", [f"fullseq_illada_s{s}/all_b20_1step.jsonl" for s in (42, 43, 44)]),
        ("Full-Seq SFT iLLaDA (1st N=20 +span)", [f"fullseq_illada_s{s}/all_b20_1step_span.jsonl" for s in (42, 43, 44)]),
        ("Unquoted SFT iLLaDA (1st N=10)", [f"unquoted_illada_s{s}/all_b10_1step.jsonl" for s in (42, 43, 44)]),
        ("Unquoted SFT iLLaDA (1st N=20)", [f"unquoted_illada_s{s}/all_b20_1step.jsonl" for s in (42, 43, 44)]),
        ("TAT LLaDA (1st N=10)", [f"tat_llada_s{s}/all_b10_1step.jsonl" for s in (42, 43, 44)]),
        ("TAT LLaDA (1st N=10 +span)", [f"tat_llada_s{s}/all_b10_1step_span.jsonl" for s in (42, 43, 44)]),
        ("TAT LLaDA (1st N=20)", [f"tat_llada_s{s}/all_b20_1step.jsonl" for s in (42, 43, 44)]),
        ("TAT LLaDA (1st N=20 +span)", [f"tat_llada_s{s}/all_b20_1step_span.jsonl" for s in (42, 43, 44)]),
        ("25% Interior LLaDA (1st N=10)", [f"int25_llada_s{s}/all_b10_1step.jsonl" for s in (42, 43, 44)]),
        ("25% Interior LLaDA (1st N=10 +span)", [f"int25_llada_s{s}/all_b10_1step_span.jsonl" for s in (42, 43, 44)]),
        ("25% Interior LLaDA (1st N=20)", [f"int25_llada_s{s}/all_b20_1step.jsonl" for s in (42, 43, 44)]),
        ("Matched Qwen2.5-7B AR SFT", [f"ar_qwen_s{s}/all_ar.jsonl" for s in (42, 43, 44)]),
    ]

    results = {}
    loaded_rows = {}

    print(f"{'Model / Schedule':<38} | {'All (2774)':>12} | {'Seen (1871)':>12} | {'Unseen (903)':>12} | {'Vote':>6} | {'OECD':>6} | {'ms/ex':>6}")
    print("-" * 110)

    for label, rels in specs:
        paths = [OUT_ROOT / r for r in rels]
        if not all(p.exists() for p in paths):
            continue
        per_seed = []
        ms_list = []
        seed_rows = []
        for p in paths:
            summ, rows = load_jsonl(p)
            seed_rows.append(rows)
            ms = summ.get("ms_per_ex") or (1000.0 * summ.get("seconds", 0) / max(1, summ.get("n", len(rows))))
            ms_list.append(ms)
            slices = slice_rows(rows, meta)
            per_seed.append({sl: score_rows(srows, meta) for sl, srows in slices.items()})
        loaded_rows[label] = seed_rows

        agg = {"n_seeds": len(paths), "ms_per_ex": round(statistics.mean(ms_list), 1)}
        for sl in ("all", "seen", "unseen", "vote", "oecd"):
            ex_f1s = [d[sl]["exact"]["f1"] for d in per_seed]
            ov_f1s = [d[sl]["overlap"]["f1"] for d in per_seed]
            fprs = [d[sl]["absent_fpr"] for d in per_seed]
            precs = [d[sl]["present_recall"] for d in per_seed]
            cex = [d[sl]["cond_exact"] for d in per_seed]
            halls = [d[sl]["hallucinated_fe_rate"] for d in per_seed]
            sacc = [d[sl]["fe_slot_acc"] for d in per_seed]
            mf1 = [d[sl]["fe_macro_f1"] for d in per_seed]
            agg[sl] = {
                "n": per_seed[0][sl]["n"],
                "exact_f1_mean": round(statistics.mean(ex_f1s), 4),
                "exact_f1_std": round(statistics.stdev(ex_f1s), 4) if len(ex_f1s) > 1 else 0.0,
                "overlap_f1_mean": round(statistics.mean(ov_f1s), 4),
                "overlap_f1_std": round(statistics.stdev(ov_f1s), 4) if len(ov_f1s) > 1 else 0.0,
                "absent_fpr": round(statistics.mean(fprs), 4),
                "present_recall": round(statistics.mean(precs), 4),
                "cond_exact": round(statistics.mean(cex), 4),
                "hallucinated_fe_rate": round(statistics.mean(halls), 4),
                "fe_slot_acc": round(statistics.mean(sacc), 4),
                "fe_macro_f1": round(statistics.mean(mf1), 4),
                "length_recall": {
                    b: round(statistics.mean(d[sl]["length_recall"][b] for d in per_seed), 4)
                    for b in ("1-3w", "4-10w", "11+w")
                },
            }
        results[label] = agg

        def fmt(sl):
            m, sd = agg[sl]["exact_f1_mean"], agg[sl]["exact_f1_std"]
            return f"{m:.3f}±{sd:.3f}" if agg["n_seeds"] > 1 else f"{m:.3f}      "

        print(
            f"{label:<38} | {fmt('all'):>12} | {fmt('seen'):>12} | {fmt('unseen'):>12} | "
            f"{agg['vote']['exact_f1_mean']:6.3f} | {agg['oecd']['exact_f1_mean']:6.3f} | {agg['ms_per_ex']:6.1f}"
        )

    # Per-frame Exact F1 comparison for key headline models (3-seed mean)
    key_models = [
        "TAT iLLaDA (1st N=20 +span)",
        "TAT iLLaDA (8st N=20 +span)",
        "25% Interior iLLaDA (1st N=10)",
        "TAT iLLaDA (1st N=10)",
        "Full-Seq SFT iLLaDA (1st N=20 +span)",
        "Matched Qwen2.5-7B AR SFT",
        "Zero-Shot Qwen2.5-7B AR",
    ]
    all_frames = sorted({m["frame"] for m in meta.values()})
    per_frame = {}
    for fname in all_frames:
        is_u = next(m["is_unseen"] for m in meta.values() if m["frame"] == fname)
        n_f = sum(1 for m in meta.values() if m["frame"] == fname)
        row_d = {"n": n_f, "is_unseen": is_u, "models": {}}
        for km in key_models:
            if km not in loaded_rows:
                continue
            f1s = []
            ovs = []
            for srows in loaded_rows[km]:
                sub = [r for r in srows if meta[int(r["idx"])]["frame"] == fname]
                sc = score_rows(sub, meta)
                f1s.append(sc["exact"]["f1"])
                ovs.append(sc["overlap"]["f1"])
            row_d["models"][km] = {
                "exact_f1": round(statistics.mean(f1s), 4),
                "overlap_f1": round(statistics.mean(ovs), 4),
            }
        per_frame[fname] = row_d

    # Paired sentence-clustered bootstrap tests
    boot_pairs = [
        ("TAT vs 25% Interior (iLLaDA 1st N=10)", "25% Interior iLLaDA (1st N=10)", "TAT iLLaDA (1st N=10)"),
        ("TAT vs 25% Interior (iLLaDA 1st N=10 +span)", "25% Interior iLLaDA (1st N=10 +span)", "TAT iLLaDA (1st N=10 +span)"),
        ("TAT vs 25% Interior (iLLaDA 1st N=20)", "25% Interior iLLaDA (1st N=20)", "TAT iLLaDA (1st N=20)"),
        ("TAT vs 25% Interior (iLLaDA 1st N=20 +span)", "25% Interior iLLaDA (1st N=20 +span)", "TAT iLLaDA (1st N=20 +span)"),
        ("TAT vs 25% Interior (LLaDA 1st N=10)", "25% Interior LLaDA (1st N=10)", "TAT LLaDA (1st N=10)"),
        ("TAT vs 25% Interior (LLaDA 1st N=20)", "25% Interior LLaDA (1st N=20)", "TAT LLaDA (1st N=20)"),
        ("TAT vs Full-Seq SFT (iLLaDA 1st N=10)", "Full-Seq SFT iLLaDA (1st N=10)", "TAT iLLaDA (1st N=10)"),
        ("TAT vs Full-Seq SFT (iLLaDA 1st N=20 +span)", "Full-Seq SFT iLLaDA (1st N=20 +span)", "TAT iLLaDA (1st N=20 +span)"),
        ("TAT vs Native-EOS (iLLaDA 1st N=20 +span)", "Native-EOS iLLaDA (1st N=20 +span)", "TAT iLLaDA (1st N=20 +span)"),
        ("TAT vs Unquoted SFT (iLLaDA 1st N=10)", "Unquoted SFT iLLaDA (1st N=10)", "TAT iLLaDA (1st N=10)"),
        ("Span gain: TAT iLLaDA 1st N=20 (+span vs unconst)", "TAT iLLaDA (1st N=20)", "TAT iLLaDA (1st N=20 +span)"),
        ("Span gain: TAT LLaDA 1st N=20 (+span vs unconst)", "TAT LLaDA (1st N=20)", "TAT LLaDA (1st N=20 +span)"),
        ("TAT 1st N=20 +span vs Qwen2.5-7B AR SFT", "Matched Qwen2.5-7B AR SFT", "TAT iLLaDA (1st N=20 +span)"),
        ("TAT 8st N=20 +span vs Qwen2.5-7B AR SFT", "Matched Qwen2.5-7B AR SFT", "TAT iLLaDA (8st N=20 +span)"),
    ]
    bootstraps = {}
    print("\n=== Sentence-Clustered Paired Bootstrap Tests (B=10,000, 3 seeds) ===")
    for name, ka, kb in boot_pairs:
        if ka not in loaded_rows or kb not in loaded_rows:
            continue
        bootstraps[name] = {}
        for sl in ("all", "seen", "unseen"):
            ra = [slice_rows(r, meta)[sl] for r in loaded_rows[ka]]
            rb = [slice_rows(r, meta)[sl] for r in loaded_rows[kb]]
            res = paired_bootstrap_multiseed(ra, rb, meta, B=10000, seed=0)
            bootstraps[name][sl] = res
        ba, bs, bu = bootstraps[name]["all"], bootstraps[name]["seen"], bootstraps[name]["unseen"]
        print(
            f"  {name:<48} | All: {ba['delta_exact']:+.3f} (p={ba['p_exact']:.4f}) | "
            f"Seen: {bs['delta_exact']:+.3f} (p={bs['p_exact']:.4f}) | Unseen: {bu['delta_exact']:+.3f} (p={bu['p_exact']:.4f})"
        )

    # OOD Paired DiD (1 step vs 1 tok/step on the 500-example stratified OOD subset, 3 seeds)
    did_results = {}
    tat_tps1 = [OUT_ROOT / f"tat_illada_s{s}/sub500_b10_tps1.jsonl" for s in (42, 43, 44)]
    int_tps1 = [OUT_ROOT / f"int25_illada_s{s}/sub500_b10_tps1.jsonl" for s in (42, 43, 44)]
    if all(p.exists() for p in tat_tps1 + int_tps1) and "TAT iLLaDA (1st N=10)" in loaded_rows and "25% Interior iLLaDA (1st N=10)" in loaded_rows:
        seq_tat = [load_jsonl(p)[1] for p in tat_tps1]
        seq_int = [load_jsonl(p)[1] for p in int_tps1]
        sub_idxs = {int(r["idx"]) for r in seq_tat[0]}
        par_tat = [[r for r in rows if int(r["idx"]) in sub_idxs] for rows in loaded_rows["TAT iLLaDA (1st N=10)"]]
        par_int = [[r for r in rows if int(r["idx"]) in sub_idxs] for rows in loaded_rows["25% Interior iLLaDA (1st N=10)"]]
        for sl in ("all", "seen", "unseen"):
            did_results[sl] = paired_did_multiseed(
                [slice_rows(r, meta)[sl] for r in seq_int],
                [slice_rows(r, meta)[sl] for r in seq_tat],
                [slice_rows(r, meta)[sl] for r in par_int],
                [slice_rows(r, meta)[sl] for r in par_tat],
                meta,
                B=10000,
                seed=0,
            )
            did_results[f"seq_diff_{sl}"] = paired_bootstrap_multiseed(
                [slice_rows(r, meta)[sl] for r in seq_int],
                [slice_rows(r, meta)[sl] for r in seq_tat],
                meta,
                B=10000,
                seed=0,
            )
            did_results[f"par_diff_{sl}"] = paired_bootstrap_multiseed(
                [slice_rows(r, meta)[sl] for r in par_int],
                [slice_rows(r, meta)[sl] for r in par_tat],
                meta,
                B=10000,
                seed=0,
            )
        print("\n=== OOD Paired DiD (Trailing - Interior: 1 step vs. 1 tok/step, n=500, 3 seeds) ===")
        for sl in ("all", "seen", "unseen"):
            d = did_results[sl]
            sd = did_results[f"seq_diff_{sl}"]
            pd = did_results[f"par_diff_{sl}"]
            print(
                f"  {sl:<7}: seq Δ={sd['delta_exact']:+.3f} (p={sd['p_exact']:.4f}) | "
                f"1-step Δ={pd['delta_exact']:+.3f} (p={pd['p_exact']:.4f}) | "
                f"DiD={d['did_exact']:+.3f} {d['ci_exact']} (p={d['p_exact']:.4f})"
            )

    summary_out = {
        "models": results,
        "per_frame": per_frame,
        "bootstraps": bootstraps,
        "ood_did": did_results,
    }
    out_file = OUT_ROOT / "ood_analysis_summary.json"
    out_file.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_file}")


if __name__ == "__main__":
    main()
