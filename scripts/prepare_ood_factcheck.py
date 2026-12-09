"""Prepare & verify the Arslan et al. (2020) out-of-domain fact-checking FSP benchmark.

Reads:
  - references/claimlens/data/fsp/FactChecks.xml
  - data/ood_factcheck/zenodo_frames/*.xml  (downloaded from Zenodo record 3710507)

Writes:
  - data/ood_factcheck/custom_frames/*.xml  (11 Zenodo custom frames + Ratio.Place)
  - data/ood_factcheck/arslan_all.pkl       (all 2,774 verified examples, 17 frames)
  - data/ood_factcheck/arslan_unseen.pkl    (903 examples across 9 frames unseen in os_train)
  - data/ood_factcheck/arslan_seen.pkl      (1,871 examples across 8 frames seen in os_train)
  - data/ood_factcheck/arslan_vote.pkl      (105 Vote examples — ClaimLens 2024/2025 comparison)
  - data/ood_factcheck/arslan_oecd.pkl      (492 OECD 5-frame examples — ClaimLens 2025 comparison)
  - data/ood_factcheck/audit_summary.json   (complete parsing & sanity-check audit)
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from span_diffusion.data import load_examples
from span_diffusion.framenet import FrameInfoProvider
from span_diffusion.ood_factcheck import (
    CLAIMLENS_OECD_FRAMES,
    parse_factchecks_xml,
    prepare_custom_frames,
)


def main():
    fc_xml = ROOT / "references" / "claimlens" / "data" / "fsp" / "FactChecks.xml"
    zenodo_dir = ROOT / "data" / "ood_factcheck" / "zenodo_frames"
    custom_dir = ROOT / "data" / "ood_factcheck" / "custom_frames"
    out_dir = ROOT / "data" / "ood_factcheck"

    written_xmls = prepare_custom_frames(zenodo_dir, custom_dir)
    print(f"Prepared {len(written_xmls)} custom frame XMLs in {custom_dir}")

    records, stats = parse_factchecks_xml(fc_xml)
    print("\n=== Parsing Stats ===")
    for k, v in sorted(stats.items()):
        print(f"  {k:<32}: {v}")

    # Determine which frames were seen during FrameNet 1.7 os_train fine-tuning
    train_frames = set(ex.frame for ex in load_examples(str(ROOT / "data" / "fsp" / "os_train.pkl")))
    provider = FrameInfoProvider(extra_frames_dir=str(custom_dir))

    # Strict schema + substring + prompt verification across ALL parsed records
    missing_fe_in_inv = Counter()
    non_contiguous = 0
    total_fes = 0
    total_slots = 0
    present_slots = 0
    frame_counts = Counter()
    rows = []

    for idx, rec in enumerate(records):
        inv = set(provider.fe_names(rec.frame, core_only=False))
        # Verify description builds cleanly with no zero-width spaces
        desc = provider.description(rec.frame)
        assert "\u200b" not in desc, f"Zero-width space in {rec.frame} description"

        words = rec.text.split()
        word_subs = set()
        for i in range(len(words)):
            acc = words[i]
            word_subs.add(acc)
            for j in range(i + 1, len(words)):
                acc = acc + " " + words[j]
                word_subs.add(acc)

        present_keys = set()
        for nm, st, en in rec.fe:
            total_fes += 1
            if nm not in inv:
                missing_fe_in_inv[(rec.frame, nm)] += 1
            span_txt = rec.text[st:en]
            if span_txt not in word_subs:
                non_contiguous += 1
            present_keys.add(nm)

        total_slots += len(inv)
        present_slots += len(present_keys)
        is_unseen = rec.frame not in train_frames
        in_oecd = rec.frame in CLAIMLENS_OECD_FRAMES
        frame_counts[rec.frame] += 1
        rows.append(
            {
                "target": list(rec.target),
                "text": rec.text,
                "tokens": rec.tokens,
                "lu": rec.lu,
                "frame": rec.frame,
                "fe": rec.fe,
                "is_unseen_frame": is_unseen,
                "in_oecd_subset": in_oecd,
                "sent_id": rec.sent_id,
                "parag_no": rec.parag_no,
                "ann_id": rec.ann_id,
            }
        )

    assert not missing_fe_in_inv, f"Gold FEs missing from FrameInfoProvider: {dict(missing_fe_in_inv)}"
    assert non_contiguous == 0, f"Found {non_contiguous} non-contiguous gold spans!"
    print(f"\nSCHEMA & SUBSTRING AUDIT: PASS (0 missing FEs, 0/{total_fes} non-contiguous spans)")

    df = pd.DataFrame(rows)
    subsets = {
        "arslan_all": df,
        "arslan_unseen": df[df["is_unseen_frame"]].reset_index(drop=True),
        "arslan_seen": df[~df["is_unseen_frame"]].reset_index(drop=True),
        "arslan_vote": df[df["frame"] == "Vote"].reset_index(drop=True),
        "arslan_oecd": df[df["in_oecd_subset"]].reset_index(drop=True),
    }
    for name, sub_df in subsets.items():
        pkl_path = out_dir / f"{name}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(sub_df, f)
        # Round-trip verify via load_examples!
        loaded = load_examples(str(pkl_path))
        assert len(loaded) == len(sub_df), f"Round-trip mismatch on {name}"
        print(f"  Wrote {pkl_path.name:<20}: {len(sub_df):4d} examples ({sub_df['frame'].nunique():2d} frames, {sub_df['sent_id'].nunique():4d} unique sentences)")

    # Subword length distribution using iLLaDA tokenizer (if cached locally)
    tok_stats = {}
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            "experiments/phase4_dynamic_length/output/illada_null_trail_s42/checkpoint-final",
            trust_remote_code=True,
        )
        lens = [
            len(tok(rec.text[st:en], add_special_tokens=False)["input_ids"])
            for rec in records
            for _, st, en in rec.fe
        ]
        lens_sorted = sorted(lens)
        n_l = len(lens_sorted)
        tok_stats = {
            "n_spans": n_l,
            "median_toks": lens_sorted[n_l // 2],
            "p90_toks": lens_sorted[int(0.90 * n_l)],
            "p95_toks": lens_sorted[int(0.95 * n_l)],
            "max_toks": lens_sorted[-1],
            "pct_le_10": round(100.0 * sum(x <= 10 for x in lens) / n_l, 2),
            "pct_le_20": round(100.0 * sum(x <= 20 for x in lens) / n_l, 2),
        }
        print("\n=== iLLaDA-8B Subword Span-Length Stats ===")
        print(" ", tok_stats)
    except Exception as e:
        print(f"(Skipped tokenizer length check: {e})")

    absent_rate = 100.0 * (1.0 - present_slots / max(1, total_slots))
    unseen_slots = sum(len(provider.fe_names(r.frame)) for r in records if r.frame not in train_frames)
    unseen_pres = sum(len({nm for nm, _, _ in r.fe}) for r in records if r.frame not in train_frames)
    seen_slots = total_slots - unseen_slots
    seen_pres = present_slots - unseen_pres
    print(f"\nAbsent-role sparsity: overall={absent_rate:.1f}% | seen-frames={100*(1-seen_pres/seen_slots):.1f}% | unseen-frames={100*(1-unseen_pres/unseen_slots):.1f}%")

    # Print 6 spot-checked examples (3 unseen custom frames, 3 seen frames) with highlighted targets
    print("\n=== Spot-Check Parsed Examples ===")
    all_loaded = load_examples(str(out_dir / "arslan_all.pkl"))
    shown_frames = set()
    for ex in all_loaded:
        if ex.frame in ("Vote", "Ratio", "Comparing_at_two_different_points_in_time", "Occupy_rank_via_superlatives", "Statement", "Causation") and ex.frame not in shown_frames:
            shown_frames.add(ex.frame)
            print(f"\n[{ex.frame}] {'UNSEEN' if ex.frame not in train_frames else 'SEEN'}")
            print(f"  Highlighted: {ex.highlighted()}")
            print(f"  Gold FEs:    { {fe.name: fe.text for fe in ex.fes} }")
            print(f"  Schema FEs:  {provider.fe_names(ex.frame)}")

    audit = {
        "parsing_stats": stats,
        "subset_counts": {k: int(len(v)) for k, v in subsets.items()},
        "frame_counts": dict(frame_counts.most_common()),
        "unseen_frames": sorted(f for f in frame_counts if f not in train_frames),
        "seen_frames": sorted(f for f in frame_counts if f in train_frames),
        "total_gold_fes": total_fes,
        "contiguous_substring_rate": 1.0,
        "absent_role_sparsity_pct": {
            "all": round(absent_rate, 2),
            "seen": round(100.0 * (1.0 - seen_pres / seen_slots), 2),
            "unseen": round(100.0 * (1.0 - unseen_pres / unseen_slots), 2),
        },
        "illada_subword_span_stats": tok_stats,
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nWrote {out_dir / 'audit_summary.json'}")


if __name__ == "__main__":
    main()
