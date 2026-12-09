"""sweep TOKENS-PER-STEP k in {1, 2, 4, ..., all} and report the quality-vs-cost curve.

k is held constant *per example* (steps = ceil(N/k), N = that example's mask count), so `k=all`
is true 1-step / all-at-once inference and `k=1` is fully sequential (one token per step). The
headline question: how close does `k=all` (≈N x cheaper) get to `k=1`?

Thin wrapper over phase2's run_infill_fe.py. Run it under a HIGH mask-count setting (e.g.
--key-set all --budget 10) — that is where parallel decoding can actually hurt; for tiny slots
1-step and N-step are nearly identical.

    python experiments/phase3_decoding/tps_sweep.py \
        --model GSAI-ML/LLaDA-8B-Instruct \
        --data data/fsp/os_test.pkl \
        --key-set all --budget 10 --tps 1,2,4,all --limit 500 --outdir outputs/tps_sweep
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tps", default="1,2,4,all",
                    help="Comma-separated tokens-per-step values; 'all' = 1-step inference")
    ap.add_argument("--outdir", default="outputs/tps_sweep")
    args, passthrough = ap.parse_known_args()

    runner = str(ROOT / "experiments" / "phase2_architecture" / "run_infill_fe.py")
    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    rows = []
    for k in [x.strip() for x in args.tps.split(",") if x.strip()]:
        out = str(Path(args.outdir) / f"tps_{k}.jsonl")
        sys.argv = [runner, "--tokens-per-step", k, "--output", out, *passthrough]
        print(f"\n########## tokens-per-step={k} -> {out} ##########", flush=True)
        runpy.run_path(runner, run_name="__main__")
        with open(out, encoding="utf-8") as f:
            rows.append(json.loads(f.readline())["__summary__"])

    print("\n" + "=" * 80)
    print("TOKENS-PER-STEP SWEEP  ('all' = single-step, all-at-once)".center(80))
    print("=" * 80)
    print(f"{'tok/step':>8} | {'exactF1':>7} {'partF1':>7} | {'meanSteps':>9} {'fwdPass':>8} {'sec':>7}")
    print("-" * 80)
    seq_f1 = next((r["exact"]["f1"] for r in rows if str(r["tokens_per_step"]) == "1"), None)
    for r in rows:
        gap = ""
        if seq_f1 is not None and str(r["tokens_per_step"]) != "1":
            gap = f"  (Δ vs 1tok/step {r['exact']['f1'] - seq_f1:+.3f})"
        print(
            f"{str(r['tokens_per_step']):>8} | {r['exact']['f1']:>7.3f} {r['partial']['f1']:>7.3f} | "
            f"{r['mean_steps']:>9.2f} {r['forward_passes']:>8} {r['seconds']:>7.1f}{gap}"
        )
    print("=" * 80)
    print("If 'all' (1-step) tracks 1-tok/step F1, ~N x cheaper inference is free for this task.")


if __name__ == "__main__":
    main()
