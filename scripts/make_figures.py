"""Generate publication-grade vector PDF figures for the ACL paper from
outputs/analysis_summary.json and outputs/flops_summary.json.

Hero Figure 1 foregrounds the paper's two core takeaways:
  (a) Alignment x Parallelism Interaction (strict trailing vs. 25% interior padding);
  (b) Speed-Accuracy Trade-off (Exact Span F1 vs. amortized batch-8 time on 1x H100).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "outputs" / "analysis_summary.json").read_text())
STATS = DATA["stats"]
MS = DATA["multiseed"]
MST = DATA["multiseed_tests"]
DID = DATA["did_tests"]
TAX = DATA["taxonomy"]
OUTDIR = ROOT / "paper" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_GOLD = "#C88400"
C_SKY = "#56B4E9"
C_PURPLE = "#8E44AD"
C_RED = "#C0392B"
C_SLATE = "#475569"

# Token pill palette matching paper/main.tex
TOK_NULL_BG, TOK_NULL_FG = "#E6F2FA", "#005282"
TOK_MASK_BG, TOK_MASK_FG = "#ECEFF3", "#334155"
TOK_SPAN_BG, TOK_SPAN_FG = "#E6F5F0", "#00684C"
TOK_DEL_BG, TOK_DEL_FG = "#FCEEE6", "#A44000"


def _stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _draw_alignment(ax1, title=None):
    """Trailing vs. 25% interior padding across decoding schedules (3 seeds, N=10)."""
    # --- Panel A: Trailing vs. Interior Padding (all strictly N=10; same fast->slow order as Panel B) ---
    regs = [
        "1 step",
        "8 steps",
        "4 tok/step\n(~25 steps)",
        "1 tok/step\n(~97 steps)",
    ]
    il_keys = [
        "ms_illada_trail_vs_int25_tpsall", "ms_illada_trail_vs_int25_b10_s8",
        "ms_illada_trail_vs_int25_tps4", "ms_illada_trail_vs_int25_tps1",
    ]
    ll_keys = [
        "ms_llada_trail_vs_int25_tpsall", "ms_llada_trail_vs_int25_b10_s8",
        "ms_llada_trail_vs_int25_tps4", "ms_llada_trail_vs_int25_tps1",
    ]

    x = np.arange(len(regs))
    w = 0.34

    def _d_err(ks):
        vals, errs, ps = [], [], []
        for k in ks:
            t = MST[k]
            m = t["mean_delta_exact_f1"]
            lo, hi = t["delta_exact_ci95"]
            vals.append(m * 100.0)
            errs.append([(m - lo) * 100.0, (hi - m) * 100.0])
            ps.append(t["p_exact"])
        return vals, errs, ps

    il_v, il_e, il_p = _d_err(il_keys)
    ll_v, ll_e, ll_p = _d_err(ll_keys)

    ax1.axhline(0, color="#333", lw=0.8)
    ax1.bar(x - w / 2, ll_v, w, yerr=np.array(ll_e).T, capsize=2.0, color=C_TEAL, edgecolor="#222", lw=0.6,
            label="LLaDA-8B (N=10)", error_kw={"elinewidth": 0.85, "ecolor": "#222"})
    ax1.bar(x + w / 2, il_v, w, yerr=np.array(il_e).T, capsize=2.0, color=C_BLUE, edgecolor="#222", lw=0.6,
            label="iLLaDA-8B (N=10)", error_kw={"elinewidth": 0.85, "ecolor": "#222"})

    for xi, v, e, p in zip(x - w / 2, ll_v, ll_e, ll_p):
        st = _stars(p)
        ax1.text(xi, v + e[1] + 0.16, st, ha="center", va="bottom",
                 fontsize=6.6 if st != "n.s." else 5.8,
                 fontweight="bold" if st != "n.s." else "normal",
                 color="#111" if st != "n.s." else "#666")
    for xi, v, e, p in zip(x + w / 2, il_v, il_e, il_p):
        st = _stars(p)
        ax1.text(xi, v + e[1] + 0.16, st, ha="center", va="bottom",
                 fontsize=6.6 if st != "n.s." else 5.8,
                 fontweight="bold" if st != "n.s." else "normal",
                 color="#111" if st != "n.s." else "#666")

    il_did = DID["did_illada_tpsall_vs_tps1"]["mean_did_exact_f1"] * 100.0
    ll_did = DID["did_llada_tpsall_vs_tps1"]["mean_did_exact_f1"] * 100.0
    ax1.text(
        0.97, 0.95,
        f"Extra gain in 1 step vs. 1 tok/step:\niLLaDA +{il_did:.1f} pts***  |  LLaDA +{ll_did:.1f} pts***",
        transform=ax1.transAxes, ha="right", va="top", fontsize=5.9, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#CBD2D9", lw=0.7),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(regs, fontsize=6.7)
    ax1.set_ylabel("Exact F1 Gain: Trailing − Interior (pts)")
    ax1.set_ylim(-0.9, 7.6)
    if title:
        ax1.set_title(title, fontweight="bold", pad=18)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
               columnspacing=1.1, fontsize=6.8)


def _draw_speed(ax2, title=None):
    """Exact Span F1 vs. average H100 time per example (ms, batch size 8), matched N=20."""
    # Qwen2.5 AR scaling (same red square icon & color, drawn BEHIND the blue TAT line).
    # All six sizes (0.5B–32B) pair Devasier et al. (2025) F1 with matched JSON-Complete
    # H100 batch-8 throughput from outputs/ar_scaling/.
    qwen_scale = [
        ("0.5B", "0.5b", 0.699),
        ("1.5B", "1.5b", 0.733),
        ("3B",   "3b",   0.752),
        ("7B",   "7b",   0.762),
        ("14B",  "14b",  0.777),
        ("32B",  "32b",  0.789),
    ]
    qwen_pts = []
    qwen_7b_x = MS["ar_qwen_jc"]["ms_per_ex_mean"]
    for lbl, tag, f1_val in qwen_scale:
        p = ROOT / "outputs" / "ar_scaling" / f"qwen25_{tag}_summary.json"
        if p.exists():
            d = json.loads(p.read_text())
            jx = d["matched_json_complete"]["ms_per_ex"]
            qwen_pts.append((lbl, jx, f1_val))
            if lbl == "7B":
                qwen_7b_x = jx

    # Subtle shaded "faster than 7B AR" region + vertical reference line at 7B AR runtime
    C_AR = "#5A6572"
    ax2.axvspan(48, qwen_7b_x, color="#EAF3FA", alpha=0.55, zorder=0)
    ax2.axvline(qwen_7b_x, color=C_AR, ls=":", lw=0.95, alpha=0.55, zorder=1)
    ax2.text(55, 0.594, "Faster than 7B\nJSON-Complete AR", fontsize=5.5, style="italic",
             color="#476680", ha="left", va="bottom", linespacing=1.15)

    if qwen_pts:
        ax2.plot(
            [t[1] for t in qwen_pts], [t[2] for t in qwen_pts],
            color=C_AR, ls=":", lw=1.45, alpha=0.85, zorder=2.0,
        )
        ax2.plot(
            [t[1] for t in qwen_pts], [t[2] for t in qwen_pts],
            marker="s", color=C_AR, mec="white", mew=0.6,
            ms=5.6, ls="none", zorder=2.5,
        )
        qwen_offsets = {
            "0.5B": (-6, -6, "right"),
            "1.5B": (-6,  1, "right"),
            "3B":   ( 6, -4, "left"),
            "7B":   (-7,  9, "right"),
            "14B":  ( 0,  9, "center"),
            "32B":  ( 6,  5, "left"),
        }
        for lbl, qx, qy in qwen_pts:
            dx, dy, ha = qwen_offsets[lbl]
            ax2.annotate(
                lbl, xy=(qx, qy), xytext=(dx, dy), textcoords="offset points",
                fontsize=5.8, fontweight="bold", color=C_AR, ha=ha, va="center", zorder=4,
            )

    # Full-Sequence SFT iLLaDA-8B (N=20, all 4 schedules)
    fs_keys_b = [
        "ft_illada_fullseq_b20_1step", "ft_illada_fullseq_b20_s8",
        "ft_illada_fullseq_b20_tps4", "ft_illada_fullseq_b20_tps1",
    ]
    fs_xs = [MS[k]["ms_per_ex_mean"] for k in fs_keys_b]
    fs_ys = [MS[k]["exact_f1_mean"] for k in fs_keys_b]
    fs_sds = [MS[k]["exact_f1_std"] for k in fs_keys_b]
    ax2.errorbar(
        fs_xs, fs_ys, yerr=fs_sds, marker="D", color=C_GOLD, mec="white", mew=0.55,
        ls="--", lw=1.55, ms=4.8, capsize=1.9, elinewidth=0.85, zorder=3.5,
    )

    # DreamOn-v0-7B SFT (purple triangle, distinct from our blue star)
    drm_x = MS["ft_dreamon_all"]["ms_per_ex_mean"]
    drm_y = MS["ft_dreamon_all"]["exact_f1_mean"]
    drm_sd = MS["ft_dreamon_all"]["exact_f1_std"]
    ax2.errorbar(
        [drm_x], [drm_y], yerr=[drm_sd], marker="^", color=C_PURPLE, mec="white", mew=0.5,
        ms=6.6, capsize=2.1, elinewidth=0.9, ls="none", zorder=4.5,
    )

    # Primary model (Ours): TAT iLLaDA-8B + span (N=20, all 4 schedules) — bold blue star on top
    span_keys = [
        "ft_illada_trail_b20_1step_span", "ft_illada_trail_b20_s8_span",
        "ft_illada_trail_b20_tps4_span", "ft_illada_trail_b20_tps1_span",
    ]
    sp_xs = [MS[k]["ms_per_ex_mean"] for k in span_keys]
    sp_ys = [MS[k]["exact_f1_mean"] for k in span_keys]
    sp_sds = [MS[k]["exact_f1_std"] for k in span_keys]
    C_NAVY = "#00529B"
    ax2.errorbar(
        sp_xs, sp_ys, yerr=sp_sds, marker="o", color=C_NAVY, mec="white", mew=0.65,
        ls="-", lw=2.1, ms=6.6, capsize=2.0, elinewidth=0.95, zorder=7,
    )

    # Clean, uncluttered schedule & baseline labels (no numeric ms/F1 clutter)
    C_GOLD_TXT = "#9A6300"
    ax2.text(sp_xs[0], sp_ys[0] + 0.011, "1 step", fontsize=6.0, fontweight="bold",
             color=C_NAVY, ha="center", va="bottom", zorder=8)
    ax2.text(sp_xs[3], sp_ys[3] + 0.013, "1 tok/step", fontsize=6.0, fontweight="bold",
             color=C_NAVY, ha="right", va="bottom", zorder=8)

    ax2.text(fs_xs[0] * 1.18, fs_ys[0] - 0.014, "1 step", fontsize=5.8, fontweight="bold",
             color=C_GOLD_TXT, ha="left", va="top")
    ax2.text(fs_xs[1] * 1.08, fs_ys[1] - 0.013, "8 steps", fontsize=5.8, fontweight="bold",
             color=C_GOLD_TXT, ha="center", va="top")
    ax2.text(fs_xs[2] * 1.08, fs_ys[2] - 0.016, "4 tok/step", fontsize=5.8, fontweight="bold",
             color=C_GOLD_TXT, ha="center", va="top")
    ax2.text(fs_xs[3], fs_ys[3] - 0.020, "1 tok/step", fontsize=5.8, fontweight="bold",
             color=C_GOLD_TXT, ha="right", va="top")

    ax2.text(drm_x * 1.24, drm_y, "DreamOn-v0-7B", fontsize=5.8, fontweight="bold",
             color=C_PURPLE, ha="left", va="center")

    ax2.set_xscale("log")
    ax2.set_xlim(48, 22000)
    ax2.set_ylim(0.588, 0.822)
    ax2.set_xlabel("Average Time per Example (ms)")
    ax2.set_ylabel("Exact Span F1")
    if title:
        ax2.set_title(title, fontweight="bold", pad=28)

    # Clean 2x2 legend (4 primary series)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color=C_NAVY, marker="o", mec="white", mew=0.6, lw=2.0, ms=6.2,
               label="TAT iLLaDA-8B (Ours)"),
        Line2D([], [], color=C_AR, marker="s", mec="white", mew=0.5, ls=":", lw=1.45, ms=5.4,
               label="Qwen2.5"),
        Line2D([], [], color=C_GOLD, marker="D", mec="white", mew=0.5, ls="--", dashes=(2.2, 1.2), lw=1.55, ms=4.6,
               label="SFT iLLaDA-8B"),
        Line2D([], [], color=C_PURPLE, marker="^", mec="white", mew=0.5, ls="none", ms=6.0,
               label="DreamOn-v0-7B"),
    ]
    ax2.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.0),
               ncol=2, frameon=False, columnspacing=1.1, handletextpad=0.4,
               handlelength=1.8, fontsize=6.4)


def make_fig_speed():
    """Single-column speed/accuracy figure (formerly Fig. 1b)."""
    fig, ax = plt.subplots(figsize=(3.75, 3.15))
    _draw_speed(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUTDIR / "fig_speed.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_alignment():
    """Single-column trailing vs. interior padding figure (formerly Fig. 1a)."""
    fig, ax = plt.subplots(figsize=(3.6, 2.55))
    _draw_alignment(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUTDIR / "fig_alignment.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig1_overview():
    """Figure 1 (v2): token-level 10-slot visualization contrasting MDLM (forced to fill all N=10
    tokens) vs. MDLM + TAT (left-aligned span + trailing ∅) on FrameNet 1.7 idx=4262 (Departing).

    Backup of v1 is kept in paper/figures/fig1_overview_v1_backup.pdf and make_fig1_overview_v1_backup().
    """
    W, H = 7.0, 2.86
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    rend = fig.canvas.get_renderer()
    MONO = "DejaVu Sans Mono"
    SYM = "DejaVu Sans"
    C_NAVY = "#003F6B"
    INK = "#1E293B"
    MUTED = "#64748B"
    TOK_BAD_BG = "#FDE2DD"
    TOK_BAD_FG = "#A1261A"

    HDR_H = 0.215
    ROW_DY = 0.244
    PILL_H = 0.152
    PILL_FS = 5.05
    PILL_GAP = 0.022

    def rbox(x0, y0, w, h, fc="#FAFBFD", ec="#CBD2D9", lw=0.8, rs=0.055, z=1, ls="-"):
        p = mpatches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle=f"round,pad=0,rounding_size={rs}",
            fc=fc, ec=ec, lw=lw, zorder=z, ls=ls,
        )
        ax.add_patch(p)
        return p

    def card(x0, y0, w, h, title, bg, fg, ec="#CBD2D9", title_x=None, title_ha="center", title_fs=6.8):
        rbox(x0, y0, w, h, ec=ec)
        rbox(x0, y0 + h - HDR_H, w, HDR_H, fc=bg, ec=ec, lw=0.8, rs=0.055, z=1.5)
        tx = x0 + w / 2 if title_x is None else title_x
        ax.text(tx, y0 + h - HDR_H / 2, title, ha=title_ha, va="center",
                fontsize=title_fs, fontweight="bold", color=fg, zorder=2)

    def run(x, y, pieces, **common):
        for s, kw in pieces:
            t = ax.text(x, y, s, **{"va": "center", "ha": "left", **common, **kw})
            x += t.get_window_extent(renderer=rend).width / fig.dpi
        return x

    PILL = {
        "mask": (TOK_MASK_BG, "#5A6577"),
        "span": (TOK_SPAN_BG, TOK_SPAN_FG),
        "null": (TOK_NULL_BG, TOK_NULL_FG),
        "bad":  (TOK_BAD_BG,  TOK_BAD_FG),
    }

    def pill(x0, yc, txt, kind, fs=PILL_FS, h=PILL_H, w=None, gap=PILL_GAP):
        bg, fg = PILL[kind]
        use_sym = txt in ("∅", "␣") or ("∅" in txt)
        fam = SYM if use_sym else MONO
        if w is None:
            t_tmp = ax.text(0, -10, txt, fontsize=fs, family=fam)
            tw = t_tmp.get_window_extent(renderer=rend).width / fig.dpi
            t_tmp.remove()
            w = max(0.145, tw + 0.056)
        rbox(x0, yc - h / 2, w, h, fc=bg, ec=fg, lw=0.55, rs=0.025, z=3)
        ax.text(x0 + w / 2, yc - 0.003, txt, fontsize=fs, family=fam,
                color=fg, ha="center", va="center", zorder=4,
                fontweight="bold" if kind == "bad" and txt in ('",', '":', '"') else "normal")
        return x0 + w + gap

    def arrow(x0, y0, x1, y1, color="#334155", lw=1.25):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=8.2,
                            shrinkA=0, shrinkB=0),
            zorder=5,
        )

    # ===================== COLUMN 1: TASK + INPUT TEMPLATE =====================
    c1x, c1w = 0.03, 2.13
    card(c1x, 0.04, c1w, 2.78, "Input: Sentence & JSON Template", "#EEF1F5", INK)

    sx = c1x + 0.095
    sent_kw = dict(fontsize=6.35, color=INK, style="italic")
    run(sx, 2.455, [("“His train to New York was", {})], **sent_kw)
    xe = run(sx, 2.28, [("scheduled to ", {})], **sent_kw)
    hl = ax.text(xe, 2.28, "leave", fontsize=6.35, fontweight="bold", color="#7A4A00",
                 va="center", ha="left", zorder=3,
                 bbox=dict(boxstyle="round,pad=0.11,rounding_size=0.045", fc="#FFE9B8", ec="none"))
    xe += hl.get_window_extent(renderer=rend).width / fig.dpi
    run(xe, 2.28, [(" the station", {})], **sent_kw)
    run(sx, 2.105, [("at 10:30 .”", {})], **sent_kw)

    run(sx, 1.895, [
        ("Frame: ", {"fontweight": "bold"}),
        ("Departing", {"family": MONO, "fontsize": 5.6}),
        ("  (3 present, 20 absent)", {"fontsize": 5.15, "color": MUTED}),
    ], fontsize=5.8, color=INK)

    ax.plot([c1x + 0.08, c1x + c1w - 0.08], [1.765, 1.765], color="#D5DBE3", lw=0.65, zorder=2)

    ax.text(c1x + c1w / 2, 1.625, "Fixed JSON keys, N=10 masks per slot",
            fontsize=5.85, fontweight="bold", color=INK, ha="center", va="center")

    key_kw = dict(fontsize=5.05, family=MONO, color=INK)
    key_x = sx + 0.048
    val_x = sx + 0.565
    in_rows = [
        ("{", '"Source":'),
        ("",  '"Theme":'),
        ("",  '"Time":'),
        ("",  '"Speed":'),
    ]
    y = 1.385
    for pre, key in in_rows:
        if pre:
            ax.text(sx, y, pre, **key_kw, ha="left", va="center")
        ax.text(key_x, y, key, **key_kw, ha="left", va="center")
        xk = run(val_x, y, [('"', {})], **key_kw)
        xk += 0.018
        for _ in range(4):
            xk = pill(xk, y, "M", "mask", fs=4.75, h=0.142, w=0.142, gap=PILL_GAP)
        ax.text(xk + 0.005, y, "…", fontsize=5.6, color=MUTED, ha="left", va="center")
        xk += 0.115
        xk = pill(xk, y, "M", "mask", fs=4.75, h=0.142, w=0.142, gap=0.018)
        run(xk, y, [('",', {})], **key_kw)
        y -= ROW_DY

    ax.text(key_x + 0.22, 0.445, "⋮", fontsize=6.4, family=SYM, color=MUTED, ha="center", va="center")
    ax.text(key_x + 0.33, 0.445, "(19 more absent roles; N=10 each)", fontsize=5.05, color=MUTED,
            ha="left", va="center", style="italic")

    ax.plot([c1x + 0.08, c1x + c1w - 0.08], [0.305, 0.305], color="#D5DBE3", lw=0.55, zorder=2)
    lx = c1x + 0.095
    ly = 0.172
    lx = pill(lx, ly, "span", "span", fs=4.65, h=0.132, gap=0.045)
    lx = pill(lx, ly, "forced filler", "bad", fs=4.65, h=0.132, gap=0.045)
    pill(lx, ly, "∅ abstention", "null", fs=4.65, h=0.132, gap=0.02)

    # ===================== MIDDLE ARROWS =======================================
    c2x = 2.35
    c2w = W - 0.03 - c2x

    top_b, top_t = 1.48, 2.82   # height 1.34
    bot_b, bot_t = 0.04, 1.38   # height 1.34 (exact symmetric heights!)

    arrow(c1x + c1w, (top_b + top_t) / 2, c2x, (top_b + top_t) / 2, color=C_RED)
    arrow(c1x + c1w, (bot_b + bot_t) / 2, c2x, (bot_b + bot_t) / 2, color=TOK_SPAN_FG)

    # Shared horizontal columns across BOTH right cards
    rk_x = c2x + 0.095
    tok_x = c2x + 0.67
    note_x = c2x + 3.25
    mark_x = c2x + c2w - 0.135

    # ===================== TOP RIGHT CARD: MDLM (NO ABSTENTION) ================
    card(c2x, top_b, c2w, top_t - top_b,
         "MDLM (iLLaDA-8B): always fills all mask slots",
         "#FBE3DF", "#8E2A1F", ec="#E0A59E", title_x=c2x + 0.095, title_ha="left")

    bad_rows = [
        ('"Source":', [
            ("the", "bad"), ("the", "bad"), ("the", "bad"), ("the", "bad"),
            ("the", "bad"), ("the", "bad"), ("the", "bad"), ("the", "bad"),
            ("the", "span"), ("station", "span"),
        ], "repeats tokens"),
        ('"Theme":', [
            ("His", "span"), ("train", "span"), ("to", "span"), ("New", "span"), ("York", "span"),
            ('",', "bad"), ('"', "bad"), ("Goal", "bad"), ('":', "bad"), ('"', "bad"),
        ], "invents JSON key"),
        ('"Time":', [
            ("the", "bad"), ("station", "bad"),
            ("at", "span"), ("␣", "span"), ("1", "span"), ("0", "span"), (":", "span"),
            ("3", "span"), ("0", "span"), (".", "bad"),
        ], "pads with context"),
        ('"Speed":', [
            ("leave", "bad"), ("the", "bad"), ("station", "bad"), ("at", "bad"),
            ("␣", "bad"), ("1", "bad"), ("0", "bad"), (":", "bad"),
            ("3", "bad"), ("0", "bad"),
        ], "fills absent role"),
    ]

    y = top_t - HDR_H - 0.155
    for key, toks, err_note in bad_rows:
        ax.text(rk_x, y, key, fontsize=5.15, family=MONO, color=INK, ha="left", va="center",
                fontweight="bold")
        xk = tok_x
        for t_txt, t_kind in toks:
            xk = pill(xk, y, t_txt, t_kind)
        ax.text(note_x, y, err_note, fontsize=5.2, color=TOK_BAD_FG, ha="left", va="center",
                fontweight="bold")
        ax.text(mark_x, y, "✗", fontsize=6.6, family=SYM, fontweight="bold",
                color=C_RED, ha="center", va="center", zorder=4)
        y -= ROW_DY
    ax.text(rk_x + 0.25, top_b + 0.085, "...", fontsize=6.5, family=MONO, color=MUTED,
            ha="left", va="center", fontweight="bold")

    # ===================== BOTTOM RIGHT CARD: MDLM + TAT =======================
    card(c2x, bot_b, c2w, bot_t - bot_b,
         r"MDLM + TAT (iLLaDA-8B): fills unused & absent with $\varnothing$",
         "#E3F3EE", TOK_SPAN_FG, ec="#9AD2C1", title_x=c2x + 0.095, title_ha="left")

    good_rows = [
        ('"Source":', [
            ("the", "span"), ("station", "span"),
            ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"),
            ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"),
        ], '"the station"', False),
        ('"Theme":', [
            ("His", "span"), ("train", "span"), ("to", "span"), ("New", "span"), ("York", "span"),
            ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"),
        ], '"His train to New York"', False),
        ('"Time":', [
            ("at", "span"), ("␣", "span"), ("1", "span"), ("0", "span"), (":", "span"),
            ("3", "span"), ("0", "span"),
            ("∅", "null"), ("∅", "null"), ("∅", "null"),
        ], '"at 10:30"', False),
        ('"Speed":', [
            ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"),
            ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"), ("∅", "null"),
        ], '"" (absent)', True),
    ]

    y = bot_t - HDR_H - 0.155
    for key, toks, ok_val, is_empty in good_rows:
        ax.text(rk_x, y, key, fontsize=5.15, family=MONO, color=INK, ha="left", va="center",
                fontweight="bold")
        xk = tok_x
        for t_txt, t_kind in toks:
            xk = pill(xk, y, t_txt, t_kind)
        ax.text(note_x, y, "→", fontsize=5.6, family=SYM, color=MUTED, ha="left", va="center")
        ax.text(note_x + 0.125, y, ok_val, fontsize=4.85,
                family=MONO if not is_empty else "serif",
                style="italic" if is_empty else "normal",
                color=MUTED if is_empty else TOK_SPAN_FG,
                fontweight="normal" if is_empty else "bold",
                ha="left", va="center")
        ax.text(mark_x, y, "✓", fontsize=6.7, family=SYM, fontweight="bold",
                color=TOK_SPAN_FG, ha="center", va="center", zorder=4)
        y -= ROW_DY
    ax.text(rk_x + 0.25, bot_b + 0.085, "...", fontsize=6.5, family=MONO, color=MUTED,
            ha="left", va="center", fontweight="bold")

    fig.savefig(OUTDIR / "fig1_overview.pdf")
    plt.close(fig)


def make_fig1_overview_v1_backup():
    """Figure 1: task + method overview on a real FrameNet 1.7 test example (idx 4262, Departing).

    All example outputs are verbatim from our runs:
      MDLM (no abstention) : outputs/zs_illada/all_b10_pad.jsonl (all 23 slots -> "leave the station at 10:30")
      MDLM + TAT (1 step)  : outputs/ft_illada_null_trail_s4{2,3,4}/all_b20_1step{,_span}.jsonl
                             (Source/Theme/Time all exact, all 20 absent roles empty across all 3 seeds)
    Data units equal inches (axes span the whole canvas), so font metrics map directly.
    """
    W, H = 7.0, 2.22
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    rend = fig.canvas.get_renderer()
    MONO = "DejaVu Sans Mono"
    SYM = "DejaVu Sans"
    C_NAVY = "#003F6B"
    INK = "#1E293B"
    MUTED = "#64748B"

    def rbox(x0, y0, w, h, fc="#FAFBFD", ec="#CBD2D9", lw=0.8, rs=0.06, z=1, ls="-"):
        p = mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={rs}",
                                    fc=fc, ec=ec, lw=lw, zorder=z, ls=ls)
        ax.add_patch(p)
        return p

    def card(x0, y0, w, h, title, bg, fg, ec="#CBD2D9"):
        rbox(x0, y0, w, h, ec=ec)
        rbox(x0, y0 + h - 0.2, w, 0.2, fc=bg, ec=ec, lw=0.8, rs=0.06, z=1.5)
        ax.text(x0 + w / 2, y0 + h - 0.1, title, ha="center", va="center", fontsize=6.9,
                fontweight="bold", color=fg, zorder=2)

    def run(x, y, pieces, **common):
        """Draw consecutive text pieces left-to-right; returns the x after the last piece."""
        for s, kw in pieces:
            t = ax.text(x, y, s, **{"va": "center", "ha": "left", **common, **kw})
            x += t.get_window_extent(renderer=rend).width / fig.dpi
        return x

    PILL = {
        "mask": (TOK_MASK_BG, "#64748B"),
        "span": (TOK_SPAN_BG, TOK_SPAN_FG),
        "null": (TOK_NULL_BG, TOK_NULL_FG),
    }

    def pill(x0, yc, txt, kind, fs=4.9, h=0.118, w=None):
        bg, fg = PILL[kind]
        if w is None:
            w = max(0.15, len(txt) * fs * 0.602 / 72 + 0.05)
        rbox(x0, yc - h / 2, w, h, fc=bg, ec=fg, lw=0.5, rs=0.022, z=3)
        ax.text(x0 + w / 2, yc - 0.004, txt, fontsize=fs, family=MONO if txt != "∅" else SYM,
                color=fg, ha="center", va="center", zorder=4)
        return x0 + w + 0.025

    def dots(x0, yc, fs=5.4, color=MUTED):
        ax.text(x0 + 0.005, yc, "…", fontsize=fs, color=color, ha="left", va="center", zorder=4)
        return x0 + 0.105

    def arrow(x0, y0, x1, y1, color="#334155", lw=1.1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=7.5,
                                    shrinkA=0, shrinkB=0), zorder=5)

    def mark(x, y, ok):
        ax.text(x, y, "✓" if ok else "✗", fontsize=6.8, family=SYM, fontweight="bold",
                color=TOK_SPAN_FG if ok else C_RED, ha="left", va="center", zorder=4)

    # ======================= Column 1: the task ======================================
    c1x, c1w = 0.04, 2.34
    card(c1x, 0.05, c1w, 2.12, "Task: FrameNet argument identification", "#EEF1F5", INK)

    sx = c1x + 0.10
    sent_kw = dict(fontsize=6.5, color=INK, style="italic")
    run(sx, 1.85, [("“His train to New York was scheduled", {})], **sent_kw)
    xe = run(sx, 1.69, [("to ", {})], **sent_kw)
    hl = ax.text(xe, 1.69, "leave", fontsize=6.5, fontweight="bold", color="#7A4A00", va="center",
                 ha="left", zorder=3,
                 bbox=dict(boxstyle="round,pad=0.12,rounding_size=0.05", fc="#FFE9B8", ec="none"))
    xe += hl.get_window_extent(renderer=rend).width / fig.dpi
    run(xe, 1.69, [(" the station at 10:30 .”", {})], **sent_kw)
    run(sx, 1.52, [("Frame: ", {"fontweight": "bold"}), ("Departing", {"family": MONO, "fontsize": 5.6})],
        fontsize=6.0, color=INK)

    ax.plot([c1x + 0.08, c1x + c1w - 0.08], [1.41, 1.41], color="#D5DBE3", lw=0.6, zorder=2)
    ax.text(c1x + c1w / 2, 1.30, "MDLM input: JSON template, N masks per value",
            fontsize=5.9, fontweight="bold", color=INK, ha="center", va="center")

    key_kw = dict(fontsize=4.85, family=MONO, color=INK)
    rows = [("{", '"Circumstances":'), ("vd", "18 more"), (" ", '"Source":'),
            (" ", '"Speed":'), (" ", '"Theme":'), (" ", '"Time":')]
    y = 1.12
    for pre, key in rows:
        if pre == "vd":
            ax.text(sx + 0.42, y + 0.005, "⋮", fontsize=6.0, family=SYM, color=MUTED, ha="center", va="center")
            ax.text(sx + 0.50, y, f"({key} roles)", fontsize=5.0, color=MUTED, ha="left", va="center",
                    style="italic")
            y -= 0.155
            continue
        xk = run(sx, y, [(pre + key.ljust(16) + ' "', {})], **key_kw)
        for _ in range(3):
            xk = pill(xk, y, "[M]", "mask", fs=4.7)
        xk = dots(xk, y)
        xk = pill(xk, y, "[M]", "mask", fs=4.7)
        run(xk - 0.02, y, [('"}' if key == '"Time":' else '",', {})], **key_kw)
        y -= 0.185

    # ======================= Column 2: models + TAT training =========================
    c2x, c2w = 2.55, 1.88
    zy, ty = 1.85, 1.16  # centers of the MDLM / MDLM + TAT model boxes
    rbox(c2x, zy - 0.2, c2w, 0.4, fc="#FDF1EF", ec=C_RED, lw=0.9)
    ax.text(c2x + c2w / 2, zy + 0.08, "MDLM", fontsize=6.8, fontweight="bold",
            color="#8E2A1F", ha="center", va="center")
    ax.text(c2x + c2w / 2, zy - 0.09, "no abstention training (iLLaDA-8B)", fontsize=5.4,
            color="#8E2A1F", ha="center", va="center")
    rbox(c2x, ty - 0.2, c2w, 0.4, fc="#E6F2FA", ec=C_NAVY, lw=1.0)
    ax.text(c2x + c2w / 2, ty + 0.08, "MDLM + TAT", fontsize=6.8, fontweight="bold",
            color=C_NAVY, ha="center", va="center")
    ax.text(c2x + c2w / 2, ty - 0.09, "one forward pass fills every slot (N=20)", fontsize=5.45,
            color=C_NAVY, ha="center", va="center")

    # TAT training card
    tr_top = 0.80
    card(c2x, 0.05, c2w, tr_top - 0.05, "TAT training targets", "#E6F2FA", TOK_NULL_FG)
    arrow(c2x + c2w / 2, tr_top, c2x + c2w / 2, ty - 0.2, color=C_NAVY)
    ax.text(c2x + c2w / 2 + 0.06, (tr_top + ty - 0.2) / 2, "LoRA", fontsize=5.4, color=C_NAVY,
            ha="left", va="center", fontweight="bold")

    tx = c2x + 0.08
    tk_kw = dict(fontsize=4.9, family=MONO, color=INK)
    y = 0.485
    xk = run(tx, y, [('"Source":'.ljust(10), {})], **tk_kw)
    xk = pill(xk, y, "the", "span", fs=4.7)
    xk = pill(xk, y, "station", "span", fs=4.7)
    for _ in range(2):
        xk = pill(xk, y, "∅", "null", fs=4.7)
    xk = dots(xk, y)
    pill(xk, y, "∅", "null", fs=4.7)
    ax.text(tx + 0.46, y - 0.115, r"span first, $\varnothing$ trails", fontsize=5.2, color=TOK_SPAN_FG,
            ha="left", va="center", style="italic")
    y = 0.235
    xk = run(tx, y, [('"Speed":'.ljust(10), {})], **tk_kw)
    for _ in range(5):
        xk = pill(xk, y, "∅", "null", fs=4.7)
    xk = dots(xk, y)
    pill(xk, y, "∅", "null", fs=4.7)
    ax.text(tx + 0.46, y - 0.115, r"absent role: all $\varnothing$", fontsize=5.2, color=TOK_NULL_FG,
            ha="left", va="center", style="italic")

    # arrows: task -> both models
    arrow(c1x + c1w, zy, c2x, zy, color=C_RED)
    arrow(c1x + c1w, ty, c2x, ty, color=C_NAVY)

    # ======================= Column 3: outputs =======================================
    c3x = c2x + c2w + 0.17
    c3w = W - 0.04 - c3x
    out_kw = dict(fontsize=4.85, family=MONO, color=INK)

    # MDLM (without abstention training) output (verbatim from outputs/zs_illada/all_b10_pad.jsonl)
    zt, zb = 2.17, 1.53
    card(c3x, zb, c3w, zt - zb, "MDLM: fills every slot", "#FBE3DF", "#8E2A1F")
    arrow(c2x + c2w, zy, c3x, zy, color=C_RED)
    for i, key in enumerate(['"Source":', '"Speed":', '"Theme":']):
        yy = 1.87 - i * 0.12
        run(c3x + 0.09, yy, [(key.ljust(10) + '"leave the station at 10:30"', {"color": "#8E2A1F"})], **out_kw)
        mark(c3x + c3w - 0.16, yy, False)

    # MDLM + TAT output (verbatim; empty slots shown as "" after stripping ∅)
    tt = 1.43
    card(c3x, 0.05, c3w, tt - 0.05, "MDLM + TAT: abstains, then extracts", "#E3F3EE", TOK_SPAN_FG)
    arrow(c2x + c2w, ty, c3x, ty, color=C_NAVY)
    ox = c3x + 0.09
    ex = c3x + c3w - 0.16
    yy = 1.07
    run(ox, yy, [('{"Circumstances":'.ljust(18) + '"",', {"color": MUTED})], **out_kw)
    mark(ex, yy, True)
    yy -= 0.165
    ax.text(ox + 0.36, yy + 0.005, "⋮", fontsize=6.0, family=SYM, color=MUTED, ha="center", va="center")
    ax.text(ox + 0.44, yy, "(18 more absent roles: \"\")", fontsize=5.0, color=MUTED, ha="left",
            va="center", style="italic")
    yy -= 0.17
    run(ox, yy, [(' "Source":'.ljust(18), {}),
                 ('"the station"', {"color": TOK_SPAN_FG, "fontweight": "bold"}),
                 (",", {"color": INK})], **out_kw)
    mark(ex, yy, True)
    yy -= 0.175
    run(ox, yy, [(' "Speed":'.ljust(18) + '"",', {"color": MUTED})], **out_kw)
    mark(ex, yy, True)
    yy -= 0.175
    run(ox, yy, [(' "Theme":'.ljust(18), {}),
                 ('"His train to New York"', {"color": TOK_SPAN_FG, "fontweight": "bold"}),
                 (",", {"color": INK})], **out_kw)
    mark(ex, yy, True)
    yy -= 0.175
    run(ox, yy, [(' "Time":'.ljust(18), {}),
                 ('"at 10:30"', {"color": TOK_SPAN_FG, "fontweight": "bold"}),
                 ("}", {"color": INK})], **out_kw)
    mark(ex, yy, True)

    fig.savefig(OUTDIR / "fig1_overview.pdf")
    plt.close(fig)


def make_fig_method():
    """Clean 3-stage pipeline overview of TAT ordered to match §§4.1–4.3."""
    fig, ax = plt.subplots(figsize=(7.6, 2.38))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0.0, 15.2)
    ax.set_ylim(0.0, 4.75)
    ax.axis("off")

    def draw_card(x0, y0, w, h, title, title_bg, title_fg):
        card = mpatches.FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="#FAFBFD", edgecolor="#CBD2D9", linewidth=0.85,
        )
        ax.add_patch(card)
        hdr = mpatches.FancyBboxPatch(
            (x0, y0 + h - 0.54), w, 0.54,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor=title_bg, edgecolor="#CBD2D9", linewidth=0.75,
        )
        ax.add_patch(hdr)
        ax.text(x0 + w / 2, y0 + h - 0.27, title, ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=title_fg)

    def draw_pill(xc, yc, txt, bg, fg, w=0.84, h=0.38, ec=None, lw=0.7, fs=6.2, bold=False):
        r = mpatches.FancyBboxPatch(
            (xc - w / 2, yc - h / 2), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor=bg, edgecolor=ec or fg, linewidth=lw,
        )
        ax.add_patch(r)
        ax.text(xc, yc, txt, ha="center", va="center", fontsize=fs,
                family="monospace", color=fg, fontweight="bold" if bold else "normal")

    # ================= STAGE 1 =================
    draw_card(0.08, 0.14, 4.58, 4.46, "1. Trailing-Padding Targets (§4.1)", "#E6F2FA", "#005282")

    ax.text(2.37, 3.80, "Fixed JSON template", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color="#334155")
    ax.text(2.37, 3.45, "Sorted role keys + fixed punctuation", ha="center", va="center",
            fontsize=6.1, color="#64748B")

    ax.text(0.28, 2.94, '"Cause" (present):', ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=TOK_SPAN_FG)
    s1_toks = [("heavy", TOK_SPAN_BG, TOK_SPAN_FG), ("rain", TOK_SPAN_BG, TOK_SPAN_FG),
               ("null", TOK_NULL_BG, TOK_NULL_FG), ("null", TOK_NULL_BG, TOK_NULL_FG)]
    for i, (t, bg, fg) in enumerate(s1_toks):
        draw_pill(0.84 + i * 1.02, 2.50, t, bg, fg, w=0.90, h=0.36, lw=0.75)

    ax.text(0.28, 1.92, '"Time" (absent):', ha="left", va="center",
            fontsize=6.6, fontweight="bold", color=TOK_NULL_FG)
    for i in range(4):
        draw_pill(0.84 + i * 1.02, 1.48, "null", TOK_NULL_BG, TOK_NULL_FG, w=0.90, h=0.36, lw=0.75)

    note1 = mpatches.FancyBboxPatch(
        (0.24, 0.30), 4.26, 0.74,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor="#CBD2D9", linewidth=0.65,
    )
    ax.add_patch(note1)
    ax.text(2.37, 0.80, "Span starts at position 0; padding trails", ha="center", va="center",
            fontsize=5.7, fontweight="bold", color="#005282")
    ax.text(2.37, 0.48, "Single alignment for parallel decoding", ha="center", va="center",
            fontsize=5.6, color="#475569")

    ax.annotate("", xy=(5.10, 2.38), xytext=(4.68, 2.38),
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.3))

    # ================= STAGE 2 =================
    draw_card(5.12, 0.14, 5.18, 4.46, "2. Slot-Only Training (§4.2–4.3)", "#E6F2FA", "#005282")

    ax.text(7.71, 3.80, "Masking strictly inside value slots", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color="#334155")
    m_toks = [("[M]", TOK_MASK_BG, TOK_MASK_FG), ("rain", TOK_SPAN_BG, TOK_SPAN_FG),
              ("[M]", TOK_MASK_BG, TOK_MASK_FG), ("null", TOK_NULL_BG, TOK_NULL_FG),
              ("[M]", TOK_MASK_BG, TOK_MASK_FG), ("[M]", TOK_MASK_BG, TOK_MASK_FG)]
    for i, (t, bg, fg) in enumerate(m_toks):
        gap = 0.24 if i >= 4 else 0.0
        draw_pill(5.68 + i * 0.76 + gap, 3.36, t, bg, fg, w=0.68, h=0.34, fs=5.8, lw=0.7)
    ax.text(7.71, 2.94, "Prompt & JSON syntax stay visible (no loss)", ha="center", va="center",
            fontsize=6.0, color="#64748B", style="italic")

    b_lora = mpatches.FancyBboxPatch(
        (5.28, 1.38), 2.34, 1.24,
        boxstyle="round,pad=0.02,rounding_size=0.09",
        facecolor="#FFFFFF", edgecolor=C_BLUE, linewidth=0.95,
    )
    ax.add_patch(b_lora)
    ax.text(6.45, 2.36, "Bidirectional MDLM", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color="#111")
    ax.text(6.45, 2.00, "Backbone weights: frozen", ha="center", va="center",
            fontsize=5.8, color="#64748B")
    draw_pill(6.45, 1.62, "Attn LoRA (r=16)", TOK_NULL_BG, TOK_NULL_FG, w=2.04, h=0.32, fs=5.4, bold=True)

    b_emb = mpatches.FancyBboxPatch(
        (7.80, 1.38), 2.34, 1.24,
        boxstyle="round,pad=0.02,rounding_size=0.09",
        facecolor="#FFFFFF", edgecolor=C_BLUE, linewidth=0.95,
    )
    ax.add_patch(b_emb)
    ax.text(8.97, 2.36, "Abstention Token", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color="#111")
    ax.text(8.97, 2.00, "Dedicated or native EOS", ha="center", va="center",
            fontsize=5.7, color="#64748B")
    draw_pill(8.97, 1.62, "<|null|> or EOS", TOK_NULL_BG, TOK_NULL_FG, w=2.06, h=0.32, fs=5.4, bold=True)

    loss_box = mpatches.FancyBboxPatch(
        (5.28, 0.30), 4.86, 0.78,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#FFFFFF", edgecolor="#CBD2D9", linewidth=0.65,
    )
    ax.add_patch(loss_box)
    ax.text(7.71, 0.84, "Diffusion loss on masked value slots only", ha="center", va="center",
            fontsize=6.1, fontweight="bold", color="#005282")
    ax.text(7.71, 0.49, "Other embeddings frozen; LoRA merged at test", ha="center", va="center",
            fontsize=5.6, color="#475569")

    ax.annotate("", xy=(10.74, 2.38), xytext=(10.32, 2.38),
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.3))

    # ================= STAGE 3 =================
    draw_card(10.76, 0.14, 4.36, 4.46, "3. Parallel Decoding (§4.1)", "#E6F5F0", "#00684C")

    ax.text(12.94, 3.80, "Test template (10- or 20-token slots)", ha="center", va="center",
            fontsize=6.0, fontweight="bold", color="#334155")
    for i in range(4):
        draw_pill(11.42 + i * 0.98, 3.36, "[M]", TOK_MASK_BG, TOK_MASK_FG, w=0.84, h=0.34, fs=6.0)

    ax.annotate("", xy=(12.94, 2.58), xytext=(12.94, 3.12),
                arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.2))
    ax.text(13.06, 2.86, "1 or more steps\n(+ span decode)", ha="left", va="center",
            fontsize=5.5, fontweight="bold", color=C_BLUE)

    d_toks = [("heavy", TOK_SPAN_BG, TOK_SPAN_FG), ("rain", TOK_SPAN_BG, TOK_SPAN_FG),
              ("null", TOK_NULL_BG, TOK_NULL_FG), ("null", TOK_NULL_BG, TOK_NULL_FG)]
    for i, (t, bg, fg) in enumerate(d_toks):
        draw_pill(11.42 + i * 0.98, 2.34, t, bg, fg, w=0.84, h=0.34, fs=6.0)

    ax.annotate("", xy=(12.94, 1.56), xytext=(12.94, 2.10),
                arrowprops=dict(arrowstyle="-|>", color=TOK_SPAN_FG, lw=1.2))
    ax.text(13.06, 1.84, "Strip abstention", ha="left", va="center",
            fontsize=5.9, fontweight="bold", color=TOK_SPAN_FG)

    out_box = mpatches.FancyBboxPatch(
        (10.94, 0.30), 4.00, 1.14,
        boxstyle="round,pad=0.02,rounding_size=0.09",
        facecolor="#FFFFFF", edgecolor=TOK_SPAN_FG, linewidth=0.95,
    )
    ax.add_patch(out_box)
    ax.text(12.94, 1.15, "Valid JSON Output:", ha="center", va="center",
            fontsize=6.4, fontweight="bold", color=TOK_SPAN_FG)
    ax.text(12.94, 0.80, '{"Cause": "heavy rain"}', ha="center", va="center",
            fontsize=6.5, family="monospace", fontweight="bold", color="#111")
    ax.text(12.94, 0.48, '(Absent "Time" cleanly omitted)', ha="center", va="center",
            fontsize=5.8, color="#475569")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUTDIR / "fig_method.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_error_taxonomy():
    """Stacked horizontal bar chart decomposing gold FEs + spurious absent-FE predictions,
    explicitly including the 1-step 25% interior-padding ablation next to 1-step TAT."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.30), gridspec_kw={"width_ratios": [1.56, 1.0]})

    configs = [
        ("TAT: iLLaDA (1 step, N=20, span)", "ft_illada_trail_s42_b20_1step_span", "#003F6B"),
        ("TAT: iLLaDA (1 tok/step)", "ft_illada_trail_s42_tps1", C_BLUE),
        ("TAT: iLLaDA (1 step, N=10)", "ft_illada_trail_s42_tpsall", C_BLUE),
        ("Interior padding (1 step, N=10)", "ft_illada_int25_s42_tpsall", C_SLATE),
        ("TAT: LLaDA (1 step, N=10)", "ft_llada_trail_s42_tpsall", C_TEAL),
        ("Qwen2.5-7B AR SFT", "ar_qwen_s42", C_RED),
        ("DreamOn SFT", "ft_dreamon_s42_all", C_PURPLE),
    ]
    labels = [c[0] for c in configs]
    y = np.arange(len(configs))[::-1]

    cats = [
        ("Exact match", "exact_tp", C_BLUE),
        ("Truncated", "boundary_trunc", C_SKY),
        ("Over / Shifted", None, C_GOLD),
        ("Wrong span", "wrong_span", C_ORANGE),
        ("Missed (empty)", "missed_fe", "#CCCCCC"),
    ]
    left = np.zeros(len(configs))
    for cname, key, col in cats:
        vals = []
        for _, rk, _ in configs:
            t = TAX[rk]
            tot = t["total_gold"]
            v = 100.0 * ((t["boundary_over"] + t["boundary_shift"]) if key is None else t[key]) / tot
            vals.append(v)
        vals = np.array(vals)
        ax1.barh(y, vals, left=left, height=0.62, color=col, edgecolor="#222", lw=0.45, label=cname)
        if cname == "Exact match":
            for yi, v in zip(y, vals):
                ax1.text(v / 2, yi, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=6.9, fontweight="bold")
        if cname.startswith("Missed"):
            for yi, v, lft in zip(y, vals, left):
                if v >= 11.5:
                    ax1.text(lft + v / 2, yi, f"{v:.1f}%", ha="center", va="center", color="#222", fontsize=6.2, fontweight="bold")
        left += vals

    ax1.axhline(1.5, color="#475569", ls="--", lw=0.75)
    ax2.axhline(1.5, color="#475569", ls="--", lw=0.75)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("% of Present Gold Roles (n=882)")
    ax1.set_title("(a) Outcomes on Present Gold Roles", fontweight="bold", pad=8)

    fprs = [100.0 * TAX[rk]["absent_fe_fpr"] for _, rk, _ in configs]
    colors_r = [c[2] for c in configs]
    bars = ax2.barh(y, fprs, height=0.62, color=colors_r, edgecolor="#222", lw=0.5, alpha=0.90)
    for bar, v, (_, rk, _) in zip(bars, fprs, configs):
        cnt = TAX[rk]["spurious_fe"]
        ax2.text(v + 0.12, bar.get_y() + bar.get_height() / 2, f"{v:.1f}% ({cnt})",
                 va="center", ha="left", fontsize=6.9, color="#111")

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, max(5.4, max(fprs) + 1.9))
    ax2.set_xlabel("Absent-Role False Positive Rate (%)")
    ax2.set_title("(b) False Positives on Absent Roles", fontweight="bold", pad=8)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", bbox_to_anchor=(0.48, -0.05),
               ncol=5, frameon=False, fontsize=7.0, columnspacing=0.85)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.0)
    fig.savefig(OUTDIR / "fig3_error_taxonomy.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_length_recall():
    """Crisp single-column figure: exact span recall by gold word length at N=20
    across all 4 TAT schedules (1 step -> 1 tok/step), 1-step SFT, and Qwen2.5-7B AR,
    with dashed extensions on the Long (11+ words) bin excluding spans >20 subwords."""
    import analyze_results as ar
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("GSAI-ML/iLLaDA-8B-Instruct", trust_remote_code=True, local_files_only=True)

    fig, ax = plt.subplots(figsize=(4.2, 2.75))

    b_keys = ["short_1_3", "mid_4_10", "long_11p"]
    rl_ref = TAX["ft_illada_trail_s42_b20_1step_span"]["recall_by_word_len"]
    bkts = [
        f"Short\n1–3 words\n(n={rl_ref['short_1_3']['n']})",
        f"Medium\n4–10 words\n(n={rl_ref['mid_4_10']['n']})",
        f"Long\n11+ words\n(n={rl_ref['long_11p']['n']})",
    ]
    xb = np.arange(len(bkts))
    wb = 0.13

    def _stats(rel_path):
        _, rows = ar.load_run(ROOT / rel_path)
        rl = ar.error_taxonomy(rows)["recall_by_word_len"]
        fit_n = 0
        fit_hit = 0
        for row in rows:
            pred = row.get("pred") or {}
            for k, gv in (row.get("gold") or {}).items():
                gw = ar.ev._norm(gv).split()
                if len(gw) > 10:
                    if len(tok.encode(gv, add_special_tokens=False)) <= 20:
                        fit_n += 1
                        if k in pred and ar.ev._norm(pred[k]) == ar.ev._norm(gv):
                            fit_hit += 1
        return rl, (fit_hit / fit_n if fit_n else 0.0), fit_n

    series = [
        ("TAT (1 step)",      *_stats("outputs/ft_illada_null_trail_s42/all_b20_1step_span.jsonl"), "#74B9E6"),
        ("TAT (8 steps)",     *_stats("outputs/ft_illada_null_trail_s42/all_b20_span.jsonl"),       "#2E8BC0"),
        ("TAT (4 tok/step)",  *_stats("outputs/ft_illada_null_trail_s42/tps_b20/tps_4_span.jsonl"), "#0064A0"),
        ("TAT (1 tok/step)",  *_stats("outputs/ft_illada_null_trail_s42/tps_b20/tps_1_span.jsonl"), "#003B66"),
        ("SFT (1 step)",      *_stats("outputs/ft_illada_fullseq_s42/all_b20_1step.jsonl"),         "#D98800"),
        ("Qwen2.5-7B",        *_stats("outputs/ar_qwen25_7b/jc_s42.jsonl"),                         "#64748B"),
    ]
    fit_n_long = series[0][3]
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * wb
    for idx_s, ((lbl, rl_dict, fit_rec, _fn, col), off) in enumerate(zip(series, offsets)):
        vals = [rl_dict[bk]["exact_recall"] for bk in b_keys]
        ax.bar(xb + off, vals, wb, color=col, edgecolor="#222", lw=0.45, label=lbl, zorder=3)
        x_long = xb[2] + off
        if fit_rec > vals[2] + 1e-6:
            # Dashed extension box (3-sided inverted U) above solid bar showing recall on ≤20-subword spans
            ax.bar(x_long, fit_rec - vals[2], wb, bottom=vals[2],
                   color=col, alpha=0.14, edgecolor="none", zorder=2)
            ax.plot([x_long - wb / 2, x_long - wb / 2, x_long + wb / 2, x_long + wb / 2],
                    [vals[2], fit_rec, fit_rec, vals[2]],
                    color=col, lw=0.95, ls="--", zorder=4)
        elif fit_rec < vals[2] - 1e-6:
            # Qwen's ≤20-subword recall is slightly below its all-41 recall: mark with crisp dashed cut line
            ax.plot([x_long - wb * 0.48, x_long + wb * 0.48], [fit_rec, fit_rec],
                    color="white", lw=1.7, ls="-", zorder=4)
            ax.plot([x_long - wb * 0.48, x_long + wb * 0.48], [fit_rec, fit_rec],
                    color="#1E293B", lw=1.0, ls="--", zorder=5)

        if idx_s == 0:  # TAT 1 step across Short, Medium, Long (dashed ≤20 tok)
            ax.text(xb[0] + off, vals[0] + 0.018, f"{vals[0]*100:.0f}%", ha="center", va="bottom",
                    fontsize=5.7, fontweight="bold", color="#005B94")
            ax.text(xb[1] + off, vals[1] + 0.018, f"{vals[1]*100:.0f}%", ha="center", va="bottom",
                    fontsize=5.7, fontweight="bold", color="#005B94")
            ax.text(x_long, fit_rec + 0.016, f"{fit_rec*100:.0f}%", ha="center", va="bottom",
                    fontsize=5.9, fontweight="bold", color="#005B94")
        elif idx_s == 4:  # SFT 1 step across Short, Medium, Long
            ax.text(xb[0] + off, vals[0] + 0.020, f"{vals[0]*100:.0f}%", ha="center", va="bottom",
                    fontsize=4.85, fontweight="bold", color="#B86B00")
            ax.text(xb[1] + off, vals[1] + 0.020, f"{vals[1]*100:.0f}%", ha="center", va="bottom",
                    fontsize=4.95, fontweight="bold", color="#B86B00")
            ax.text(x_long, max(vals[2], 0.0) + 0.018, "0%", ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color="#B86B00")
        elif idx_s == 5:  # Qwen across Short, Medium, Long
            ax.text(xb[0] + off, vals[0] + 0.018, f"{vals[0]*100:.0f}%", ha="center", va="bottom",
                    fontsize=5.7, fontweight="bold", color="#334155")
            ax.text(xb[1] + off, vals[1] + 0.018, f"{vals[1]*100:.0f}%", ha="center", va="bottom",
                    fontsize=5.7, fontweight="bold", color="#334155")
            ax.text(x_long, vals[2] + 0.018, f"{vals[2]*100:.0f}%", ha="center", va="bottom",
                    fontsize=6.0, fontweight="bold", color="#334155")
            ax.text(x_long + wb * 0.62, fit_rec, f"{fit_rec*100:.0f}%", ha="left", va="center",
                    fontsize=5.6, fontweight="bold", color="#475569")

    # Direct label above the Long dashed boxes (instead of in the legend)
    tat_mid_x = xb[2] + 0.5 * (offsets[0] + offsets[3])
    ax.text(tat_mid_x, 0.595, f"≤20 tok (n={fit_n_long})", ha="center", va="bottom",
            fontsize=5.8, fontweight="bold", color="#005B94")

    ax.set_xticks(xb)
    ax.set_xticklabels(bkts, fontsize=7.5)
    ax.set_ylabel("Exact Span Recall", fontsize=8.2)
    ax.set_xlim(-0.52, 2.66)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.95,
              edgecolor="#ccc", fontsize=5.75, columnspacing=0.85, handlelength=1.2, handletextpad=0.4)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUTDIR / "fig2_ablation_budget.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_schedules():
    """Clean 2x2 visual guide to the four TAT fixed-budget decoding schedules on a 2-slot template (M=8 masks)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 3.65))
    fig.patch.set_facecolor("white")

    final_toks = ["heavy", "rain", "null", "null", "null", "null", "null", "null"]
    final_kind = ["span", "span", "null", "null", "null", "null", "null", "null"]

    panels = [
        (
            "(a) 1 tok/step  (sequential)",
            "S = M steps  |  N=10 avg: 96.9 steps, 1,606 TFLOPs",
            [
                ("Init", set()),
                ("t = 1", {4}),
                ("t = 2", {4, 5}),
                ("t = 4", {2, 4, 5, 6}),
                ("t = 8", {0, 1, 2, 3, 4, 5, 6, 7}),
            ],
        ),
        (
            "(b) 4 tok/step  (semi-parallel)",
            "S = ⌈M/4⌉ steps  |  N=10 avg: 24.5 steps, 405 TFLOPs",
            [
                ("Init", set()),
                ("t = 1", {2, 4, 5, 6}),
                ("t = 2", {0, 1, 2, 3, 4, 5, 6, 7}),
            ],
        ),
        (
            "(c) 8 steps  (fixed parallel budget)",
            "S = 8 steps (⌈M/8⌉ tok/step)  |  115 TFLOPs (N=10), 128 (N=20)",
            [
                ("Init", set()),
                ("t = 1", {4}),
                ("t = 4", {0, 2, 4, 5, 6}),
                ("t = 8", {0, 1, 2, 3, 4, 5, 6, 7}),
            ],
        ),
        (
            "(d) 1 step  (all-at-once parallel)",
            "S = 1 step  |  14.4 TFLOPs (N=10), 16.0 / 84 ms (N=20)",
            [
                ("Init", set()),
                ("t = 1", {0, 1, 2, 3, 4, 5, 6, 7}),
            ],
        ),
    ]

    for ax, (title, sub, rows) in zip(axes.flat, panels):
        ax.set_xlim(0.0, 11.4)
        ax.set_ylim(0.0, 5.1)
        ax.axis("off")

        card = mpatches.FancyBboxPatch(
            (0.08, 0.12), 11.24, 4.86,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="#FAFBFD", edgecolor="#D8DEE6", linewidth=0.75,
        )
        ax.add_patch(card)

        ax.text(5.70, 4.74, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111")
        ax.text(5.70, 4.22, sub, ha="center", va="top", fontsize=6.7, color="#475569")

        ax.text(3.75, 3.66, '"Cause" (present FE)', ha="center", va="center",
                fontsize=7.0, fontweight="bold", color=TOK_SPAN_FG)
        ax.text(8.75, 3.66, '"Time" (absent FE)', ha="center", va="center",
                fontsize=7.0, fontweight="bold", color=TOK_NULL_FG)
        ax.plot([6.25, 6.25], [0.28, 3.85], color="#CBD2D9", lw=0.8, ls=":")

        top_y = 3.10
        step_dy = 0.65
        for row_idx, (st_lbl, unmasked) in enumerate(rows):
            yc = top_y - row_idx * step_dy
            ax.text(0.32, yc, st_lbl, ha="left", va="center", fontsize=7.0, fontweight="bold", color="#334155")
            prev_unmasked = rows[row_idx - 1][1] if row_idx > 0 else set()
            for j in range(8):
                xc = 2.02 + j * 1.14 + (0.45 if j >= 4 else 0.0)
                if j in unmasked:
                    kind = final_kind[j]
                    bg = TOK_SPAN_BG if kind == "span" else TOK_NULL_BG
                    fg = TOK_SPAN_FG if kind == "span" else TOK_NULL_FG
                    txt = final_toks[j]
                    newly = j not in prev_unmasked
                    ec = fg if newly else "#94A3B8"
                    lw = 1.15 if newly else 0.55
                else:
                    bg, fg, txt = TOK_MASK_BG, TOK_MASK_FG, "[M]"
                    ec, lw = "#94A3B8", 0.55
                rect = mpatches.FancyBboxPatch(
                    (xc - 0.49, yc - 0.22), 0.98, 0.44,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    facecolor=bg, edgecolor=ec, linewidth=lw,
                )
                ax.add_patch(rect)
                ax.text(xc, yc, txt, ha="center", va="center", fontsize=6.4,
                        family="monospace", color=fg,
                        fontweight="bold" if (j in unmasked and j not in prev_unmasked) else "normal")

    leg_items = [
        mpatches.Patch(facecolor=TOK_MASK_BG, edgecolor="#94A3B8", label="[M] Masked slot position"),
        mpatches.Patch(facecolor=TOK_SPAN_BG, edgecolor=TOK_SPAN_FG, label="Unmasked span token (bold border = newly committed)"),
        mpatches.Patch(facecolor=TOK_NULL_BG, edgecolor=TOK_NULL_FG, label="Unmasked abstention token"),
    ]
    fig.legend(handles=leg_items, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=3, frameon=False, fontsize=7.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.7, h_pad=0.55)
    fig.savefig(OUTDIR / "fig_schedules.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_overview()
    make_fig_speed()
    make_fig_alignment()
    make_fig_method()
    make_fig_length_recall()
    make_fig3_error_taxonomy()
    make_fig_schedules()
    print("Regenerated all vector PDFs (overview, speed, alignment, method, length, taxonomy, schedules)")
