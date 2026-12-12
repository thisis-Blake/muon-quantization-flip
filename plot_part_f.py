#!/usr/bin/env python3
"""Generate clean, metadata-stripped publication figure for Part F
(`Moonlight-16B-A3B` vs. `DeepSeek-V2-Lite`, 5.7T-token production MLA-MoE audit).
"""

from __future__ import annotations

import io
import json
import os
import struct
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
PART_F_JSON = REPO_ROOT / "results" / "part_f_moonlight_vs_deepseek_v2_lite.json"
OUT_PNG = REPO_ROOT / "results" / "part_f_moonlight_vs_deepseek_v2_lite.png"

C_MUON_WIN = "#1b7f79"
C_ADAM_WIN = "#c84b31"
C_ADAM_BAR = "#3d6d99"
C_MUON_BAR = "#d97736"
C_INK = "#1e242c"
C_MUTED = "#556070"
C_GRID = "#e2e7ef"
C_BG_TOP = "#fdf4f2"
C_BG_BOT = "#eef8f7"


def strip_png_metadata(png_bytes: bytes) -> bytes:
    sig = png_bytes[:8]
    assert sig == b"\x89PNG\r\n\x1a\n"
    forbidden = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}
    out = bytearray(sig)
    pos = 8
    while pos + 12 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if ctype not in forbidden:
            out.extend(png_bytes[pos:chunk_end])
        pos = chunk_end
    return bytes(out)


def save_clean_png(fig: plt.Figure, out_path: Path, dpi: int = 220) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", edgecolor="none")
    clean = strip_png_metadata(buf.getvalue())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(clean)
    print(f"Wrote {out_path} ({len(clean):,} bytes, metadata stripped)")


def make_part_f_figure() -> None:
    d = json.loads(PART_F_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cfd7e3",
        "axes.linewidth": 0.9,
        "text.color": C_INK,
        "axes.labelcolor": C_INK,
        "xtick.color": C_MUTED,
        "ytick.color": C_INK,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.4, 6.8),
        gridspec_kw={"width_ratios": [1.30, 1.0], "wspace": 0.28},
    )
    fig.patch.set_facecolor("white")

    # ── Panel A: Diverging log2(Moonlight KLD / DeepSeek-V2-Lite KLD) ──
    gg = d["cross_model_gguf_summary"]["gguf_kld_ratios"]
    pt = d["cross_model_pytorch_summary"]

    def _pt_ratio(scheme: str, corpus: str = "wiki") -> float:
        v = pt[scheme][corpus]
        return v["moonlight_kld"] / v["deepseek_kld"]

    rows = [
        ("llama.cpp Q2_K + imatrix (Wiki)", gg["q2k"]["wiki"]["imat"]["moonlight_over_deepseek_ratio"]),
        ("llama.cpp Q4_K_M + imatrix (Wiki)", gg["q4km"]["wiki"]["imat"]["moonlight_over_deepseek_ratio"]),
        ("llama.cpp IQ3_S + imatrix (Wiki)", gg["iq3s"]["wiki"]["imat"]["moonlight_over_deepseek_ratio"]),
        ("llama.cpp Q3_K_S + imatrix (Wiki)", gg["q3ks"]["wiki"]["imat"]["moonlight_over_deepseek_ratio"]),
        ("PyTorch W4A16_g32 (Wiki)", _pt_ratio("W4A16_asym_g32", "wiki")),
        # Bottom block: Datacenter activation / joint quantization
        ("PyTorch W8A8_tok (Wiki)", _pt_ratio("W8A8_tok", "wiki")),
        ("PyTorch W8A8_tok (Code)", _pt_ratio("W8A8_tok", "code")),
        ("PyTorch W4A4_tok (Wiki)", _pt_ratio("W4A4_tok", "wiki")),
        ("PyTorch W16A4_tok (Wiki)", _pt_ratio("W16A4_tok", "wiki")),
        ("PyTorch W4A4_tok (Code)", _pt_ratio("W4A4_tok", "code")),
    ]
    y_pos = [9.8, 8.8, 7.8, 6.8, 5.8, 4.0, 3.0, 2.0, 1.0, 0.0]

    ax1.axhspan(5.15, 10.75, color=C_BG_TOP, alpha=0.85, zorder=0)
    ax1.axhspan(-0.70, 4.75, color=C_BG_BOT, alpha=0.90, zorder=0)
    ax1.axhline(4.95, color="#b8c4d4", linewidth=1.1, linestyle="--", zorder=2)
    ax1.axvline(0.0, color=C_INK, linewidth=1.3, zorder=3)

    ax1.text(
        0.18, 10.42, "WEIGHT-ONLY: llama.cpp (+imatrix) & W4A16",
        fontsize=8.3, fontweight="bold", color=C_ADAM_WIN, va="center", ha="left", zorder=4,
    )
    ax1.text(
        -0.18, 4.48, "DATACENTER: Per-Token Activation Quant",
        fontsize=8.3, fontweight="bold", color=C_MUON_WIN, va="center", ha="right", zorder=4,
    )

    for (label, ratio), y in zip(rows, y_pos):
        val = float(np.log2(ratio))
        color = C_ADAM_WIN if val > 0 else C_MUON_WIN
        ax1.barh(y, val, height=0.60, color=color, alpha=0.90, zorder=3)
        if val > 0:
            callout = f"DeepSeek wins {ratio:.1f}×"
            ax1.text(val + 0.14, y, callout, va="center", ha="left", fontsize=8.6, fontweight="bold", color=C_ADAM_WIN, zorder=5)
        else:
            callout = f"Moonlight wins {1.0/ratio:.1f}×"
            ax1.text(val - 0.14, y, callout, va="center", ha="right", fontsize=8.6, fontweight="bold", color=C_MUON_WIN, zorder=5)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.7)
    ax1.set_ylim(-0.8, 10.9)
    ax1.set_xlim(-7.7, 5.3)
    xticks = [-4, -3, -2, -1, 0, 1, 2]
    xtick_labels = ["16×\nMoonlight", "8×", "4×", "2×", "Tie\n(1×)", "2×", "4×\nDeepSeek"]
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xtick_labels, fontsize=8.4)
    ax1.xaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=1)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlabel("Relative Quantization KLD Ratio (log₂ scale; further from Tie = larger win)", fontsize=8.6, color=C_MUTED, labelpad=6)
    ax1.set_title(
        "A. 180° Flip at 16B / 5.7T Production Scale (Hybrid Muon, No SSNorm)",
        fontsize=10.6, fontweight="bold", pad=12, loc="left", color=C_INK,
    )

    # ── Panel B: llama.cpp --imatrix Blinding on Real 16B MoEs ──
    bl = d["cross_model_gguf_summary"]["imatrix_blinding_comparison"]
    cats = [
        "Q2_K\n(Wiki)",
        "IQ3_S\n(Wiki)",
        "Q3_K_S\n(Wiki)",
        "Q4_K_M\n(Wiki)",
        "Q4_K_M\n(Code)",
    ]
    pairs = [("q2k", "wiki"), ("iq3s", "wiki"), ("q3ks", "wiki"), ("q4km", "wiki"), ("q4km", "code")]
    ds_gains = [bl[q][c]["deepseek_imat_reduction_pct"] for q, c in pairs]
    ml_gains = [bl[q][c]["moonlight_imat_reduction_pct"] for q, c in pairs]
    ratios = [bl[q][c]["blinding_ratio_ds_over_ml"] for q, c in pairs]

    x = np.arange(len(cats))
    w = 0.35
    b1 = ax2.bar(x - w / 2, ds_gains, width=w, color=C_ADAM_BAR, label="DeepSeek-V2-Lite (5.7T AdamW)", zorder=3)
    b2 = ax2.bar(x + w / 2, ml_gains, width=w, color=C_MUON_BAR, label="Moonlight-16B-A3B (5.7T Muon)", zorder=3)

    for rect, v in zip(b1, ds_gains):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"-{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_ADAM_BAR)
    for rect, v in zip(b2, ml_gains):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"-{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_MUON_BAR)

    # Highlight Q4_K_M blinding badges cleanly
    for xi, (q, c), r in zip(x, pairs, ratios):
        badge_y = max(ds_gains[xi], ml_gains[xi]) + 11.5
        ax2.text(
            xi, badge_y, f"{r:.1f}× blinder",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_ADAM_WIN,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#fdf4f2", edgecolor="#e8bdb3", linewidth=0.8),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_ylim(0, 126)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Error Cut by llama.cpp --imatrix (%)", fontsize=9.2, color=C_INK)
    ax2.yaxis.grid(True, color=C_GRID, linewidth=0.8, zorder=1)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#d5dde8", fontsize=8.1)

    ax2.text(
        0.98, 0.77,
        "Actual .imatrix.gguf E[x²] max/med:\n• attn_q / kv_a: 5,623 → 7.0 (808×↓)\n• routed_gate/up: 182 → 7.4 (24.5×↓)\n• post_ln2 kurt: 22.9 → 0.02 (1,146×↓)",
        transform=ax2.transAxes, fontsize=7.8, color=C_INK, ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#f6f8fb", edgecolor="#cfd8e4", linewidth=0.9),
    )

    ax2.set_title(
        "B. Hybrid Muon Still Blinds --imatrix (Up to 14×)",
        fontsize=10.1, fontweight="bold", pad=12, loc="left", color=C_INK,
    )

    fig.suptitle(
        "5.7T-Token Production Confirmation: Moonlight-16B-A3B (Muon) vs. DeepSeek-V2-Lite (AdamW)",
        fontsize=13.2, fontweight="bold", y=0.975, color=C_INK,
    )
    fig.text(
        0.5, 0.014,
        "Real-world production confirmation (shared 27-layer 16B-A3B MLA-MoE architecture & 5.7T budget; distinct pretraining corpora). llama.cpp v1.1.1 (16,320 tok) & PyTorch streaming W/A (8,160 tok).",
        ha="center", fontsize=8.0, color=C_MUTED,
    )
    fig.subplots_adjust(left=0.205, right=0.985, top=0.85, bottom=0.12)
    save_clean_png(fig, OUT_PNG)
    plt.close(fig)


if __name__ == "__main__":
    make_part_f_figure()
