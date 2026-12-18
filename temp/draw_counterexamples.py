#!/usr/bin/env python3
"""三条例外：答案第一格的正确来源，和赢家里更早的同色格。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
from export_mtm_csv import split_canvas, find_output_subgrid
from seeds.common import show_colored_grid

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RGB = {
    0: (0, 0, 0), 1: (0, 116, 217), 2: (255, 65, 54), 3: (46, 204, 64),
    4: (255, 220, 0), 5: (160, 160, 160), 6: (240, 18, 190), 7: (255, 133, 27),
    8: (127, 219, 255), 9: (135, 12, 37), 10: (255, 255, 255),
}
IDS = ("move_to_match_0011", "move_to_match_0018", "move_to_match_0051")


def ink(value: int) -> str:
    r, g, b = RGB[value]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def winner_of(ex):
    cands, _query = split_canvas(ex["input"])
    for name, grid in zip("ABC", cands):
        hits = find_output_subgrid(grid, ex["output"])
        if len(hits) == 1:
            return name, hits[0], cands
    raise RuntimeError("no unique winner")


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    gap, sep, height, width, out_w = 2, 1, 3, 13, 2
    total_w = width + sep + out_w
    total_h = (height + gap) * len(IDS) - gap
    board = np.full((total_h, total_w), 10, dtype=int)
    notes = []
    for i, tid in enumerate(IDS):
        ex = challenges[tid]["train"][0]
        name, origin, cands = winner_of(ex)
        top = i * (height + gap)
        board[top:top + height, :width] = np.array(ex["input"], dtype=int)
        out = np.array(ex["output"], dtype=int)
        board[top:top + out.shape[0], width + sep:width + sep + out.shape[1]] = out
        digit = int(ex["output"][0][0])
        grid = cands["ABC".index(name)]
        first = next((r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if int(v) == digit)
        start = {"A": 0, "B": 4, "C": 8}[name]
        global_first = next(
            (n, r, c)
            for n, g in zip("ABC", cands)
            for r, row in enumerate(g)
            for c, v in enumerate(row)
            if int(v) == digit
        )
        notes.append({
            "title": tid.replace("move_to_match_", ""),
            "top": top,
            "digit": digit,
            "winner": name,
            "source": (top + origin[0], start + origin[1]),
            "early": (top + first[0], start + first[1]),
            "global": (top + global_first[1], {"A": 0, "B": 4, "C": 8}[global_first[0]] + global_first[2]),
            "looking": (top, width + sep),
        })

    fig, ax = plt.subplots(figsize=(12.2, 8.2))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(c + 0.5, r + 0.5, str(value), ha="center", va="center", fontsize=12, color=ink(value), fontproperties=FONT, zorder=3)

    def box(pos, color):
        ax.add_patch(Rectangle((pos[1] + 0.04, pos[0] + 0.04), 0.92, 0.92, fill=False, edgecolor=color, linewidth=2.6, zorder=4))

    for note in notes:
        ax.text(-0.2, note["top"] + 1.5, note["title"], ha="right", va="center", fontsize=11, fontproperties=FONT)
        box(note["looking"], "#111111")
        box(note["source"], "#0B6E4F")
        box(note["early"], "#9B1D20")
        if note["global"] != note["early"]:
            box(note["global"], "#8A8175")
    handles = [
        Rectangle((0, 0), 1, 1, fill=False, edgecolor="#111111", linewidth=2.4),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor="#0B6E4F", linewidth=2.4),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor="#9B1D20", linewidth=2.4),
        Rectangle((0, 0), 1, 1, fill=False, edgecolor="#8A8175", linewidth=2.4),
    ]
    ax.legend(
        handles,
        ["答案正在看的这一格", "正确来源", "这张候选里更早的同色格，头看这里", "三张候选里最先出现的同色格，头不看这里"],
        loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, prop=FONT,
    )
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 12.5), ("Output", 14.5)):
        ax.text(x, -0.85, text, ha="center", va="bottom", fontsize=11, fontproperties=FONT)
    ax.set_xlim(-1.8, total_w + 0.3)
    ax.set_ylim(total_h + 0.55, -1.35)
    ax.set_title("三条例外。红框是头看的格子，绿框才是正确来源", fontproperties=FONT, fontsize=13, pad=8)
    fig.tight_layout()
    out = ROOT / "temp/counterexamples.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)
    for note in notes:
        print(note["title"], "digit", note["digit"], "winner", note["winner"], "source", note["source"], "early", note["early"], "global", note["global"])


if __name__ == "__main__":
    main()
