#!/usr/bin/env python3
"""把示例2锁定第 K 格的归因链画在 move_to_match_0027 上。

只画两条注意力：示例2的 query 末格看示例1的 query 末格，再看本例第 K 格。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects as pe
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as MPath

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))

from export_mtm_csv import split_canvas
from seeds.common import show_colored_grid

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RGB = {
    0: (0, 0, 0), 1: (0, 116, 217), 2: (255, 65, 54), 3: (46, 204, 64),
    4: (255, 220, 0), 5: (160, 160, 160), 6: (240, 18, 190), 7: (255, 133, 27),
    8: (127, 219, 255), 9: (135, 12, 37), 10: (255, 255, 255),
}


def ink(value: int) -> str:
    r, g, b = RGB[value]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    task = challenges["move_to_match_0027"]
    # prepare 已核对：这题 F=2，K=8。赢家由 output 子块唯一对上。
    k_index = 8
    examples = []
    for ex in task["train"][:2]:
        cands, query = split_canvas(ex["input"])
        query_flat = [int(v) for row in query for v in row]
        examples.append({"canvas": ex["input"], "output": ex["output"], "query": query_flat, "cands": cands})

    height, gap = 3, 2
    width = len(examples[0]["canvas"][0])
    out_w = 2
    sep = 1
    out_col = width + sep
    total_w = out_col + out_w
    total_h = height * 2 + gap
    board = np.full((total_h, total_w), 10, dtype=int)
    for i, ex in enumerate(examples):
        top = i * (height + gap)
        board[top : top + height, :width] = np.array(ex["canvas"], dtype=int)
        out = np.array(ex["output"], dtype=int)
        board[top : top + out.shape[0], out_col : out_col + out.shape[1]] = out
        ex["top"] = top

    fig, ax = plt.subplots(figsize=(14.2, 8.2))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(
                c + 0.5, r + 0.5, str(value), ha="center", va="center",
                fontsize=12, color=ink(value), fontproperties=FONT, zorder=3,
            )

    purple = "#5B2C6F"
    red = "#8C1D18"
    gray = "#5C6570"

    def stroke(patch, lw):
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.6, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, color, lw=2.2):
        verts = [(x, y) for x, y in points]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        patch = FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=13, linewidth=lw,
            color=color, zorder=4, clip_on=False,
        )
        stroke(patch, lw)

    def box(col, row, color, lw=1.8):
        rect = Rectangle((col, row), 1, 1, fill=False, edgecolor=color, linewidth=lw, zorder=5, clip_on=False)
        stroke(rect, lw)

    def tag(col, row, text, color, dx=0.78, dy=0.18):
        ax.text(
            col + dx, row + dy, text, ha="center", va="center", fontsize=8, color=color,
            fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
        )

    # 示例2 query 末格在右下，第 K 格是赢家 B 的右下角。另一个 3 在 C 的下排中间。
    q1 = (14.5, 2.5)
    q2 = (14.5, 7.5)
    k_cell = (6.5, 7.5)
    route([q2, (14.5, 8.65), (6.5, 8.65), k_cell], red)
    route([q2, (18.55, 7.5), (18.55, 2.5), q1], purple)
    box(6, 7, red, 2.2)
    box(9, 7, gray, 1.4)
    tag(14, 2, "末", purple)
    tag(14, 7, "末", purple)
    tag(6, 7, "K", red)
    tag(9, 7, "同色", gray, dx=0.5, dy=0.82)

    for i, title in enumerate(("示例 1　赢家 C", "示例 2　赢家 B")):
        ax.text(-0.25, i * (height + gap) + 1.5, title, ha="right", va="center", fontsize=12, fontproperties=FONT)
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 13.5), ("Output", 16.5)):
        ax.text(x, -0.55, text, ha="center", va="bottom", fontsize=12, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=2.2, color=purple),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=2.2, color=red),
    ]
    ax.legend(
        handles,
        [
            "示例2 query 末格 → 示例1 query 末格　(41,14) (42,48) (42,51)",
            "示例2 query 末格 → 本例第 K 格　(45,11) (45,8) (45,13) (45,9)，(48,3) 收尖",
        ],
        loc="upper center", bbox_to_anchor=(0.46, -0.02), ncol=1, frameon=False, prop=FONT,
    )
    ax.set_xlim(-2.6, total_w + 1.9)
    ax.set_ylim(total_h + 1.15, -1.7)
    ax.set_title("move_to_match_0027　示例2锁定第 K 格", fontproperties=FONT, fontsize=14, pad=12)
    fig.tight_layout()
    out = ROOT / "temp/chain_0027.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)
    print("q", examples[0]["query"], examples[1]["query"])
    print("k cell value", examples[1]["cands"][1][2][2], "other", examples[1]["cands"][2][2][1])


if __name__ == "__main__":
    main()
