#!/usr/bin/env python3
"""按归因把 move_to_match_0000 的注意力重画清楚。

箭头从发出关注的格子指向被看到的格子。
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

from seeds.common import show_colored_grid

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RGB = {
    0: (0, 0, 0), 1: (0, 116, 217), 2: (255, 65, 54), 3: (46, 204, 64),
    4: (255, 220, 0), 5: (160, 160, 160), 6: (240, 18, 190), 7: (255, 133, 27),
    8: (127, 219, 255), 9: (135, 12, 37), 10: (255, 255, 255),
}
PURPLE, RED, GREEN, ORANGE = "#5B2C6F", "#8C1D18", "#1B7A3A", "#C46B00"


def ink(value: int) -> str:
    r, g, b = RGB[value]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    gold = solutions["move_to_match_0000"][0]
    examples = [
        ("示例 1　赢家 C", task["train"][0]["input"], task["train"][0]["output"], 8),
        ("示例 2　赢家 A", task["train"][1]["input"], task["train"][1]["output"], 0),
        ("示例 3　赢家 B", task["train"][2]["input"], task["train"][2]["output"], 4),
        ("问题　赢家 C", task["test"][0]["input"], gold, 8),
    ]
    height, gap = 3, 3
    width = 14
    out_col = width + 1
    total_w = out_col + 2
    total_h = height * 4 + gap * 3
    board = np.full((total_h, total_w), 10, dtype=int)
    for i, (_title, canvas, output, _start) in enumerate(examples):
        top = i * (height + gap)
        board[top : top + height, :width] = np.array(canvas, dtype=int)
        out = np.array(output, dtype=int)
        board[top : top + out.shape[0], out_col : out_col + out.shape[1]] = out

    fig, ax = plt.subplots(figsize=(13.6, 16.2))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(c + 0.5, r + 0.5, str(value), ha="center", va="center", fontsize=11, color=ink(value), fontproperties=FONT, zorder=3)

    def stroke(patch, lw):
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.4, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, color, lw=2.0, dashed=False):
        verts = [(x, y) for x, y in points]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        patch = FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=12, linewidth=lw, color=color,
            linestyle=(0, (4, 2)) if dashed else "-", zorder=4, clip_on=False,
        )
        stroke(patch, lw)

    def box(col, row, color, lw=1.8):
        rect = Rectangle((col, row), 1, 1, fill=False, edgecolor=color, linewidth=lw, zorder=5, clip_on=False)
        stroke(rect, lw)

    def tag(col, row, text, color):
        ax.text(
            col + 0.78, row + 0.18, text, ha="center", va="center", fontsize=7.5, color=color,
            fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )

    def center(col, row):
        return col + 0.5, row + 0.5

    # 第 K 格都在赢家的下排中间，列起点 + 1，行是该例的第 2 行。
    tops = [i * (height + gap) for i in range(4)]
    starts = [8, 0, 4, 8]
    qlast = [center(13, top + 2) for top in tops]
    kcell = [center(start + 1, top + 2) for top, start in zip(tops, starts)]
    out0 = [center(out_col, top) for top in tops]

    right = total_w + 0.85
    for i in range(1, 4):
        src, dst = qlast[i], qlast[i - 1]
        leave = tops[i] + 3.85
        arrive = tops[i - 1] + 3.85
        route([(src[0] + 0.28, src[1]), (src[0] + 0.28, leave), (right, leave), (right, arrive), (dst[0] + 0.28, arrive), (dst[0] + 0.28, dst[1])], PURPLE, 1.8)
        # 红线走在本例格子下方的空隙里，再向上进入第 K 格。
        src, dst = qlast[i], kcell[i]
        low = tops[i] + 4.45
        route([(src[0] - 0.22, src[1]), (src[0] - 0.22, low), (dst[0] + 0.18, low), (dst[0] + 0.18, dst[1])], RED, 2.0)
        # 绿线从第 K 格向下离开，绕到右侧，只落到上一例 output 的第一格。示例 3 和问题里这一眼变弱。
        src, dst = kcell[i], out0[i - 1]
        gutter = right + 0.55
        leave = tops[i] + 3.35
        above = tops[i - 1] - 0.4
        route([(src[0] + 0.18, src[1]), (src[0] + 0.18, leave), (gutter, leave), (gutter, above), (dst[0], above), dst], GREEN, 1.7, dashed=(i > 1))
        # 橙线从本例第 K 格向下离开，沿左侧空隙上到上一例第 K 格的下方，再进入格子。
        src, dst = kcell[i], kcell[i - 1]
        leave = tops[i] + 5.15
        arrive = tops[i - 1] + 5.15
        left = -0.7
        route([(src[0] - 0.18, src[1]), (src[0] - 0.18, leave), (left, leave), (left, arrive), (dst[0] - 0.18, arrive), (dst[0] - 0.18, dst[1])], ORANGE, 1.6)

    for i, (top, start) in enumerate(zip(tops, starts)):
        box(start + 1, top + 2, RED, 1.7)
        tag(start + 1, top + 2, "K", RED)
        tag(13, top + 2, "末", PURPLE)
        if i < 3:
            box(out_col, top, GREEN, 1.6)
            tag(out_col, top, "1", GREEN)

    for i, (title, *_rest) in enumerate(examples):
        ax.text(-1.35, tops[i] + 1.5, title, ha="right", va="center", fontsize=11, fontproperties=FONT)
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 12.5), ("Output", 15.5)):
        ax.text(x, -0.55, text, ha="center", va="bottom", fontsize=12, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.8, color=PURPLE),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=2.0, color=RED),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.7, color=GREEN),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.6, color=ORANGE),
    ]
    ax.legend(
        handles,
        [
            "query 末格 → 上一例 query 末格　(41,14) (42,48) (42,51)",
            "query 末格 → 本例第 K 格　(45,11) (45,8) (45,13) (45,9)，(48,3)",
            "第 K 格 → 上一例 output 第一格　(27,20)",
            "第 K 格 → 上一例第 K 格　(42,48) (41,32) (45,33)",
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.01), ncol=1, frameon=False, prop=FONT,
    )
    ax.set_xlim(-3.3, total_w + 2.3)
    ax.set_ylim(total_h + 3.4, -1.55)
    ax.set_title("move_to_match_0000　箭头从关注处指向被看到的格子", fontproperties=FONT, fontsize=14, pad=12)
    fig.tight_layout()
    out = ROOT / "temp/chain_0000.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
