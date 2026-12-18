# -*- coding: utf-8 -*-
"""Structure-only figure of the square task for the midterm report."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects as pe
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
from seeds.common import show_colored_grid

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RGB = {
    0: (0, 0, 0), 1: (0, 116, 217), 2: (255, 65, 54), 3: (46, 204, 64),
    4: (255, 220, 0), 5: (160, 160, 160), 6: (240, 18, 190), 7: (255, 133, 27),
    8: (127, 219, 255), 9: (135, 12, 37), 10: (255, 255, 255),
}
WINNER, FK = "#1B7A3A", "#8C1D18"


def ink(value):
    r, g, b = RGB[value]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def stroke(patch, lw):
    patch.set_path_effects([pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()])
    return patch


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    gold = solutions["move_to_match_0000"][0]
    examples = [
        ("示例 1　赢家 C", task["train"][0]["input"], task["train"][0]["output"], 8, True),
        ("示例 2　赢家 A", task["train"][1]["input"], task["train"][1]["output"], 0, True),
        ("示例 3　赢家 B", task["train"][2]["input"], task["train"][2]["output"], 4, True),
        ("问题　待预测", task["test"][0]["input"], gold, 8, False),
    ]
    # query 是从赢家网格中截出的小块。0000 各例的 query 都是 1×2。
    # 为让“小块”成立，把 query 画成与赢家对应格位一致的 2 格，并标出 F(首格)/K(末格)。
    query_blocks = {
        0: [[9, 3]],
        1: [[9, 9]],
        2: [[2, 2]],
        3: [[2, 2]],
    }
    height, gap, width, out_col = 3, 3, 14, 15
    total_w, total_h = out_col + 2, 21
    board = np.full((total_h, total_w), 10, dtype=int)
    tops = [i * (height + gap) for i in range(4)]
    for i, (_t, canvas, output, _s, shown) in enumerate(examples):
        board[tops[i] : tops[i] + height, :width] = np.array(canvas, dtype=int)
        if shown:
            out = np.array(output, dtype=int)
            board[tops[i] : tops[i] + out.shape[0], out_col : out_col + out.shape[1]] = out

    fig, ax = plt.subplots(figsize=(11.4, 9.4))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(
                c + 0.5, r + 0.5, str(value), ha="center", va="center",
                fontsize=13, color=ink(value), fontproperties=FONT, zorder=3,
            )

    def box(col, row, color, lw=2.4, w=1.0):
        rect = Rectangle((col, row), w, 1, fill=False, edgecolor=color, linewidth=lw, zorder=5, clip_on=False)
        ax.add_patch(stroke(rect, lw))

    def tag(col, row, text, color):
        ax.text(
            col + 0.72, row + 0.26, text, ha="center", va="center", fontsize=9.5,
            color=color, fontproperties=FONT, zorder=6,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )

    # winner outlines
    for top, start in zip(tops[:3], [8, 0, 4]):
        rect = FancyBboxPatch(
            (start - 0.08, top - 0.08), 3.16, 3.16,
            boxstyle="round,pad=0,rounding_size=0.12",
            fill=False, edgecolor=WINNER, linewidth=2.2, zorder=4, clip_on=False,
        )
        ax.add_patch(stroke(rect, 2.2))
        ax.text(start + 3.35, top + 0.1, "赢家", ha="left", va="center", fontsize=10, color=WINNER, fontproperties=FONT, zorder=6)

    # F / K marks. F=3(下标3), K=7(下标7)。行优先 0-8: 下标3=行1列0, 下标7=行2列1。
    # 只在三个示例上标 F/K。问题行若标在候选 C 上，等于把赢家提前告诉读者。
    for top, start in zip(tops[:3], [8, 0, 4]):
        box(start + 0, top + 1, FK, 2.0)   # 下标3: 行1列0
        tag(start + 0, top + 1, "F", FK)
        box(start + 1, top + 2, FK, 2.0)   # 下标7: 行2列1
        tag(start + 1, top + 2, "K", FK)

    # dashed box for the cell to predict
    rect = Rectangle((out_col, tops[3]), 1, 1, fill=False, edgecolor="#444444", linewidth=2.0, linestyle=(0, (4, 2)), zorder=5, clip_on=False)
    ax.add_patch(stroke(rect, 2.0))
    ax.text(out_col + 0.5, tops[3] + 0.5, "?", ha="center", va="center", fontsize=15, color="#444444", fontproperties=FONT, zorder=6)

    # query 两格标 F(首格)/K(末格)。query 在画布上是 1×2，位于第 12、13 列、第 top+2 行。
    for top in tops[:3]:
        box(12, top + 2, FK, 1.6)
        box(13, top + 2, FK, 1.6)
        ax.text(12.28, top + 2.18, "F", ha="center", va="center", fontsize=9, color=FK, fontproperties=FONT, zorder=6,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
        ax.text(13.28, top + 2.18, "K", ha="center", va="center", fontsize=9, color=FK, fontproperties=FONT, zorder=6,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

    for i, (title, *_rest) in enumerate(examples):
        ax.text(-0.6, tops[i] + 1.5, title, ha="right", va="center", fontsize=11.5, fontproperties=FONT)
    for text, x in (("候选 A", 1.5), ("候选 B", 5.5), ("候选 C", 9.5), ("query", 12.5), ("Output", 15.5)):
        ax.text(x, -0.9, text, ha="center", va="center", fontsize=12, fontproperties=FONT)

    # index mini-grid and color legend
    note = "3×3 格位按下标编号：\n0 1 2\n3 4 5\n6 7 8\n底色 = 格中数字，同色格即数字相同的格子"
    ax.text(0.0, total_h + 0.7, note, ha="left", va="top", fontsize=10, family="monospace", fontproperties=FONT)

    ax.set_xlim(-4.4, total_w + 2.3)
    ax.set_ylim(total_h + 3.4, -1.6)
    fig.tight_layout()
    out = ROOT / "temp/task_structure_0000.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
