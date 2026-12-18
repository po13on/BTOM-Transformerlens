#!/usr/bin/env python3
"""画出问题 final 取得两个信息时涉及的关注。move_to_match_0000。

箭头从发出关注的格子指向被看到的格子。
问题这一行不画 output：第一格还没生成，由 final 预测。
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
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
BLUE, NAVY, GOLD, TEAL = "#1A6FB5", "#1B3A4B", "#A67C00", "#0E6B5C"


def ink(value: int) -> str:
    r, g, b = RGB[value]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    examples = [
        ("示例 1　赢家 C", task["train"][0]["input"], task["train"][0]["output"], 8),
        ("示例 2　赢家 A", task["train"][1]["input"], task["train"][1]["output"], 0),
        ("示例 3　赢家 B", task["train"][2]["input"], task["train"][2]["output"], 4),
        ("问题　赢家 C", task["test"][0]["input"], None, 8),
    ]
    height, gap = 3, 3
    width = 14
    out_col = width + 1
    total_w = out_col + 2
    total_h = height * 4 + gap * 3
    board = np.full((total_h, total_w), 10, dtype=int)
    tops = [i * (height + gap) for i in range(4)]
    for i, (_title, canvas, output, _start) in enumerate(examples):
        top = tops[i]
        board[top : top + height, :width] = np.array(canvas, dtype=int)
        if output is not None:
            out = np.array(output, dtype=int)
            board[top : top + out.shape[0], out_col : out_col + out.shape[1]] = out

    fig, ax = plt.subplots(figsize=(15.2, 18.6))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(c + 0.5, r + 0.5, str(value), ha="center", va="center", fontsize=11, color=ink(value), fontproperties=FONT, zorder=3)

    def stroke(patch, lw):
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, color, lw=2.0, arrow=True, scale=13):
        verts = [(x, y) for x, y in points]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        patch = FancyArrowPatch(
            path=path, arrowstyle="-|>" if arrow else "-", mutation_scale=scale, linewidth=lw, color=color,
            zorder=4, clip_on=False,
        )
        stroke(patch, lw)

    def box(col, row, color, lw=1.8):
        rect = Rectangle((col, row), 1, 1, fill=False, edgecolor=color, linewidth=lw, zorder=5, clip_on=False)
        stroke(rect, lw)

    def tag(x, y, text, color, size=8):
        ax.text(
            x, y, text, ha="center", va="center", fontsize=size, color=color, fontproperties=FONT, zorder=6,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )

    # 三个例子的 output 第一格，都对应赢家下标 1（上排中间）。
    # 问题的第 K 格是赢家下标 7（下排中间）。
    out0 = [(out_col + 0.5, top + 0.5) for top in tops[:3]]
    source = [(start + 1.5, top + 0.5) for top, (_t, _c, _o, start) in zip(tops, examples)]
    qlast = (13.5, tops[3] + 2.5)
    kcell = (8 + 1.5, tops[3] + 2.5)
    final = (16.15, tops[3] + 2.5)

    for i in range(3):
        src, dst = out0[i], source[i]
        above = tops[i] - 1.28
        route([(src[0] + 0.22, src[1]), (src[0] + 0.22, above), (dst[0], above), dst], ORANGE, 1.7)
        box(int(dst[0]), int(dst[1]), ORANGE, 1.7)
        tag(dst[0] + 0.28, dst[1] - 0.28, "对应", ORANGE, 7.5)
        box(out_col, tops[i], GREEN, 1.7)
        tag(out_col + 0.78, tops[i] + 0.2, "1", GREEN, 7.5)

    box(8 + 1, tops[3] + 2, RED, 1.8)
    tag(kcell[0] + 0.28, kcell[1] - 0.28, "K", RED, 8)
    tag(qlast[0] + 0.28, qlast[1] - 0.28, "末", PURPLE, 7.5)

    # final → query 末格；query 末格 → 第 K 格。
    route([(final[0] - 0.85, final[1]), (qlast[0] + 0.28, qlast[1])], PURPLE, 2.0)
    low = tops[3] + 3.45
    route([(qlast[0] - 0.18, qlast[1]), (qlast[0] - 0.18, low), (kcell[0] + 0.16, low), (kcell[0] + 0.16, kcell[1])], RED, 2.1)

    # final → 三个例子的 output 第一格。从格子上方进入，不穿过 output 的另一格。
    gutter = 17.85
    route([(final[0] + 0.85, final[1]), (gutter, final[1])], GREEN, 1.7, arrow=False)
    for dst, top in zip(out0, tops):
        high = top - 0.38
        route([(gutter, high), (dst[0] - 0.12, high), (dst[0] - 0.12, dst[1])], GREEN, 1.7)
    ax.plot([gutter, gutter], [final[1], tops[0] - 0.38], color=GREEN, linewidth=1.7, solid_capstyle="round", zorder=4, clip_on=False)

    final_box = FancyBboxPatch(
        (final[0] - 0.82, final[1] - 0.38), 1.64, 0.76,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="white", edgecolor=PURPLE, linewidth=1.8, zorder=6, clip_on=False,
    )
    ax.add_patch(final_box)
    ax.text(final[0], final[1], "final", ha="center", va="center", fontsize=11, color=PURPLE, fontproperties=FONT, zorder=7)

    # 示例1：query 两格各自均匀看同色格。线只贴着格线走，最后才进入格子。
    same = {
        (12.5, 2.5): [(1, 0), (0, 1), (8, 0), (10, 0), (8, 1), (9, 1), (10, 1)],
        (13.5, 2.5): [(2, 0), (9, 0), (9, 2)],
    }
    above_bus, below_bus = -0.62, 3.28

    def into_ex1(origin, col, row, bus_y):
        cx, cy = col + 0.5, row + 0.5
        if row == 0:
            route([origin, (origin[0], bus_y), (cx, bus_y), (cx, cy)], BLUE, 1.05, scale=9)
        elif row == 2:
            route([origin, (origin[0], below_bus), (cx, below_bus), (cx, cy)], BLUE, 1.05, scale=9)
        else:
            edge = col + 1
            route([origin, (origin[0], below_bus), (edge, below_bus), (edge, cy), (cx, cy)], BLUE, 1.05, scale=9)

    for origin, cells in same.items():
        for col, row in cells:
            box(col, row, BLUE, 1.2)
            into_ex1(origin, col, row, above_bus)

    # 示例2起：query 末格看上一例 query 末格。
    prev_x = 14.25
    q_lasts = [(13.5, top + 2.5) for top in tops]
    for src, dst in zip(q_lasts[1:], q_lasts):
        route(
            [(src[0], src[1] - 0.4), (prev_x, src[1] - 0.4), (prev_x, dst[1] - 0.4), (dst[0], dst[1] - 0.4), dst],
            NAVY, 1.55, scale=11,
        )
        tag(dst[0] + 0.28, dst[1] - 0.28, "末", NAVY, 7.5)

    # 示例2、示例3：query 末格看本例第 K 格。问题的这条红线上面已经画了。
    for top, kcol in ((tops[1], 1), (tops[2], 5)):
        q = (13.5, top + 2.5)
        k = (kcol + 0.5, top + 2.5)
        low = top + 3.72
        route([(q[0] - 0.22, q[1]), (q[0] - 0.22, low), (k[0] + 0.16, low), (k[0] + 0.16, k[1])], RED, 2.0)
        box(kcol, top + 2, RED, 1.7)
        tag(k[0] + 0.28, k[1] - 0.28, "K", RED, 8)

    # 示例1的同色位置搬到示例2后，颜色仍是 9 的五格。第 K 格不在其中。
    # 金线从 query 走到这五格；青线再从这五格走到示例1 output 的第一格。
    kept = [(0, 7), (2, 6), (9, 6), (9, 7), (10, 7)]
    q2 = (13.5, 8.5)
    gold_bus, sky = 9.22, 5.18
    out = out0[0]
    for col, row in kept:
        box(col, row, GOLD, 1.45)
        cx, cy = col + 0.5, row + 0.5
        if col == 0:
            gold_pts = [q2, (q2[0] + 0.22, gold_bus), (-0.45, gold_bus), (-0.45, cy), (cx, cy)]
            teal_pts = [(cx, cy), (-0.45, cy), (-0.45, sky)]
        elif row == 6:
            gold_pts = [q2, (q2[0] + 0.22, gold_bus), (-0.45, gold_bus), (-0.45, sky), (cx, sky), (cx, cy)]
            teal_pts = [(cx, cy), (cx, sky)]
        elif col == 10:
            gold_pts = [q2, (q2[0] + 0.22, gold_bus), (11.0, gold_bus), (11.0, cy), (cx, cy)]
            teal_pts = [(cx, cy), (11.0, cy), (11.0, sky)]
        else:
            gold_pts = [q2, (q2[0] + 0.22, gold_bus), (11.0, gold_bus), (11.0, 7.0), (cx, 7.0), (cx, cy)]
            teal_pts = [(cx, cy), (cx, 7.0), (11.0, 7.0), (11.0, sky)]
        route(gold_pts, GOLD, 1.15, scale=10)
        door = teal_pts[-1]
        route([*teal_pts, (door[0], 4.28), (14.72, 4.28), (14.72, out[1]), (out[0] - 0.28, out[1])], TEAL, 1.05, scale=9)

    for i, (title, *_rest) in enumerate(examples):
        ax.text(-1.55, tops[i] + 1.5, title, ha="right", va="center", fontsize=11, fontproperties=FONT)
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 12.5), ("Output", 15.5)):
        ax.text(x, -1.85, text, ha="center", va="center", fontsize=12, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=2.0, color=PURPLE),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=2.1, color=RED),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=1.7, color=GREEN),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=1.7, color=ORANGE),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=10, linewidth=1.15, color=BLUE),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.55, color=NAVY),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=10, linewidth=1.15, color=GOLD),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=10, linewidth=1.05, color=TEAL),
    ]
    ax.legend(
        handles,
        [
            "final → 问题 query 末格",
            "示例2起 query 末格 → 本例第 K 格　(45,11) (45,8) (45,13) (45,9)，(48,3)",
            "final → 前面例子 output 第一格",
            "output 第一格 → 该例正确候选的对应格",
            "示例1 query → 每一个同色格",
            "示例2起 query 末格 → 上一例 query 末格　(41,14) (42,48) (42,51)",
            "示例2 query → 上一例同色位置里仍是同色的格子",
            "这些格子 → 上一例 output 第一格　(27,20)",
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.015), ncol=1, frameon=False, prop=FONT,
    )
    ax.set_xlim(-3.6, 19.1)
    ax.set_ylim(total_h + 5.6, -2.45)
    ax.set_title("move_to_match_0000　final 的两个信息，以及 query 怎么收到第 K 格", fontproperties=FONT, fontsize=14, pad=8)
    fig.tight_layout()
    out = ROOT / "temp/final_0000.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
