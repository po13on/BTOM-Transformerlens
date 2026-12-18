#!/usr/bin/env python3
"""散点题 0000：以图 2 的格子为底，按图 5 的画法标出散点上测到的注意力关系。"""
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

FONT = font_manager.FontProperties(fname=str(ROOT / "temp/fonts/NotoSansCJKsc-Regular.otf"))
BOLD = font_manager.FontProperties(fname=str(ROOT / "temp/fonts/NotoSansCJKsc-Bold.otf"))
NUM = font_manager.FontProperties(fname="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
RGB = {
    0: (0, 0, 0), 1: (0, 116, 217), 2: (255, 65, 54), 3: (46, 204, 64), 4: (255, 220, 0),
    5: (160, 160, 160), 6: (240, 18, 190), 7: (255, 133, 27), 8: (127, 219, 255),
    9: (135, 12, 37), 10: (255, 255, 255),
}
PURPLE, RED, GREEN, ORANGE = "#5B2C6F", "#8C1D18", "#1B7A3A", "#C46B00"
BLUE, TEAL, NAVY, BROWN = "#1A4F8B", "#0E6670", "#243040", "#7B3F00"
WINNER = "#1B7A3A"
OUTLINE = "#0F6F8C"


def ink(v):
    r, g, b = RGB[v]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def main():
    challenges = json.loads((ROOT / "data/dual_scat/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/dual_scat/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    gold = solutions["move_to_match_0000"][0]
    rows = [
        ("示例 1　赢家 C", task["train"][0]["input"], task["train"][0]["output"], 8, True),
        ("示例 2　赢家 A", task["train"][1]["input"], task["train"][1]["output"], 0, True),
        ("示例 3　赢家 A", task["train"][2]["input"], task["train"][2]["output"], 0, True),
        ("问题　赢家 A", task["test"][0]["input"], gold, 0, False),
    ]
    height, gap, width, q_col = 3, 3, 13, 12
    out_col = width + 2
    out_w = 3
    total_w = out_col + out_w
    total_h = height * 4 + gap * 3
    board = np.full((total_h, total_w), 10, dtype=int)
    tops = [i * (height + gap) for i in range(4)]
    for i, (_t, canvas, output, _start, shown) in enumerate(rows):
        board[tops[i]:tops[i] + height, :width] = np.array(canvas, dtype=int)
        if shown:
            out = np.array(output, dtype=int)
            board[tops[i]:tops[i] + out.shape[0], out_col:out_col + out.shape[1]] = out

    fig, ax = plt.subplots(figsize=(13.4, 12.6))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            v = int(board[r, c])
            if v == 10:
                continue
            ax.text(c + 0.5, r + 0.5, str(v), ha="center", va="center", fontsize=12,
                    color=ink(v), fontproperties=NUM, zorder=3)

    def stroke(patch, lw):
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, color, lw=1.7, dashed=False):
        x1, y1 = points[-2]
        x2, y2 = points[-1]
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5 or 1.0
        gap_px = min(0.26, length * 0.45)
        stop = (x2 - dx * gap_px / length, y2 - dy * gap_px / length)
        verts = list(points[:-1]) + [stop]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        shaft = FancyArrowPatch(
            path=path, arrowstyle="-", linewidth=lw, color=color,
            linestyle=(0, (4, 2)) if dashed else "-", zorder=4, clip_on=False,
        )
        stroke(shaft, lw)
        ax.add_patch(FancyArrowPatch(
            stop, (x2, y2), arrowstyle="-|>", mutation_scale=14, linewidth=lw,
            color=color, zorder=9, clip_on=False,
        ))

    def box(col, row, color, lw=1.7):
        rect = Rectangle((col, row), 1, 1, fill=False, edgecolor=color, linewidth=lw, zorder=6, clip_on=False)
        stroke(rect, lw)

    def tag(x, y, text, color):
        face = NUM if text.isascii() else FONT
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color=color, fontproperties=face,
                zorder=8, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

    starts = [8, 0, 0, 0]
    # 图 2 的标记：赢家框、Output 取值格、query 列。
    for top, start in zip(tops, starts):
        rect = FancyBboxPatch(
            (start - 0.08, top - 0.08), 3.16, 3.16,
            boxstyle="round,pad=0,rounding_size=0.12",
            fill=False, edgecolor=WINNER, linewidth=1.7, zorder=4, clip_on=False,
        )
        stroke(rect, 1.7)
        ax.text(start + 3.28, top + 0.15, "赢家", ha="left", va="center", fontsize=9,
                color=WINNER, fontproperties=FONT, zorder=6)
        for rr, cc in ((0, 1), (0, 2), (2, 2)):
            dash = Rectangle(
                (start + cc, top + rr), 1, 1, fill=False, edgecolor=OUTLINE,
                linewidth=1.15, linestyle=(0, (3, 2)), zorder=5, clip_on=False,
            )
            stroke(dash, 1.15)
        qrect = Rectangle((q_col, top), 1, 3, fill=False, edgecolor=PURPLE, linewidth=1.35, zorder=5, clip_on=False)
        stroke(qrect, 1.35)

    for top, shown in zip(tops, [True, True, True, False]):
        if shown:
            rect = Rectangle((out_col, top), out_w, 1, fill=False, edgecolor=OUTLINE, linewidth=1.4, zorder=5, clip_on=False)
            stroke(rect, 1.4)
        else:
            rect = Rectangle((out_col, top), out_w, 1, fill=False, edgecolor="#444444",
                             linewidth=1.5, linestyle=(0, (4, 2)), zorder=5, clip_on=False)
            stroke(rect, 1.5)
            ax.text(out_col + 1.5, top + 0.5, "?", ha="center", va="center", fontsize=14,
                    color="#444444", fontproperties=NUM, zorder=6)

    # 紫：后一行 query 末格看上一行 query 末格。(41,14)
    # 测试这一条略偏上，给最终位置和蓝线留出下方。
    for i, gutter, y_shift in ((1, 18.75, 0.0), (2, 19.35, 0.0), (3, 19.95, -0.28)):
        y_out = tops[i] + 2.5 + y_shift
        y_in = tops[i - 1] + 2.5
        route([(13.02, y_out), (gutter, y_out), (gutter, y_in), (13.02, y_in)], PURPLE, 1.6)
    # 测试 query 末格看示例 2、示例 1，虚线，从末格右上角出去。
    route([(13.02, tops[3] + 2.15), (20.6, tops[3] + 2.15), (20.6, tops[1] + 2.15), (13.02, tops[1] + 2.15)], PURPLE, 1.35, dashed=True)
    route([(13.02, tops[3] + 2.42), (21.25, tops[3] + 2.42), (21.25, tops[0] + 2.15), (13.02, tops[0] + 2.15)], PURPLE, 1.35, dashed=True)

    # 红：各行 query 末格看本例第 K 格。线走格子下方的空隙，比 K / 末 的字再低一截。
    for i, start in enumerate(starts):
        y_line = tops[i] + 4.05 if i < 3 else 21.62
        route([(12.28, tops[i] + 3.02), (12.28, y_line), (start + 0.72, y_line), (start + 0.72, tops[i] + 3.02)], RED, 1.9)

    # 绿：示例 2 的第 K 格看示例 1 的 Output，从右侧进入整段 Output。
    route([
        (0.5, tops[1] + 3.02), (0.5, 9.55), (23.55, 9.55), (23.55, -0.42), (17.5, -0.42), (17.5, -0.02),
    ], GREEN, 1.55, dashed=True)

    # 橙：第 K 格看上一例第 K 格。示例 1 的 K 在 C 的左下，从下方空隙进入，不横穿格子。
    route([
        (0.02, tops[1] + 2.28), (-2.35, tops[1] + 2.28), (-2.35, 4.58), (8.18, 4.58), (8.18, tops[0] + 3.02),
    ], ORANGE, 1.5)
    route([(0.02, tops[2] + 2.28), (-1.75, tops[2] + 2.28), (-1.75, tops[1] + 2.72), (0.02, tops[1] + 2.72)], ORANGE, 1.5)
    route([(0.02, tops[3] + 2.28), (-1.15, tops[3] + 2.28), (-1.15, tops[2] + 2.72), (0.02, tops[2] + 2.72)], ORANGE, 1.5)

    # 最终位置放在示例 3 和问题之间的空隙里，避开 query 末格伸出的紫线。
    final = (16.55, 16.35)
    # 蓝：最终位置 → 问题 query 末格，从格子下方进入。
    route([
        (final[0], final[1] + 0.38), (14.15, final[1] + 0.38), (14.15, 22.05),
        (12.78, 22.05), (12.78, tops[3] + 3.02),
    ], BLUE, 1.7)
    # 青：最终位置 → 示例 3 Output 第一格，从下方进入
    route([
        (final[0] + 1.15, final[1] - 0.18), (22.05, final[1] - 0.18),
        (22.05, 13.65), (15.5, 13.65), (15.5, 13.02),
    ], TEAL, 1.6)
    # 褐：最终位置 → 示例 1 Output 第一格
    route([
        (final[0] + 1.15, final[1] + 0.18), (22.85, final[1] + 0.18),
        (22.85, -0.95), (15.5, -0.95), (15.5, -0.02),
    ], BROWN, 1.6)
    # 黑：最终位置 → Copy，问题赢家上中格。从格子上方的空隙向下进入。
    route([
        (final[0] - 1.15, final[1]), (14.45, final[1]), (14.45, 16.95), (1.5, 16.95), (1.5, 17.98),
    ], NAVY, 1.8)
    box(1, tops[3], NAVY, 1.7)
    box(out_col, tops[2], TEAL, 1.6)
    box(out_col, tops[0], BROWN, 1.6)
    box(out_col + 2, tops[0], GREEN, 1.5)

    fb = FancyBboxPatch(
        (final[0] - 1.05, final[1] - 0.36), 2.1, 0.72,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor="white", edgecolor=BLUE, linewidth=1.4, zorder=7, clip_on=False,
    )
    ax.add_patch(fb)
    ax.text(final[0], final[1], "最终位置", ha="center", va="center", fontsize=10,
            color=BLUE, fontproperties=FONT, zorder=8)

    for i, (top, start) in enumerate(zip(tops, starts)):
        box(start, top + 2, RED, 1.7)
        tag(start + 0.5, top + 3.22, "K", RED)
        tag(12.5, top + 3.22, "末", PURPLE)

    for i, (title, *_r) in enumerate(rows):
        ax.text(-3.55, tops[i] + 1.5, title, ha="right", va="center", fontsize=11, fontproperties=BOLD)
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("query", 12.5), ("Output", 16.5)):
        ax.text(x, -1.55, text, ha="center", va="center", fontsize=11, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.6, color=PURPLE),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.4, color=PURPLE, linestyle=(0, (4, 2))),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.9, color=RED),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.5, color=GREEN, linestyle=(0, (4, 2))),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.5, color=ORANGE),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.7, color=BLUE),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.6, color=TEAL),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.8, color=NAVY),
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=11, linewidth=1.6, color=BROWN),
    ]
    ax.legend(handles, [
        "紫：query 末格 → 上一例 query 末格　(41,14) (45,33)",
        "紫虚线：测试 query 末格 → 示例 2　(42,51)；→ 示例 1　(42,48)",
        "红：query 末格 → 本例第 K 格　测试 (48,3)；四例 (45,11) (45,8) (45,14)",
        "绿：示例 2 第 K 格 → 示例 1 Output　(44,38) (39,47)",
        "橙：第 K 格 → 上一例第 K 格　(42,48)",
        "蓝：最终位置 → 问题 query 末格　(41,36) (51,20)",
        "青：最终位置 → 上一例 Output 第一格　(47,20) (41,11) (41,15)",
        "黑：最终位置 → Copy（问题赢家上中格的 2）　(55,39) (58,60) (54,22)",
        "褐：最终位置 → 示例 1 Output 第一格　(47,17) (41,10)",
    ], loc="upper center", bbox_to_anchor=(0.48, -0.02), ncol=1, frameon=False, prop=FONT)

    ax.set_xlim(-5.4, 24.3)
    ax.set_ylim(22.7, -2.15)
    fig.tight_layout()
    out = ROOT / "temp/scatter_chain_0000.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
