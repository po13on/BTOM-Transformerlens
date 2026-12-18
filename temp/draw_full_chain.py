# -*- coding: utf-8 -*-
"""Complete ARC attribution chain: positions and the recorded heads on each edge."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draw_system_figures_v1 import BOLD, REG, fp  # noqa: E402

OUT = Path("/home/hushengchun/project/BTOM-transformerlens/temp/full_chain.png")
NAVY = "#1F3A5F"
INK = "#1A1A1A"
EDGE = "#1F3A5F"
WHITE = "#FFFFFF"
ARROW = "#1F3A5F"
LABEL = "#1F3A5F"


def box(ax, x, y, w, h, title):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor=WHITE, edgecolor=EDGE, linewidth=1.0, zorder=3,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, title,
        ha="center", va="center", fontsize=8.4,
        fontproperties=fp("bold"), color=INK, zorder=4, linespacing=1.15,
    )


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=9, linewidth=0.95, color=ARROW,
            shrinkA=2, shrinkB=2, zorder=2,
        )
    )


def lab(ax, x, y, s, ha="center"):
    ax.text(
        x, y, s, ha=ha, va="center", fontsize=6.7,
        fontproperties=fp("regular"), color=LABEL, zorder=5, linespacing=1.15,
    )


def main():
    W, H = 8.6, 6.35
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    bw, bh = 2.05, 0.62
    x1, x2, x3 = 1.15, 3.55, 5.95
    y3, y2, y1 = 5.25, 3.40, 1.45

    box(ax, x1, y3, bw, bh, "上一例 query 末格")
    box(ax, x1, y2, bw, bh, "query 末格")
    box(ax, x1, y1, bw, bh, "最终位置")
    box(ax, x2, y2, bw, bh, "赢家第 K 格")
    box(ax, x2, y1, bw, bh, "上一例 Output 第一格")
    box(ax, x3, y3, bw, bh, "示例1 Output 第一格")
    box(ax, x3, y2, bw, bh, "示例1 赢家对应格")
    box(ax, x3, y1, bw, bh, "Copy")

    # query末格 → 上一例 query末格
    arrow(ax, x1 + bw / 2, y2 + bh, x1 + bw / 2, y3)
    lab(ax, x1 - 0.08, (y2 + bh + y3) / 2, "(41,14)\n(42,48)\n(42,51)", ha="right")

    # query末格 → 赢家 K（含示例2）
    arrow(ax, x1 + bw, y2 + bh * 0.62, x2, y2 + bh * 0.62)
    lab(ax, (x1 + bw + x2) / 2, y2 + bh + 0.36, "(45,8) (45,9)\n(45,11) (45,13)\n(48,3)　示例2起", ha="center")

    # 赢家 K → 示例1 Output 第一格
    arrow(ax, x2 + bw, y2 + bh * 0.72, x3 + bw * 0.35, y3)
    lab(ax, x2 + bw + 0.08, y3 - 0.28, "(27,20)", ha="left")

    # 示例1 Output 第一格 → 示例1 赢家对应格
    arrow(ax, x3 + bw / 2, y3, x3 + bw / 2, y2 + bh)
    lab(ax, x3 + bw / 2 - 0.10, (y2 + bh + y3) / 2, "(45,11)", ha="right")

    # 最终位置 → query末格
    arrow(ax, x1 + bw / 2, y1 + bh, x1 + bw / 2, y2)
    lab(ax, x1 - 0.08, (y1 + bh + y2) / 2, "(51,16)\n(47,43)\n(51,20)", ha="right")

    # 最终位置 → 上一例 Output 第一格
    arrow(ax, x1 + bw, y1 + bh * 0.55, x2, y1 + bh * 0.55)
    lab(ax, (x1 + bw + x2) / 2, y1 + bh + 0.22, "(41,32) (41,15) (41,11)", ha="center")

    # 最终位置 → Copy，从两框下沿绕过中间的框
    ax.plot(
        [x1 + bw * 0.55, x1 + bw * 0.55, x3 + bw * 0.5, x3 + bw * 0.5],
        [y1, 0.55, 0.55, y1],
        color=ARROW, lw=0.95, zorder=2, solid_capstyle="butt",
    )
    ax.add_patch(
        FancyArrowPatch(
            (x3 + bw * 0.5, 0.72), (x3 + bw * 0.5, y1),
            arrowstyle="-|>", mutation_scale=9, linewidth=0.95, color=ARROW,
            shrinkA=0, shrinkB=2, zorder=2,
        )
    )
    lab(ax, (x1 + x3 + bw) / 2, 0.28, "Final→Copy   (54,22) (52,51) (55,39)", ha="center")

    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
