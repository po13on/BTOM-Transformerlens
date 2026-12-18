#!/usr/bin/env python3
"""散点数据集解释链路图。分数来自 dual_scat 20 条与补测。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
FONT = font_manager.FontProperties(fname=str(ROOT / "temp/fonts/NotoSansCJKsc-Regular.otf"))
BOLD = font_manager.FontProperties(fname=str(ROOT / "temp/fonts/NotoSansCJKsc-Bold.otf"))
OUT = ROOT / "temp/scatter_explain_chain.png"

NAVY = "#1F4E79"
ORANGE = "#C46B1A"
INK = "#1A1A1A"
WHITE = "#FFFFFF"


def pill(ax, cx, cy, w, h, text):
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.28",
            facecolor=NAVY,
            edgecolor=NAVY,
            linewidth=1.2,
            mutation_aspect=0.6,
        )
    )
    ax.text(cx, cy, text, ha="center", va="center", fontsize=13, color=WHITE, fontproperties=BOLD)


def card(ax, cx, top, w, h, title, lines, edge):
    y = top - h
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.08",
            facecolor=WHITE,
            edgecolor=edge,
            linewidth=1.6,
        )
    )
    ax.text(cx, top - 0.38, title, ha="center", va="center", fontsize=13, color=edge, fontproperties=BOLD)
    for i, line in enumerate(lines):
        ax.text(
            cx,
            top - 0.82 - i * 0.38,
            line,
            ha="center",
            va="center",
            fontsize=11,
            color=INK,
            fontproperties=FONT,
        )
    return y


def arrow(ax, x, y_from, y_to):
    ax.annotate(
        "",
        xy=(x, y_to + 0.02),
        xytext=(x, y_from - 0.02),
        arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.3, mutation_scale=14, shrinkA=0, shrinkB=0),
    )


def main():
    fig, ax = plt.subplots(figsize=(8.4, 10.2), dpi=160)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15.2)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)

    cx = 5.0
    ax.text(cx, 14.75, "散点数据集的解释链路", ha="center", va="center", fontsize=16, color=NAVY, fontproperties=BOLD)

    pill(ax, cx, 13.95, 1.7, 0.58, "开始")
    arrow(ax, cx, 13.66, 13.28)

    y = card(
        ax,
        cx,
        13.28,
        7.4,
        1.85,
        "写出答案第一格",
        ["Copy　(55,39)　0.752", "上一例 Output　(47,20)　0.685", "示例 1 Output　(47,17)　0.817"],
        NAVY,
    )
    arrow(ax, cx, y, y - 0.42)

    y = card(
        ax,
        cx,
        y - 0.42,
        7.4,
        1.48,
        "锁定赢家第 K 格",
        ["测试　(48,3)　0.624", "四例都成立　(45,11)　0.346–0.584"],
        NAVY,
    )
    arrow(ax, cx, y, y - 0.42)

    y = card(
        ax,
        cx,
        y - 0.42,
        7.4,
        1.85,
        "沿示例对齐",
        ["上一例 query 末格　(41,14)　0.643", "同一下标　(42,48)　0.384", "同一下标　(41,32)　0.376"],
        NAVY,
    )
    arrow(ax, cx, y, y - 0.42)

    y = card(
        ax,
        cx,
        y - 0.42,
        7.4,
        1.48,
        "第 K 格读上一例 Output",
        ["(44,38)　0.228", "(27,20)　0.100　未过线"],
        ORANGE,
    )
    arrow(ax, cx, y, y - 0.42)
    end_cy = y - 0.42 - 0.29
    pill(ax, cx, end_cy, 1.7, 0.58, "结束")
    legend_y = end_cy - 0.72

    ax.plot([1.15, 1.45], [legend_y, legend_y], color=NAVY, lw=2.2, solid_capstyle="butt")
    ax.text(1.58, legend_y, "与方格突出头重合", ha="left", va="center", fontsize=10, color=INK, fontproperties=FONT)
    ax.plot([5.35, 5.65], [legend_y, legend_y], color=ORANGE, lw=2.2, solid_capstyle="butt")
    ax.text(5.78, legend_y, "散点上换了头", ha="left", va="center", fontsize=10, color=INK, fontproperties=FONT)
    ax.set_ylim(legend_y - 0.45, 15.15)

    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor=WHITE)
    print(OUT)


if __name__ == "__main__":
    main()
