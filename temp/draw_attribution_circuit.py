# -*- coding: utf-8 -*-
"""ARC 数据集完整归因链路图，参考用户提供的回路图样式。"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
OUT = ROOT / "temp"
FONT_DIR = OUT / "fonts"

REG = str(FONT_DIR / "NotoSansCJKsc-Regular.otf")
BOLD = str(FONT_DIR / "NotoSansCJKsc-Bold.otf")
NUM = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font_manager.fontManager.addfont(REG)
font_manager.fontManager.addfont(BOLD)


def fp(weight="regular"):
    return font_manager.FontProperties(fname=BOLD if weight == "bold" else REG)


def fp_num():
    return font_manager.FontProperties(fname=NUM)


NAVY = "#1F3A5F"
INK = "#1A1A1A"
SUB = "#4A5560"
EDGE = "#1F3A5F"
ARROW = "#3A4654"
GREEN = "#1F7A4D"
ORANGE = "#C2410C"
PURPLE = "#5B2C6F"
RED = "#8C1D18"


def draw_circuit():
    W, H = 7.2, 5.6
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_facecolor("white")

    # 外圈虚线回路框
    bx, by, bw, bh = 0.30, 0.45, 6.10, 4.75
    ax.add_patch(FancyBboxPatch(
        (bx, by), bw, bh,
        boxstyle="round,pad=0,rounding_size=0.18",
        facecolor="#FAFBFC", edgecolor=NAVY, linewidth=1.3,
        linestyle=(0, (4, 2)), zorder=1,
    ))
    # 回路标签
    ax.text(bx + 0.18, by + bh - 0.22, "ARC 数据集归因回路",
            fontsize=11, fontproperties=fp("bold"), color=NAVY,
            ha="left", va="center", zorder=5)

    def box(cx, cy, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor="white", edgecolor=color, linewidth=1.0, zorder=3,
        ))
        ax.add_patch(Rectangle(
            (cx - w / 2, cy - h / 2), 0.05, h,
            facecolor=color, edgecolor="none", zorder=4,
        ))
        ax.text(cx, cy + h / 2 - 0.16, title,
                ha="center", va="center", fontsize=8.5,
                fontproperties=fp("bold"), color=INK, zorder=5)
        ax.text(cx, cy - 0.12, sub,
                ha="center", va="center", fontsize=7.2,
                fontproperties=fp("regular"), color=SUB, zorder=5)

    def arrow(x1, y1, x2, y2, color=ARROW, lw=0.9):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=8,
            linewidth=lw, color=color,
            shrinkA=0, shrinkB=0, zorder=5,
        ))

    def merge_line(xs, y, color=ARROW):
        ax.plot([xs[0], xs[1]], [y, y], color=color, lw=0.9, zorder=4, solid_capstyle="butt")

    # 布局：自下而上
    # 底层输入
    inputs_y = 0.95
    ax.text(1.55, inputs_y - 0.35, "上一例 query 末格", ha="center", va="center",
            fontsize=7.5, fontproperties=fp("regular"), color=SUB, zorder=5)
    ax.text(3.85, inputs_y - 0.35, "赢家第 K 格（键）", ha="center", va="center",
            fontsize=7.5, fontproperties=fp("regular"), color=SUB, zorder=5)
    ax.text(5.75, inputs_y - 0.35, "更早层残差 / Output 第一格", ha="center", va="center",
            fontsize=7.5, fontproperties=fp("regular"), color=SUB, zorder=5)

    # 第一层：三个头组
    y1 = 1.65
    box(1.55, y1, 1.85, 0.62, "归纳头", "(41,14) (42,48) (42,51)", PURPLE)
    box(3.85, y1, 1.85, 0.62, "第 45 层 K 匹配头", "(45,8) (45,9) (45,11) (45,13)", ORANGE)
    box(5.75, y1, 1.65, 0.62, "冒号偏向头", "(58,60)", RED)

    # 输入箭头
    arrow(1.55, inputs_y - 0.20, 1.55, y1 - 0.31, PURPLE)
    arrow(3.85, inputs_y - 0.20, 3.85, y1 - 0.31, ORANGE)
    arrow(5.75, inputs_y - 0.20, 5.75, y1 - 0.31, RED)

    # 第二层：第 44 层 FFN（归纳头的上游之一）+ (48,3)
    y2 = 2.75
    box(1.55, y2, 1.85, 0.55, "第 44 层前馈网络", "梯度投影 ≈ 0.72", NAVY)
    # 归纳头 → 第44层FFN（查询侧上游）
    arrow(1.55, y1 + 0.31, 1.55, y2 - 0.275, PURPLE)

    # (48,3) 在中间偏右，接收归纳头+FFN 的查询侧 和 第45层的K匹配
    y3 = 3.65
    box(2.70, y3, 2.20, 0.62, "(48,3) K 格锁定", "注意力 0.502→0.696", GREEN)

    # 归纳头 + 第44层FFN → query 末格残差 → (48,3) 的查询侧
    # 合并线：从归纳头和第44层FFN出来，汇到(48,3)
    merge_y = 3.20
    merge_line([1.55, 2.70], merge_y, PURPLE)
    arrow(1.55, y2 + 0.275, 1.55, merge_y, PURPLE)
    arrow(2.70, merge_y, 2.70, y3 - 0.31, PURPLE)

    # 第45层K匹配头 → (48,3) 的键侧
    merge_line([3.85, 2.70], merge_y, ORANGE)
    arrow(3.85, y1 + 0.31, 3.85, merge_y, ORANGE)
    # 从合并线到(48,3)左边
    arrow(2.70, merge_y, 2.70, y3 - 0.31, ORANGE)

    # 冒号偏向头 → 候选份额（右侧输出）
    y4 = 3.65
    box(5.75, y4, 1.65, 0.62, "候选份额输出", "≈ 0.52（冒号）", RED)
    arrow(5.75, y1 + 0.31, 5.75, y4 - 0.31, RED)

    # 顶层：K 格注意力锁定（主输出）
    y5 = 4.55
    box(2.70, y5, 2.60, 0.50, "K 格注意力锁定", "softmax 前 logit 差 ≈ 4.89–6.42", GREEN)
    arrow(2.70, y3 + 0.31, 2.70, y5 - 0.25, GREEN)

    # (27,20) Output 复制头（旁路）
    box(5.75, 2.75, 1.65, 0.55, "Output 复制头", "(27,20)", NAVY)
    ax.text(5.75, 2.75 - 0.40, "读 Output 第一格", ha="center", va="center",
            fontsize=7, fontproperties=fp("regular"), color=SUB, zorder=5)
    # 从更早层残差/Output第一格 到 (27,20)
    arrow(5.75, inputs_y - 0.20, 5.75, 2.75 - 0.275, NAVY)

    # 右侧输出箭头（穿出虚线框）
    arrow(bx + bw, y5, bx + bw + 0.35, y5, GREEN, 1.1)
    ax.text(bx + bw + 0.40, y5, "→ 预测 Output 第一格",
            ha="left", va="center", fontsize=7.8,
            fontproperties=fp("regular"), color=GREEN, zorder=5)

    # 底部图例
    legend_y = 0.22
    items = [
        (PURPLE, "归纳头 → query 末格残差"),
        (ORANGE, "第 45 层 → K 格键匹配"),
        (GREEN, "(48,3) → K 格锁定（主输出）"),
        (RED, "冒号偏向（第一例）"),
        (NAVY, "Output 复制（旁路）"),
    ]
    x = 0.45
    for color, label in items:
        ax.plot([x, x + 0.25], [legend_y, legend_y], color=color, lw=1.5, zorder=5)
        ax.text(x + 0.30, legend_y, label, ha="left", va="center",
                fontsize=7, fontproperties=fp("regular"), color=INK, zorder=5)
        x += 1.30

    fig.savefig(OUT / "attribution_circuit.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("circuit", W, H)


if __name__ == "__main__":
    draw_circuit()
