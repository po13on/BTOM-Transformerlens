# -*- coding: utf-8 -*-
"""ARC 数据集归因回路图 v2：画在真实题目 0000 之上，参考 IOI 电路图的画法。"""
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
font_manager.fontManager.addfont(REG)
font_manager.fontManager.addfont(BOLD)


def fp(weight="regular"):
    return font_manager.FontProperties(fname=BOLD if weight == "bold" else REG)


NAVY = "#1F3A5F"
INK = "#1A1A1A"
SUB = "#4A5560"
ARROW = "#3A4654"
PURPLE = "#5B2C6F"
ORANGE = "#C2410C"
GREEN = "#1F7A4D"
RED = "#8C1D18"
TEAL = "#0F6F8C"
TAN = "#8B6914"


def draw():
    W, H = 8.4, 6.2
    fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_facecolor("white")

    # 外圈虚线回路框
    bx, by, bw, bh = 0.25, 0.35, 7.90, 5.55
    ax.add_patch(FancyBboxPatch(
        (bx, by), bw, bh,
        boxstyle="round,pad=0,rounding_size=0.15",
        facecolor="#FAFBFC", edgecolor=NAVY, linewidth=1.2,
        linestyle=(0, (4, 2)), zorder=1,
    ))
    ax.text(bx + 0.15, by + bh - 0.18, "ARC 数据集归因回路（题目 0000）",
            fontsize=10.5, fontproperties=fp("bold"), color=NAVY,
            ha="left", va="center", zorder=5)

    def pos_box(cx, cy, w, h, label, value, color):
        """左侧的位置标记，显示位置名和该位置上的数字。"""
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0,rounding_size=0.05",
            facecolor="white", edgecolor=color, linewidth=1.0, zorder=3,
        ))
        ax.text(cx, cy + 0.10, label, ha="center", va="center",
                fontsize=7.5, fontproperties=fp("bold"), color=INK, zorder=5)
        ax.text(cx, cy - 0.13, value, ha="center", va="center",
                fontsize=7, fontproperties=fp("regular"), color=SUB, zorder=5)

    def head_box(cx, cy, w, h, name, heads, color):
        """头组框：中文名在上，层.头号在下，都在框内。"""
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor="white", edgecolor=color, linewidth=1.1, zorder=3,
        ))
        ax.add_patch(Rectangle(
            (cx - w / 2, cy - h / 2), 0.05, h,
            facecolor=color, edgecolor="none", zorder=4,
        ))
        ax.text(cx, cy + 0.14, name, ha="center", va="center",
                fontsize=8.2, fontproperties=fp("bold"), color=INK, zorder=5)
        ax.text(cx, cy - 0.15, heads, ha="center", va="center",
                fontsize=7.0, fontproperties=fp("regular"), color=SUB, zorder=5)

    def arrow(x1, y1, x2, y2, color=ARROW, lw=0.9, style="-|>"):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=8,
            linewidth=lw, color=color,
            shrinkA=0, shrinkB=0, zorder=5,
        ))

    def kv_label(x, y, text):
        ax.text(x, y, text, ha="center", va="center",
                fontsize=6.5, fontproperties=fp("regular"), color=SUB,
                zorder=6, rotation=0,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none"))

    def q_label(x, y, text):
        ax.text(x, y, text, ha="center", va="center",
                fontsize=6.5, fontproperties=fp("regular"), color=SUB,
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none"))

    # ===== 左侧：真实题目 0000 的关键位置 =====
    px = 1.35  # 位置框中心 x
    pw, ph = 2.0, 0.58

    # 上一例 query 末格（示例 3，数字 2）
    y_prev_q = 4.85
    pos_box(px, y_prev_q, pw, ph, "上一例 query 末格", "示例 3，数字 2", PURPLE)

    # 上一例 Output 第一格（示例 3，数字 0）
    y_prev_out = 4.05
    pos_box(px, y_prev_out, pw, ph, "上一例 Output 第一格", "示例 3，数字 0", TEAL)

    # 本例 query 末格（问题，数字 2）
    y_cur_q = 3.25
    pos_box(px, y_cur_q, pw, ph, "本例 query 末格", "问题，数字 2", ORANGE)

    # 赢家第 K 格（问题，候选 C，下标 7，数字 2）
    y_k = 2.45
    pos_box(px, y_k, pw, ph, "赢家第 K 格", "候选 C，下标 7，数字 2", GREEN)

    # 冒号位置
    y_colon = 1.65
    pos_box(px, y_colon, pw, ph, "冒号位置", "“Output:”前", RED)

    # ===== 中间：头组 =====
    hx = 4.30
    hw, hh = 1.85, 0.60

    # 归纳头
    y_ind = 4.85
    head_box(hx, y_ind, hw, hh, "归纳头", "41.14  42.48  42.51", PURPLE)

    # Output 复制头
    y_copy = 4.05
    head_box(hx, y_copy, hw, hh, "Output 复制头", "27.20", TEAL)

    # 第 44 层前馈
    y_ffn = 3.65
    head_box(hx, y_ffn, hw, 0.50, "第 44 层前馈", "梯度投影 0.72", NAVY)

    # K 匹配头
    y_kmatch = 2.85
    head_box(hx, y_kmatch, hw, hh, "K 匹配头", "45.8  45.9  45.11  45.13", ORANGE)

    # K 锁定头
    y_lock = 2.05
    head_box(hx, y_lock, hw, hh, "K 锁定头", "48.3", GREEN)

    # 冒号偏向头
    y_colon_h = 1.25
    head_box(hx, y_colon_h, hw, hh, "冒号偏向头", "58.60", RED)

    # ===== 右侧：输出 =====
    ox = 6.95
    ow, oh = 1.50, 0.55

    y_out = 2.45
    ax.add_patch(FancyBboxPatch(
        (ox - ow / 2, y_out - oh / 2), ow, oh,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=GREEN, edgecolor=GREEN, linewidth=1.0, zorder=3,
    ))
    ax.text(ox, y_out, "预测 Output\n第一格", ha="center", va="center",
            fontsize=8, fontproperties=fp("bold"), color="white", zorder=5,
            linespacing=1.2)

    # ===== 箭头 =====
    # 上一例query末格 →归纳头 (Key/Value)
    arrow(px + pw / 2, y_prev_q, hx - hw / 2, y_ind, PURPLE)
    kv_label((px + pw / 2 + hx - hw / 2) / 2, y_prev_q + 0.12, "K/V")

    # 上一例Output第一格 → Output复制头 (Key/Value)
    arrow(px + pw / 2, y_prev_out, hx - hw / 2, y_copy, TEAL)
    kv_label((px + pw / 2 + hx - hw / 2) / 2, y_prev_out + 0.12, "K/V")

    # 本例query末格 → K匹配头 (Query)
    arrow(px + pw / 2, y_cur_q, hx - hw / 2, y_kmatch + 0.10, ORANGE)
    q_label((px + pw / 2 + hx - hw / 2) / 2, y_cur_q + 0.12, "Q")

    # 赢家第K格 → K匹配头 (Key/Value)
    arrow(px + pw / 2, y_k, hx - hw / 2, y_kmatch - 0.10, GREEN)
    kv_label((px + pw / 2 + hx - hw / 2) / 2, y_k - 0.12, "K/V")

    # 冒号位置 → 冒号偏向头 (Key/Value)
    arrow(px + pw / 2, y_colon, hx - hw / 2, y_colon_h, RED)
    kv_label((px + pw / 2 + hx - hw / 2) / 2, y_colon + 0.12, "K/V")

    # 归纳头 → 第44层前馈 (Query)
    arrow(hx, y_ind - hh / 2, hx, y_ffn + 0.25, PURPLE)
    q_label(hx + 0.15, (y_ind - hh / 2 + y_ffn + 0.25) / 2, "Q")

    # 第44层前馈 → K匹配头 (Query)
    arrow(hx, y_ffn - 0.25, hx, y_kmatch + hh / 2, NAVY)
    q_label(hx + 0.15, (y_ffn - 0.25 + y_kmatch + hh / 2) / 2, "Q")

    # K匹配头 → K锁定头 (Query)
    arrow(hx, y_kmatch - hh / 2, hx, y_lock + hh / 2, ORANGE)
    q_label(hx + 0.15, (y_kmatch - hh / 2 + y_lock + hh / 2) / 2, "Q")

    # K锁定头 → 输出
    arrow(hx + hw / 2, y_lock, ox - ow / 2, y_out - 0.05, GREEN)

    # Output复制头 → 输出 (旁路)
    arrow(hx + hw / 2, y_copy, ox - ow / 2, y_out + 0.08, TEAL, 0.7, "-|>")

    # 冒号偏向头 → 输出 (旁路，第一例)
    arrow(hx + hw / 2, y_colon_h, ox - ow / 2, y_out - 0.12, RED, 0.7, "-|>")

    # ===== 图例 =====
    leg_y = 0.15
    items = [
        ("K/V", "键/值输入"),
        ("Q", "查询输入"),
        ("→", "输出方向"),
    ]
    lx = 0.50
    for sym, label in items:
        ax.text(lx, leg_y, sym, ha="center", va="center",
                fontsize=7, fontproperties=fp("bold"), color=INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec=SUB, lw=0.5))
        ax.text(lx + 0.30, leg_y, label, ha="left", va="center",
                fontsize=7, fontproperties=fp("regular"), color=INK, zorder=5)
        lx += 1.20

    fig.savefig(OUT / "attribution_circuit.png", dpi=300, facecolor="white")
    plt.close(fig)
    print("circuit v2", W, H)


if __name__ == "__main__":
    draw()
