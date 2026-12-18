# -*- coding: utf-8 -*-
"""图 2 重绘：只画示例 2 与测试问题两行（这两行 (48,3) 锁定第 K 格）。
去掉图内标题；线宽随注意力强度变化。
"""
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

FONT = font_manager.FontProperties(fname="/home/hushengchun/project/BTOM-transformerlens/temp/fonts/NotoSansCJKsc-Regular.otf")
NUM = font_manager.FontProperties(fname="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
RGB = {
    0:(0,0,0),1:(0,116,217),2:(255,65,54),3:(46,204,64),4:(255,220,0),
    5:(160,160,160),6:(240,18,190),7:(255,133,27),8:(127,219,255),9:(135,12,37),10:(255,255,255),
}
PURPLE, RED, GREEN, ORANGE = "#5B2C6F", "#8C1D18", "#1B7A3A", "#C46B00"
BLUE, TEAL, NAVY, BROWN = "#1A4F8B", "#0E6670", "#243040", "#7B3F00"


def ink(v):
    r,g,b = RGB[v]
    return "white" if 0.299*r+0.587*g+0.114*b < 150 else "black"


def main():
    challenges = json.loads((ROOT/"data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT/"data/scat_targeted/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    gold = solutions["move_to_match_0000"][0]
    # 四行：补上示例 1，才能画 K→示例1 Output，以及 Output 第一格→赢家对应格。
    rows = [
        ("示例 1　赢家 C", task["train"][0]["input"], task["train"][0]["output"], 8, True),
        ("示例 2　赢家 A", task["train"][1]["input"], task["train"][1]["output"], 0, True),
        ("示例 3　赢家 B", task["train"][2]["input"], task["train"][2]["output"], 4, True),
        ("问题", task["test"][0]["input"], gold, 8, False),
    ]
    height, gap, width, out_col = 3, 2, 14, 15
    total_w = out_col + 2
    total_h = height * 4 + gap * 3
    board = np.full((total_h, total_w), 10, dtype=int)
    tops = [i * (height + gap) for i in range(4)]
    for i, (_t, canvas, output, _start, shown) in enumerate(rows):
        board[tops[i]:tops[i] + height, :width] = np.array(canvas, dtype=int)
        if shown:
            out = np.array(output, dtype=int)
            board[tops[i]:tops[i] + out.shape[0], out_col:out_col + out.shape[1]] = out

    fig, ax = plt.subplots(figsize=(12.6, 12.2))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            v=int(board[r,c])
            if v==10: continue
            ax.text(c+0.5, r+0.5, str(v), ha="center", va="center", fontsize=13,
                    color=ink(v), fontproperties=NUM, zorder=3)

    def stroke(patch, lw):
        patch.set_path_effects([pe.Stroke(linewidth=lw+2.2, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, color, lw=2.0, dashed=False, alpha=1.0):
        # 线停在箭头之前，箭头单独用更高图层，避免线的白边盖住箭头。
        x1, y1 = points[-2]
        x2, y2 = points[-1]
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5 or 1.0
        gap = min(0.28, length * 0.45)
        t = gap / length
        stop = (x2 - dx * t, y2 - dy * t)
        shaft_pts = list(points[:-1]) + [stop]
        verts = [(x, y) for x, y in shaft_pts]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        shaft = FancyArrowPatch(
            path=path, arrowstyle="-", linewidth=lw, color=color,
            linestyle=(0, (4, 2)) if dashed else "-",
            alpha=alpha, zorder=4, clip_on=False,
        )
        stroke(shaft, lw)
        head = FancyArrowPatch(
            stop, (x2, y2), arrowstyle="-|>", mutation_scale=16, linewidth=lw,
            color=color, alpha=alpha, zorder=9, clip_on=False,
        )
        ax.add_patch(head)

    def box(col,row,color,lw=1.8):
        rect=Rectangle((col,row),1,1,fill=False,edgecolor=color,linewidth=lw,zorder=5,clip_on=False)
        stroke(rect,lw)

    def tag(col, row, text, color, place="below"):
        # 纯文字，放在格子外的空白里，不盖数字，也不压邻格。
        face = NUM if text.isascii() else FONT
        if place == "left":
            x, y, ha, va = col - 0.08, row + 0.18, "right", "center"
        else:
            x, y, ha, va = col + 0.78, row + 1.18, "center", "center"
        ax.text(x, y, text, ha=ha, va=va, fontsize=8, color=color, fontproperties=face,
                zorder=7, path_effects=[pe.withStroke(linewidth=1.4, foreground="white")])

    def center(c,r): return c+0.5, r+0.5

    starts = [8, 0, 4, 8]
    # 紫：后一行的 query 末格看上一行的 query 末格。
    # 出去的线和进来的箭头错开一行高度，避免线从箭头尖穿出去。
    for i, gutter in ((3, 17.6), (2, 17.0), (1, 16.4)):
        y_out = tops[i] + 2.28
        y_in = tops[i - 1] + 2.72
        route([(14.02, y_out), (gutter, y_out), (gutter, y_in), (14.02, y_in)], PURPLE, 1.7)
    # 红：各行 query 末格看本例第 K 格。标过的是 (48,3)。
    for i, score in enumerate((None, None, None, None)):
        edge, low = tops[i] + 3.04, tops[i] + 3.42
        qx, kx = 13.5, starts[i] + 1.5
        route([(qx, edge), (qx, low), (kx, low), (kx, edge)], RED, 2.1)
        if score is not None:
            ax.text((qx + kx) / 2, low + 0.18, f"{score:.3f}", ha="center", va="center",
                    fontsize=9, color=RED, fontproperties=NUM, zorder=7,
                    path_effects=[pe.withStroke(linewidth=2.4, foreground="white")])
    # 绿：第 K 格 → 上一例 Output 第一格（该块最上行、最左格），从右侧进入，不穿过下面那一格。
    for i, gutter in ((3, 18.55), (2, 19.15), (1, 19.75)):
        y_gap = tops[i] + 3.55
        y_dst = tops[i - 1] + 0.5
        kx = starts[i] + 1.5
        route([(kx, tops[i] + 3.04), (kx, y_gap), (gutter, y_gap), (gutter, y_dst),
               (out_col + 1.06, y_dst)], GREEN, 1.5, dashed=True)
    # 橙：第 K 格（赢家内列 start+1）→ 上一例第 K 格的左沿。
    for i in (3, 2, 1):
        route([(starts[i] + 1.15, tops[i] + 2.5), (starts[i] + 1.0, tops[i] + 3.85),
               (-0.85, tops[i] + 3.85), (-0.85, tops[i - 1] + 2.5),
               (starts[i - 1] + 1.28, tops[i - 1] + 2.5)], ORANGE, 1.5)

    # 示例 1 的 Output 第一格（3）来自赢家 C 的对应格，同为第 0 行第 1 列。
    route([(out_col + 0.15, tops[0] + 0.5), (9.5, tops[0] + 0.5)], BROWN, 1.8)
    box(9, tops[0], BROWN, 1.6)

    q_row = 3
    final = (16.45, tops[q_row] + 2.15)
    # 最终位置 → 问题 query 末格
    route([(final[0] - 1.15, final[1]), (13.95, tops[q_row] + 2.5)], BLUE, 1.8)
    # 最终位置 → 上一例（示例 3）Output 第一格
    route([
        (final[0] + 1.15, final[1]),
        (20.3, final[1]),
        (20.3, tops[2] + 0.5),
        (out_col + 1.06, tops[2] + 0.5),
    ], TEAL, 1.7)
    # 最终位置 → Copy：问题赢家 C 第一行第 2 格，数字 7
    route([
        (final[0], final[1] - 0.42),
        (final[0], tops[q_row] - 0.55),
        (9.5, tops[q_row] - 0.55),
        (9.5, tops[q_row] + 0.15),
    ], NAVY, 1.8)
    box(9, tops[q_row], NAVY, 1.6)
    fb = FancyBboxPatch(
        (final[0] - 1.05, final[1] - 0.38), 2.1, 0.76,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor="white", edgecolor=BLUE, linewidth=1.5, zorder=6, clip_on=False,
    )
    ax.add_patch(fb)
    ax.text(final[0], final[1], "最终位置", ha="center", va="center", fontsize=10,
            color=BLUE, fontproperties=FONT, zorder=7)

    for i, (top, start, shown) in enumerate(zip(tops, starts, [True, True, True, False])):
        box(start + 1, top + 2, RED, 1.7)
        tag(start + 1, top + 2, "K", RED, "below")
        tag(13, top + 2, "末", PURPLE, "below")
        if shown:
            box(out_col, top, GREEN, 1.6)
            # 示例 3 才标 “1”。上面两条 Output 旁不标数字。
            if i >= 2:
                tag(out_col, top, "1", GREEN, "left")
    q_top = tops[3]
    qrect = Rectangle((out_col, q_top), 1, 1, fill=False, edgecolor="#444444",
                      linewidth=1.6, linestyle=(0, (4, 2)), zorder=5, clip_on=False)
    stroke(qrect, 1.6)
    ax.text(out_col + 0.5, q_top + 0.5, "?", ha="center", va="center", fontsize=14,
            color="#444444", fontproperties=NUM, zorder=6)

    for i,(title,*_r) in enumerate(rows):
        ax.text(-1.3, tops[i]+1.5, title, ha="right", va="center", fontsize=12, fontproperties=FONT)
    for text,x in (("A",1.5),("B",5.5),("C",9.5),("query",12.5),("Output",15.5)):
        ax.text(x,-0.8,text,ha="center",va="center",fontsize=12,fontproperties=FONT)

    handles=[
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=1.8,color=PURPLE),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=2.2,color=RED),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=1.6,color=GREEN),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=1.6,color=ORANGE),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=1.8,color=BLUE),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=1.7,color=TEAL),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=1.8,color=NAVY),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=11,linewidth=1.8,color=BROWN),
    ]
    ax.legend(handles,[
        "紫：query 末格 → 上一例 query 末格　(41,14) (42,48) (42,51)",
        "红：query 末格 → 本例第 K 格；(48,3)，含示例 2",
        "绿：第 K 格 → 上一例 Output 第一格　(27,20)；示例 2 的 K 指向示例 1",
        "橙：第 K 格 → 上一例第 K 格",
        "蓝：最终位置 → 问题 query 末格　(51,16) (47,43) (51,20)",
        "青：最终位置 → 上一例 Output 第一格　(41,32) (41,15) (41,11)",
        "黑：最终位置 → Copy（问题赢家第一行第 2 格的 7）　(54,22) (52,51) (55,39)",
        "褐：示例 1 Output 第一格 → 赢家对应格　(45,11)",
    ], loc="upper center", bbox_to_anchor=(0.5,-0.04), ncol=1, frameon=False, prop=FONT)
    ax.set_xlim(-3.6, 21.2)
    ax.set_ylim(total_h + 5.2, -2.4)
    fig.tight_layout()
    out=ROOT/"temp/chain_0000.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)


if __name__=="__main__":
    main()
