# -*- coding: utf-8 -*-
"""图 3 重绘：只画两条待验证的候选关系。
最终位置 → 问题 query 末格；最终位置 → 前面示例的 Output 第一格。
无图内标题，final 改为「最终位置」。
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
PURPLE, GREEN, GRAY = "#5B2C6F", "#1B7A3A", "#666666"


def ink(v):
    r,g,b = RGB[v]
    return "white" if 0.299*r+0.587*g+0.114*b < 150 else "black"


def main():
    challenges = json.loads((ROOT/"data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT/"data/scat_targeted/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    gold = solutions["move_to_match_0000"][0]
    examples = [
        ("示例 1　赢家 C", task["train"][0]["input"], task["train"][0]["output"], 8),
        ("示例 2　赢家 A", task["train"][1]["input"], task["train"][1]["output"], 0),
        ("示例 3　赢家 B", task["train"][2]["input"], task["train"][2]["output"], 4),
        ("问题　待预测", task["test"][0]["input"], gold, 8),
    ]
    height, gap, width, out_col = 3, 2, 14, 15
    total_w, total_h = out_col + 2, height * 4 + gap * 3
    board = np.full((total_h, total_w), 10, dtype=int)
    tops = [i*(height+gap) for i in range(4)]
    for i,(t,canvas,output,start) in enumerate(examples):
        board[tops[i]:tops[i]+height, :width] = np.array(canvas, dtype=int)
        if i < 3:  # 问题行不填 Output 真值，留空白由虚线“？”表示待预测
            out = np.array(output, dtype=int)
            board[tops[i]:tops[i]+out.shape[0], out_col:out_col+out.shape[1]] = out

    fig, ax = plt.subplots(figsize=(12.0, 10.5))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            v=int(board[r,c])
            if v==10: continue
            ax.text(c+0.5, r+0.5, str(v), ha="center", va="center", fontsize=12,
                    color=ink(v), fontproperties=NUM, zorder=3)

    def stroke(patch, lw):
        patch.set_path_effects([pe.Stroke(linewidth=lw+2.0, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, color, lw=2.0, dashed=True):
        verts=[(x,y) for x,y in points]
        path=MPath(verts,[MPath.MOVETO]+[MPath.LINETO]*(len(verts)-1))
        patch=FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=14, linewidth=lw,
                              color=color, linestyle=(0,(5,3)) if dashed else "-", zorder=4, clip_on=False)
        stroke(patch, lw)

    def box(col,row,color,lw=1.8):
        rect=Rectangle((col,row),1,1,fill=False,edgecolor=color,linewidth=lw,zorder=5,clip_on=False)
        stroke(rect,lw)

    def tag(col, row, text, color, place="below"):
        face = NUM if text.isascii() else FONT
        if place == "left":
            x, y, ha, va = col - 0.08, row + 0.18, "right", "center"
        else:
            x, y, ha, va = col + 0.50, row + 1.22, "center", "center"
        ax.text(x, y, text, ha=ha, va=va, fontsize=8, color=color, fontproperties=face,
                zorder=7, path_effects=[pe.withStroke(linewidth=1.4, foreground="white")])

    # 三个例子的 output 第一格
    out0=[(out_col+0.5, t+0.5) for t in tops[:3]]
    qlast=(13.5, tops[3]+2.5)
    final=(16.2, tops[3]+2.0)

    # 标记 query 末格 与 三个 output 第一格（标签放框外，不压数字）
    box(13, tops[3]+2, PURPLE, 1.8)
    tag(13, tops[3]+2, "末", PURPLE, "below")
    for t in tops[:3]:
        box(out_col, t, GREEN, 1.7)
        tag(out_col, t, "1", GREEN, "left")
    # 问题行的 Output 与图 1 一致：第一格画虚线“？”，不写真值
    q_top=tops[3]
    rect=Rectangle((out_col, q_top), 1, 1, fill=False, edgecolor="#444444",
                   linewidth=1.8, linestyle=(0,(4,2)), zorder=5, clip_on=False)
    stroke(rect, 1.8)
    ax.text(out_col+0.5, q_top+0.5, "?", ha="center", va="center", fontsize=14,
            color="#444444", fontproperties=FONT, zorder=6)

    # 候选关系一：最终位置 → 问题 query 末格，箭头停在该格右沿。
    route([(final[0]-1.2, final[1]), (14.08, qlast[1])], PURPLE, 2.2)
    # 候选关系二：最终位置 → 示例 3 的 Output 第一格。箭头向上落在该格下沿，不指向空白，也不连到更晚的示例。
    # 从最终位置右侧上到示例 3，再从第一格的右沿进入，不穿过下面那一格。
    route([
        (final[0] + 1.2, final[1]),
        (18.4, final[1]),
        (18.4, tops[2] + 0.5),
        (out_col + 1.06, tops[2] + 0.5),
    ], GREEN, 1.8)

    # 最终位置框（写「最终位置」而非 final）
    fb=FancyBboxPatch((final[0]-1.15, final[1]-0.4), 2.3, 0.8,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="white", edgecolor=PURPLE, linewidth=1.8, zorder=6, clip_on=False)
    ax.add_patch(fb)
    ax.text(final[0], final[1], "最终位置", ha="center", va="center", fontsize=11,
            color=PURPLE, fontproperties=FONT, zorder=7)

    for i,(title,*_r) in enumerate(examples):
        ax.text(-1.3, tops[i]+1.5, title, ha="right", va="center", fontsize=11.5, fontproperties=FONT)
    for text,x in (("A",1.5),("B",5.5),("C",9.5),("query",12.5),("Output",15.5)):
        ax.text(x,-0.8,text,ha="center",va="center",fontsize=12,fontproperties=FONT)

    handles=[
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=12,linewidth=2.2,color=PURPLE,linestyle=(0,(5,3))),
        FancyArrowPatch((0,0),(1,0),arrowstyle="-|>",mutation_scale=12,linewidth=1.8,color=GREEN),
    ]
    ax.legend(handles,[
        "候选关系一：最终位置 → 问题 query 末格（选哪张候选）",
        "候选关系二：最终位置 → 示例 3 的 Output 第一格（标“1”的那一格）；更早示例不另画",
    ], loc="upper center", bbox_to_anchor=(0.5,-0.04), ncol=1, frameon=False, prop=FONT)
    ax.set_xlim(-3.4, 19.2)
    ax.set_ylim(total_h+2.2, -1.6)
    fig.tight_layout()
    out=ROOT/"temp/final_0000.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)


if __name__=="__main__":
    main()
