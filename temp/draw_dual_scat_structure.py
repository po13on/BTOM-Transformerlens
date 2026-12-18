# -*- coding: utf-8 -*-
"""散点匹配数据集（dual_scat）0000 的结构图，类似图 1。"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects as pe
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
OUT = ROOT / "temp"
FONT_DIR = OUT / "fonts"
sys.path.insert(0, str(ROOT))
from seeds.common import show_colored_grid

REG = str(FONT_DIR / "NotoSansCJKsc-Regular.otf")
BOLD = str(FONT_DIR / "NotoSansCJKsc-Bold.otf")
NUM = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font_manager.fontManager.addfont(REG)
font_manager.fontManager.addfont(BOLD)
FONT = font_manager.FontProperties(fname=REG)
FNTB = font_manager.FontProperties(fname=BOLD)
FNUM = font_manager.FontProperties(fname=NUM)

RGB = {0:(0,0,0),1:(0,116,217),2:(255,65,54),3:(46,204,64),4:(255,220,0),5:(160,160,160),6:(240,18,190),7:(255,133,27),8:(127,219,255),9:(135,12,37),10:(255,255,255)}
WINNER = "#1B7A3A"

def ink(v):
    r,g,b = RGB[v]
    return "white" if 0.299*r+0.587*g+0.114*b < 150 else "black"

def stroke(patch, lw):
    patch.set_path_effects([pe.Stroke(linewidth=lw+2.2, foreground="white"), pe.Normal()])
    return patch

def main():
    challenges = json.loads((ROOT/"data/dual_scat/test_challenges.json").read_text())
    solutions = json.loads((ROOT/"data/dual_scat/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    gold = solutions["move_to_match_0000"][0]
    examples = [
        ("示例 1　赢家 C", task["train"][0]["input"], task["train"][0]["output"], True),
        ("示例 2　赢家 A", task["train"][1]["input"], task["train"][1]["output"], True),
        ("示例 3　赢家 A", task["train"][2]["input"], task["train"][2]["output"], True),
        ("问题　待预测", task["test"][0]["input"], gold, False),
    ]
    # dual_scat: grid is 3 rows × 13 cols (A|sep|B|sep|C|sep|query)
    # query is 3×1 (col 12), output is 1×3
    height, gap, width, q_col = 3, 3, 13, 12
    out_w = 3  # output is 1×3
    out_col = width + 2  # output starts after a gap
    total_w = out_col + out_w
    total_h = height * 4 + gap * 3
    board = np.full((total_h, total_w), 10, dtype=int)
    tops = [i * (height + gap) for i in range(4)]
    for i, (_t, canvas, output, shown) in enumerate(examples):
        board[tops[i]:tops[i]+height, :width] = np.array(canvas, dtype=int)
        if shown:
            out = np.array(output, dtype=int)
            board[tops[i]:tops[i]+out.shape[0], out_col:out_col+out.shape[1]] = out

    fig, ax = plt.subplots(figsize=(11.0, 9.0))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            v = int(board[r, c])
            if v == 10:
                continue
            ax.text(c+0.5, r+0.5, str(v), ha="center", va="center", fontsize=12,
                    color=ink(v), fontproperties=FNUM, zorder=3)

    # winner outlines (first 3 examples)
    # dual_scat 0000 winners: ex1=C(start=8), ex2=A(start=0), ex3=A(start=0)
    starts = [8, 0, 0]
    for top, start in zip(tops[:3], starts):
        rect = FancyBboxPatch(
            (start - 0.08, top - 0.08), 3.16, 3.16,
            boxstyle="round,pad=0,rounding_size=0.12",
            fill=False, edgecolor=WINNER, linewidth=2.2, zorder=4, clip_on=False,
        )
        ax.add_patch(stroke(rect, 2.2))
        ax.text(start + 3.35, top + 0.1, "赢家", ha="left", va="center", fontsize=10,
                color=WINNER, fontproperties=FONT, zorder=6)

    # output 取值位置标记：固定取赢家网格的 (0,1)上中、(0,2)上右、(2,2)下右
    out_positions = [(0, 1), (0, 2), (2, 2)]
    for top, start in zip(tops[:3], starts):
        for (r, c) in out_positions:
            gx = start + c
            gy = top + r
            rect = Rectangle((gx, gy), 1, 1, fill=False, edgecolor="#0F6F8C",
                             linewidth=1.4, linestyle=(0, (3, 2)), zorder=5, clip_on=False)
            ax.add_patch(stroke(rect, 1.4))

    # query 标记：dual_scat 的 query 是 3×1 的格位编号
    for top in tops:
        rect = Rectangle((q_col, top), 1, 3, fill=False, edgecolor="#5B2C6F", linewidth=1.6, zorder=5, clip_on=False)
        ax.add_patch(stroke(rect, 1.6))
        ax.text(q_col + 0.5, top - 0.35, "query", ha="center", va="center", fontsize=9,
                color="#5B2C6F", fontproperties=FONT, zorder=6)

    # output 标记
    for top, (_t, _c, _o, shown) in zip(tops, examples):
        if shown:
            rect = Rectangle((out_col, top), out_w, 1, fill=False, edgecolor="#0F6F8C", linewidth=1.6, zorder=5, clip_on=False)
            ax.add_patch(stroke(rect, 1.6))
            ax.text(out_col + out_w / 2, top - 0.35, "Output", ha="center", va="center", fontsize=9,
                    color="#0F6F8C", fontproperties=FONT, zorder=6)
        else:
            # test: dashed box with ?
            rect = Rectangle((out_col, top), out_w, 1, fill=False, edgecolor="#444444",
                             linewidth=1.8, linestyle=(0, (4, 2)), zorder=5, clip_on=False)
            ax.add_patch(stroke(rect, 1.8))
            ax.text(out_col + out_w / 2, top + 0.5, "?", ha="center", va="center", fontsize=14,
                    color="#444444", fontproperties=FNUM, zorder=6)
            ax.text(out_col + out_w / 2, top - 0.35, "Output", ha="center", va="center", fontsize=9,
                    color="#444444", fontproperties=FONT, zorder=6)

    # row labels
    for i, (title, *_r) in enumerate(examples):
        ax.text(-0.8, tops[i] + 1.5, title, ha="right", va="center", fontsize=11, fontproperties=FNTB)

    # column labels
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("query", 12.5), ("Output", out_col + 1.5)):
        ax.text(x, -0.9, text, ha="center", va="center", fontsize=11, fontproperties=FONT)

    # note
    note = ("散点匹配：query 是 3×1 的颜色值列；\n"
            "Output 是赢家网格在固定三格（上中、上右、下右）的值，\n"
            "写成 1×3 的行。蓝框标出取值位置。")
    ax.text(0.0, total_h + 0.7, note, ha="left", va="top", fontsize=9.5, fontproperties=FONT,
            color="#444444")

    ax.set_xlim(-4.0, total_w + 2.0)
    ax.set_ylim(total_h + 3.0, -1.6)
    fig.tight_layout()
    out_path = OUT / "dual_scat_structure_0000.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    print(out_path)

if __name__ == "__main__":
    main()
