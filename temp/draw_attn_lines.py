#!/usr/bin/env python3
"""把 move_to_match_0000 前两个例子按 show_colored_grid 画出来，并标出关注线。

箭头从发出关注的位置指向被看到的位置。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from export_mtm_csv import find_output_subgrid, split_canvas
from qfirst_outn import shared_first
from qlast_outn import shared_k
from seeds.common import show_colored_grid

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RGB = {
    0: (0, 0, 0),
    1: (0, 116, 217),
    2: (255, 65, 54),
    3: (46, 204, 64),
    4: (255, 220, 0),
    5: (160, 160, 160),
    6: (240, 18, 190),
    7: (255, 133, 27),
    8: (127, 219, 255),
    9: (135, 12, 37),
    10: (255, 255, 255),
}


def ink(value: int) -> str:
    r, g, b = RGB[value]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def winner_origin(cands, output):
    name, origin = None, None
    from query_index_chain import pick_winner

    name, origin = pick_winner(cands, output)
    return name, origin


def fourth_block_cols(canvas):
    seps = [c for c in range(len(canvas[0])) if all(int(canvas[r][c]) == 10 for r in range(len(canvas)))]
    start = 0
    blocks = []
    for c in seps + [len(canvas[0])]:
        if c > start:
            blocks.append(list(range(start, c)))
        start = c + 1
    return blocks


def query_positions(canvas):
    cols = fourth_block_cols(canvas)[3]
    cells = [(r, c) for r in range(len(canvas)) for c in cols if int(canvas[r][c]) != 10]
    return cells


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    task = json.loads(json.dumps(challenges["move_to_match_0000"]))
    gold = solutions["move_to_match_0000"][0]
    task["test"][0]["output"] = gold
    k = shared_k(task, gold)
    f = shared_first(task, gold)
    if k is None or f is None:
        raise SystemExit(f"missing index k={k} f={f}")

    examples = []
    for ex in task["train"][:2]:
        cands, _query = split_canvas(ex["input"])
        name, origin = winner_origin(cands, ex["output"])
        blocks = fourth_block_cols(ex["input"])
        starts = {letter: blocks[i][0] for i, letter in enumerate("ABC")}
        qpos = query_positions(ex["input"])
        kr, kc = divmod(k, 3)
        fr, fc = divmod(f, 3)
        r0, c0 = origin
        sources = [
            (r0 + i, starts[name] + c0 + j)
            for i in range(len(ex["output"]))
            for j in range(len(ex["output"][0]))
        ]
        examples.append(
            {
                "canvas": ex["input"],
                "output": ex["output"],
                "name": name,
                "qfirst": qpos[0],
                "qlast": qpos[-1],
                "f": (fr, starts[name] + fc),
                "kpos": (kr, starts[name] + kc),
                "copy": sources[0],
                "sources": sources,
            }
        )

    gap = 2
    sep = 1
    height = 3
    width = 14
    out_w = 2
    total_w = width + sep + out_w
    total_h = height * 2 + gap
    board = np.full((total_h, total_w), 10, dtype=int)
    out_col = width + sep
    for i, ex in enumerate(examples):
        top = i * (height + gap)
        board[top : top + height, :width] = np.array(ex["canvas"], dtype=int)
        out = np.array(ex["output"], dtype=int)
        board[top : top + out.shape[0], out_col : out_col + out.shape[1]] = out
        ex["top"] = top
        ex["out_col"] = out_col

    fig, ax = plt.subplots(figsize=(13.2, 7.4))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(
                c + 0.5,
                r + 0.5,
                str(value),
                ha="center",
                va="center",
                fontsize=11,
                color=ink(value),
                fontproperties=FONT,
            )

    def shift(pos, top):
        return pos[0] + top, pos[1]

    styles = {
        "F": {"color": "#143D73", "lw": 2.0, "rad": 0.25, "label": "query 第一格 → 第 F 格"},
        "K": {"color": "#8C1D18", "lw": 2.0, "rad": -0.25, "label": "query 末格 → 第 K 格"},
        "写": {"color": "#111111", "lw": 1.8, "rad": 0.18, "label": ":\\n → 答案第一格的来源"},
        "抄": {"color": "#5C6570", "lw": 1.1, "rad": 0.35, "label": "答案格 → 自己的来源格"},
        "传": {"color": "#5B2C6F", "lw": 2.0, "rad": 0.0, "label": "后一例 query 末格 → 前一例 query 末格"},
    }

    def arrow(src, dst, kind, rad=None):
        style = styles[kind]
        dist = max(((src[0] - dst[0]) ** 2 + (src[1] - dst[1]) ** 2) ** 0.5, 1.0)
        curve = (0.55 / dist) if rad is None else rad
        if rad is None and kind == "K":
            curve = -curve
        a = FancyArrowPatch(
            (src[1] + 0.5, src[0] + 0.5),
            (dst[1] + 0.5, dst[0] + 0.5),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=style["lw"],
            color=style["color"],
            connectionstyle=f"arc3,rad={curve}",
            shrinkA=7,
            shrinkB=9,
            zorder=4,
            clip_on=False,
        )
        a.set_path_effects([pe.Stroke(linewidth=style["lw"] + 2.4, foreground="white"), pe.Normal()])
        ax.add_patch(a)

    def mark(pos, letter, color):
        ax.text(
            pos[1] + 0.82,
            pos[0] + 0.18,
            letter,
            ha="center",
            va="center",
            fontsize=7,
            color=color,
            fontproperties=FONT,
            zorder=6,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )

    for ex in examples:
        top = ex["top"]
        qf = shift(ex["qfirst"], top)
        ql = shift(ex["qlast"], top)
        fpos = shift(ex["f"], top)
        kpos = shift(ex["kpos"], top)
        arrow(qf, fpos, "F")
        arrow(ql, kpos, "K")
        mark(fpos, "F", styles["F"]["color"])
        mark(kpos, "K", styles["K"]["color"])
        colon = (top + 0.0, width)  # 分隔列上、对齐答案第一行
        arrow((colon[0], colon[1]), shift(ex["copy"], top), "写", rad=-0.08)
        ax.text(
            width + 0.5,
            top + 0.5,
            ":\\n",
            ha="center",
            va="center",
            fontsize=8,
            color="#111111",
            fontproperties=FONT,
            zorder=5,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )
        for n, src in enumerate(ex["sources"]):
            out_r = top + n // out_w
            out_c = out_col + n % out_w
            arrow((out_r, out_c), shift(src, top), "抄", rad=0.012 * (n - 1.5))

    e1, e2 = examples
    # 绕到 Output 右侧，避免穿过格子。
    arrow(shift(e2["qlast"], e2["top"]), shift(e1["qlast"], e1["top"]), "传", rad=-0.45)

    for i, title in enumerate(("示例 1", "示例 2")):
        top = i * (height + gap)
        ax.text(-0.15, top + 1.5, title, ha="right", va="center", fontsize=12, fontproperties=FONT)
    headers = (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 12.5), ("Output", 15.5))
    for text, x in headers:
        ax.text(x, -0.55, text, ha="center", va="bottom", fontsize=11, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=s["lw"], color=s["color"])
        for s in styles.values()
    ]
    ax.legend(
        handles,
        [s["label"] for s in styles.values()],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=3,
        frameon=False,
        prop=FONT,
    )
    ax.set_xlim(-1.6, total_w + 1.3)
    ax.set_ylim(total_h + 0.35, -1.15)
    ax.set_title("move_to_match_0000　箭头从关注的位置指向被看到的格子", fontproperties=FONT, fontsize=13, pad=12)
    fig.tight_layout()
    out = ROOT / "temp/attn_lines_0000.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)
    print("K", k, "F", f)
    for i, ex in enumerate(examples, 1):
        print(i, "winner", ex["name"], "qfirst", ex["qfirst"], "qlast", ex["qlast"], "F", ex["f"], "K", ex["kpos"], "copy", ex["copy"], "sources", ex["sources"])


if __name__ == "__main__":
    main()
