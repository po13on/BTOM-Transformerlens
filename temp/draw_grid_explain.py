#!/usr/bin/env python3
"""方格数据 move_to_match_0011：把先前和最近的关注画在同一张格子图上。

箭头从发出关注的位置指向被看到的格子。示例 1 的 output 第一格，同色第一格和正确对应格不是同一格。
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
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as MPath

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))

from export_mtm_csv import find_output_subgrid, split_canvas
from seeds.common import show_colored_grid

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
RGB = {
    0: (0, 0, 0), 1: (0, 116, 217), 2: (255, 65, 54), 3: (46, 204, 64),
    4: (255, 220, 0), 5: (160, 160, 160), 6: (240, 18, 190), 7: (255, 133, 27),
    8: (127, 219, 255), 9: (135, 12, 37), 10: (255, 255, 255),
}


def ink(value: int) -> str:
    r, g, b = RGB[value]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 150 else "black"


def blocks_of(canvas):
    seps = [c for c in range(len(canvas[0])) if all(int(canvas[r][c]) == 10 for r in range(len(canvas)))]
    start, blocks = 0, []
    for c in seps + [len(canvas[0])]:
        if c > start:
            blocks.append(list(range(start, c)))
        start = c + 1
    return blocks


def flat(grid):
    return [int(v) for row in grid for v in row]


def shared_index(task, which):
    """which: 0 首格，-1 末格。三个例子里赢家对上该数字的唯一位置。"""
    found = None
    for ex in task["train"]:
        cands, query = split_canvas(ex["input"])
        hits = []
        for name, grid in zip("ABC", cands):
            origins = find_output_subgrid(grid, ex["output"])
            if len(origins) == 1:
                hits.append((name, grid))
        if len(hits) != 1:
            return None
        _name, grid = hits[0]
        digit = flat(query)[which]
        cells = flat(grid)
        here = {i for i, value in enumerate(cells) if value == digit}
        found = here if found is None else found & here
    if not found or len(found) != 1:
        return None
    return found.pop()


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    task = challenges["move_to_match_0011"]
    f_index = shared_index(task, 0)
    k_index = shared_index(task, -1)
    if f_index is None or k_index is None:
        raise SystemExit(f"F={f_index} K={k_index}")

    parsed = []
    for ex in task["train"][:2]:
        cands, query = split_canvas(ex["input"])
        hits = []
        for name, grid in zip("ABC", cands):
            origins = find_output_subgrid(grid, ex["output"])
            if len(origins) == 1:
                hits.append((name, origins[0], grid))
        if len(hits) != 1:
            raise SystemExit("winner not unique")
        name, origin, grid = hits[0]
        cols = blocks_of(ex["input"])
        starts = {letter: cols[i][0] for i, letter in enumerate("ABC")}
        qpos = [(r, c) for r in range(len(ex["input"])) for c in cols[3] if int(ex["input"][r][c]) != 10]
        values = flat(grid)
        out = flat(ex["output"])
        r0, c0 = origin
        sources = []
        earlys = []
        for k, digit in enumerate(out):
            orow, ocol = divmod(k, 2)
            src = (r0 + orow) * 3 + (c0 + ocol)
            early = next(i for i, value in enumerate(values) if value == digit)
            sources.append((src // 3, starts[name] + src % 3))
            earlys.append((early // 3, starts[name] + early % 3))
        fr, fc = divmod(f_index, 3)
        kr, kc = divmod(k_index, 3)
        parsed.append(
            {
                "canvas": ex["input"],
                "output": ex["output"],
                "name": name,
                "qfirst": qpos[0],
                "qlast": qpos[-1],
                "f": (fr, starts[name] + fc),
                "kpos": (kr, starts[name] + kc),
                "sources": sources,
                "earlys": earlys,
                "left": [(r, starts[name]) for r in range(3)],
            }
        )

    height, gap = 3, 2
    width = len(parsed[0]["canvas"][0])
    out_col = width + 1
    total_w = out_col + 2
    total_h = height * 2 + gap
    board = np.full((total_h, total_w), 10, dtype=int)
    for i, ex in enumerate(parsed):
        top = i * (height + gap)
        board[top : top + height, :width] = np.array(ex["canvas"], dtype=int)
        out = np.array(ex["output"], dtype=int)
        board[top : top + 2, out_col : out_col + 2] = out
        ex["top"] = top

    fig, ax = plt.subplots(figsize=(14.6, 8.6))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(c + 0.5, r + 0.5, str(value), ha="center", va="center", fontsize=12, color=ink(value), fontproperties=FONT, zorder=3)

    styles = {
        "F": ("#143D73", 2.0, "query 首格 → 第 F 格　(39,35) 等"),
        "K": ("#8C1D18", 2.0, "query 末格 → 第 K 格　(48,3) (45,8)"),
        "冒": ("#111111", 2.1, "冒号 → 正确候选左边一列　(58,60) (52,51) (54,22)"),
        "同": ("#C46B00", 2.2, "output 第 1 格 → 同色第一格　(41,44) (45,11) (38,36) (42,7)"),
        "对1": ("#1B7A3A", 1.8, "output 第 1 格 → 正确对应格　(45,8) (45,14)"),
        "对": ("#5C6570", 1.5, "output 第 2–4 格 → 各自的正确对应格　(45,11) (45,8) (41,44)"),
        "传": ("#5B2C6F", 2.0, "后一例 query 末格 → 前一例　(45,33) (42,51)"),
    }

    def arrow(src, dst, kind, rad, linestyle="-"):
        color, lw, _label = styles[kind]
        patch = FancyArrowPatch(
            (src[1] + 0.5, src[0] + 0.5),
            (dst[1] + 0.5, dst[0] + 0.5),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            linestyle=linestyle,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=8,
            shrinkB=10,
            zorder=4,
            clip_on=False,
        )
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.6, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def tag(pos, text, color):
        ax.text(
            pos[1] + 0.78, pos[0] + 0.18, text, ha="center", va="center", fontsize=8, color=color,
            fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
        )

    def route(points, kind):
        color, lw, _label = styles[kind]
        verts = [(p[1] + 0.5, p[0] + 0.5) for p in points]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        patch = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=12, linewidth=lw, color=color, zorder=4, clip_on=False)
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.6, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def box(col, row, color, lw=1.8):
        rect = Rectangle((col, row), 1, 1, fill=False, edgecolor=color, linewidth=lw, zorder=5, clip_on=False)
        rect.set_path_effects([pe.Stroke(linewidth=lw + 1.4, foreground="white"), pe.Normal()])
        ax.add_patch(rect)

    ex1, ex2 = parsed
    top = ex1["top"]
    arrow((ex1["qfirst"][0] + top, ex1["qfirst"][1]), (ex1["f"][0] + top, ex1["f"][1]), "F", 0.10)
    arrow((ex1["qlast"][0] + top, ex1["qlast"][1]), (ex1["kpos"][0] + top, ex1["kpos"][1]), "K", -0.42)
    tag((ex1["f"][0] + top, ex1["f"][1]), "F", styles["F"][0])
    tag((ex1["kpos"][0] + top, ex1["kpos"][1]), "K", styles["K"][0])
    # 冒号放在 query 和 output 之间，从格子上方绕到赢家左边一列。
    colon = (top + 1, width)
    ax.text(colon[1] + 0.5, colon[0] + 0.5, ":", ha="center", va="center", fontsize=14, color="#111111", fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    left_mid = (ex1["left"][1][0] + top, ex1["left"][1][1])
    sky = top - 1.15
    route([colon, (sky, colon[1]), (sky, left_mid[1] - 0.85), (left_mid[0], left_mid[1] - 0.85), left_mid], "冒")
    column = Rectangle((ex1["left"][0][1], top), 1, 3, fill=False, edgecolor=styles["冒"][0], linewidth=1.7, zorder=5, clip_on=False)
    column.set_path_effects([pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()])
    ax.add_patch(column)
    # 第 1 格：橙线从上方绕到同色第一格，绿虚线从下方绕到正确对应格。
    out1 = (top, out_col)
    early = (ex1["earlys"][0][0] + top, ex1["earlys"][0][1])
    src1 = (ex1["sources"][0][0] + top, ex1["sources"][0][1])
    arrow(out1, early, "同", 0.32)
    arrow(out1, src1, "对1", -0.38, linestyle=(0, (4, 1.8)))
    box(early[1], early[0], styles["同"][0], lw=2.2)
    box(src1[1], src1[0], styles["对1"][0], lw=2.2)
    tag(early, "同", styles["同"][0])
    tag(src1, "对", styles["对1"][0])
    box(out_col, top, "#111111", lw=1.4)
    for n, text in ((0, "1"), (1, "2"), (2, "3"), (3, "4")):
        ax.text(out_col + (n % 2) + 0.16, top + n // 2 + 0.18, text, ha="center", va="center", fontsize=7, color="white", fontproperties=FONT, zorder=6)
    rads = {1: -0.16, 2: -0.32, 3: -0.52}
    for n in range(1, 4):
        out = (top + n // 2, out_col + n % 2)
        src = (ex1["sources"][n][0] + top, ex1["sources"][n][1])
        arrow(out, src, "对", rads[n])
        box(src[1], src[0], styles["对"][0], lw=1.3)

    top2 = ex2["top"]
    arrow((ex2["qfirst"][0] + top2, ex2["qfirst"][1]), (ex2["f"][0] + top2, ex2["f"][1]), "F", -0.16)
    arrow((ex2["qlast"][0] + top2, ex2["qlast"][1]), (ex2["kpos"][0] + top2, ex2["kpos"][1]), "K", 0.20)
    tag((ex2["f"][0] + top2, ex2["f"][1]), "F", styles["F"][0])
    tag((ex2["kpos"][0] + top2, ex2["kpos"][1]), "K", styles["K"][0])
    arrow((ex2["qlast"][0] + top2, ex2["qlast"][1]), (ex1["qlast"][0] + top, ex1["qlast"][1]), "传", -0.55)

    for i, title in enumerate(("示例 1　赢家 B", "示例 2　赢家 A")):
        y = i * (height + gap) + 1.5
        ax.text(-0.25, y, title, ha="right", va="center", fontsize=12, fontproperties=FONT)
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 12.5), ("Output", 15)):
        ax.text(x, -0.62, text, ha="center", va="bottom", fontsize=12, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=lw, color=color,
                        linestyle=(0, (3, 1.6)) if key == "对1" else "-")
        for key, (color, lw, _label) in styles.items()
    ]
    ax.legend(
        handles, [item[2] for item in styles.values()],
        loc="upper center", bbox_to_anchor=(0.48, -0.04), ncol=1, frameon=False, prop=FONT,
    )
    ax.set_xlim(-2.5, total_w + 0.8)
    ax.set_ylim(total_h + 0.35, -2.05)
    ax.set_title("方格数据 move_to_match_0011　箭头从关注处指向被看到的格子", fontproperties=FONT, fontsize=14, pad=14)
    fig.tight_layout()
    out = ROOT / "temp/grid_explain_0011.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(out)
    for i, ex in enumerate(parsed, 1):
        print(i, ex["name"], "F", ex["f"], "K", ex["kpos"], "early", ex["earlys"], "src", ex["sources"], "left", ex["left"])


if __name__ == "__main__":
    main()
