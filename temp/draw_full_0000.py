#!/usr/bin/env python3
"""方格数据 move_to_match_0000：三个例子加一道问题。

示例 1 画冒号看 query、冒号看正确候选，以及 output 第一格。
示例 2、示例 3 和问题的 query 末格看前面例子的 query 末格。
问题的 Final 看正确答案的来源格。
箭头从发出关注的位置指向被看到的格子。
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


def main():
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    task = challenges["move_to_match_0000"]
    gold = solutions["move_to_match_0000"][0]
    items = [(f"示例 {i}", ex["input"], ex["output"]) for i, ex in enumerate(task["train"], 1)]
    items.append(("问题", task["test"][0]["input"], gold))

    parsed = []
    for title, canvas, output in items:
        cands, query = split_canvas(canvas)
        hits = []
        for letter, grid in zip("ABC", cands):
            origins = find_output_subgrid(grid, output)
            if len(origins) == 1:
                hits.append((letter, origins[0], grid))
        if len(hits) != 1:
            raise SystemExit(f"{title} winner {hits}")
        letter, origin, grid = hits[0]
        cols = blocks_of(canvas)
        qcells = [(r, c) for r in range(len(canvas)) for c in cols[3] if int(canvas[r][c]) != 10]
        values = flat(grid)
        digit = int(output[0][0])
        early = next(i for i, value in enumerate(values) if value == digit)
        r0, c0 = origin
        start = cols["ABC".index(letter)][0]
        qflat = flat(query)
        parsed.append(
            {
                "title": title,
                "canvas": canvas,
                "output": output,
                "letter": letter,
                "qfirst": qcells[0],
                "qlast": qcells[-1],
                "left": start,
                "copy": (r0, start + c0),
                "early": (early // 3, start + early % 3),
                "grid": grid,
                "qdigit": (qflat[0], qflat[-1]),
                "start": start,
            }
        )

    def shared_slot(which):
        found = None
        for ex in parsed:
            digit = ex["qdigit"][which]
            here = {i for i, value in enumerate(flat(ex["grid"])) if value == digit}
            found = here if found is None else found & here
        if not found or len(found) != 1:
            raise SystemExit(f"shared slot {which} = {found}")
        return found.pop()

    f_index, k_index = shared_slot(0), shared_slot(-1)
    for ex in parsed:
        fr, fc = divmod(f_index, 3)
        kr, kc = divmod(k_index, 3)
        ex["f"] = (fr, ex["start"] + fc)
        ex["k"] = (kr, ex["start"] + kc)

    height, gap = 3, 2
    width = len(parsed[0]["canvas"][0])
    out_col = width + 1
    total_w = out_col + 2
    total_h = height * len(parsed) + gap * (len(parsed) - 1)
    board = np.full((total_h, total_w), 10, dtype=int)
    for i, ex in enumerate(parsed):
        top = i * (height + gap)
        board[top : top + height, :width] = np.array(ex["canvas"], dtype=int)
        out = np.array(ex["output"], dtype=int)
        board[top : top + out.shape[0], out_col : out_col + out.shape[1]] = out
        ex["top"] = top

    fig, ax = plt.subplots(figsize=(15.2, 12.4))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(c + 0.5, r + 0.5, str(value), ha="center", va="center", fontsize=11, color=ink(value), fontproperties=FONT, zorder=3)

    styles = {
        "首": ("#143D73", 2.0, "-", "冒号 → query 首格　(47,57) (49,30)"),
        "末": ("#8C1D18", 2.0, "-", "冒号 → query 末格　(17,37) (49,37)"),
        "格": ("#111111", 2.1, "-", "冒号 → 正确候选左边一列　(58,60) (54,22) (52,51)"),
        "抄": ("#C46B00", 2.1, "-", "output 第 1 格 → 同色第一格，这题也是对应格　(41,44) (45,11) (45,8)"),
        "近": ("#5B2C6F", 2.0, "-", "query 末格 → 上一例 query 末格　(45,33) (42,51) (41,14)"),
        "远": ("#5B2C6F", 1.35, (0, (4, 2)), "query 末格 → 更早例子的 query 末格　(41,32) (39,41)"),
        "答": ("#0E6B3C", 2.2, "-", "Final → 正确答案的来源格　(54,22) (58,60) (52,51)"),
        "回": ("#365314", 1.8, (0, (4, 1.8)), "Final → 问题的 query 末格　(51,16) (47,43) (51,20)"),
        "例": ("#1D4ED8", 1.8, "-", "Final → 示例 3 的 output 第一格　(41,15) (41,11)"),
        "F": ("#0E7490", 1.7, "-", "query 首格 → 第 F 格　(39,35) (41,44) (42,7)"),
        "K": ("#BE185D", 1.7, "-", "query 末格 → 第 K 格　(48,3) (45,8)"),
        "末格": ("#B45309", 1.8, "-", "写出末格之前 → 上一例 output 末格　(49,9) (41,9) (42,36)"),
    }

    def arrow(src, dst, kind, rad):
        color, lw, linestyle, _label = styles[kind]
        patch = FancyArrowPatch(
            (src[1] + 0.5, src[0] + 0.5),
            (dst[1] + 0.5, dst[0] + 0.5),
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=lw,
            linestyle=linestyle,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=7,
            shrinkB=9,
            zorder=4,
            clip_on=False,
        )
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.4, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, kind, zorder=4):
        color, lw, linestyle, _label = styles[kind]
        verts = [(p[1] + 0.5, p[0] + 0.5) for p in points]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        patch = FancyArrowPatch(
            path=path, arrowstyle="-|>", mutation_scale=12, linewidth=lw, linestyle=linestyle,
            color=color, zorder=zorder, clip_on=False,
        )
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.4, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def box(col, row, color, lw=1.8, h=1, w=1):
        rect = Rectangle((col, row), w, h, fill=False, edgecolor=color, linewidth=lw, zorder=5, clip_on=False)
        rect.set_path_effects([pe.Stroke(linewidth=lw + 1.5, foreground="white"), pe.Normal()])
        ax.add_patch(rect)

    ex1 = parsed[0]
    top = ex1["top"]
    colon = (top + 1, width)
    ax.scatter([colon[1] + 0.5], [colon[0] + 0.5], s=220, c="white", zorder=6)
    ax.text(colon[1] + 0.5, colon[0] + 0.5, ":", ha="center", va="center", fontsize=14, color="#111111", fontproperties=FONT, zorder=7)
    arrow(colon, (ex1["qfirst"][0] + top, ex1["qfirst"][1]), "首", -0.2)
    arrow(colon, (ex1["qlast"][0] + top, ex1["qlast"][1]), "末", 0.28)
    # 冒号从格子上方绕到正确候选的左边一列，落在左上角；黑框是整列。
    left_top = (ex1["top"], ex1["left"])
    route([colon, (top - 1.05, colon[1]), (top - 1.05, left_top[1]), left_top], "格")
    box(ex1["left"], top, styles["格"][0], lw=1.7, h=3, w=1)
    out1 = (top, out_col)
    arrow(out1, (ex1["copy"][0] + top, ex1["copy"][1]), "抄", 0.22)
    box(ex1["copy"][1], ex1["copy"][0] + top, styles["抄"][0], lw=2.0)
    box(out_col, top, styles["抄"][0], lw=1.5)

    # 上一例共用最里面一档，互不重叠。更早的例子各占一档，先画，实线压在上面。
    qlasts = [(ex["qlast"][0] + ex["top"], ex["qlast"][1]) for ex in parsed]
    segments = [(i, back) for i in range(1, len(qlasts)) for back in range(1, i + 1)]
    lane_x = {0: total_w + 0.85}
    extra = 1
    lane_of = {}
    for i, back in segments:
        if back == 1:
            lane_of[(i, back)] = 0
        else:
            lane_of[(i, back)] = extra
            lane_x[extra] = total_w + 0.85 + 1.2 * extra
            extra += 1
    for i, back in sorted(segments, key=lambda item: -item[1]):
        src, dst = qlasts[i], qlasts[i - back]
        kind = "近" if back == 1 else "远"
        lane = lane_x[lane_of[(i, back)]]
        route([src, (src[0], lane), (dst[0], lane), dst], kind, zorder=5 if back == 1 else 4)

    def tag(pos, text, color):
        ax.text(
            pos[1] + 0.78, pos[0] + 0.2, text, ha="center", va="center", fontsize=7, color=color,
            fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
        )

    for ex in parsed:
        top_i = ex["top"]
        qf = (ex["qfirst"][0] + top_i, ex["qfirst"][1])
        ql = (ex["qlast"][0] + top_i, ex["qlast"][1])
        fpos = (ex["f"][0] + top_i, ex["f"][1])
        kpos = (ex["k"][0] + top_i, ex["k"][1])
        arrow(qf, fpos, "F", 0.16)
        arrow(ql, kpos, "K", -0.28)
        tag(fpos, "F", styles["F"][0])
        tag(kpos, "K", styles["K"][0])

    # 写出末格之前的空格，看上一例 output 的末格。空格在末格左边。
    out_lasts = []
    for ex in parsed:
        oh, ow = len(ex["output"]), len(ex["output"][0])
        out_lasts.append((ex["top"] + oh - 1, out_col + ow - 1))
    out_lane = max(lane_x.values()) + 1.15
    for i in range(1, len(out_lasts) - 1):
        src_row, src_col = out_lasts[i]
        before = (src_row, src_col - 0.42)
        dst = out_lasts[i - 1]
        route([before, (before[0], out_lane), (dst[0], out_lane), dst], "末格", zorder=4)

    final = parsed[-1]
    final_pos = (final["top"], width)
    ax.text(final_pos[1] + 0.5, final_pos[0] - 0.42, "Final", ha="center", va="center", fontsize=8, color=styles["答"][0], fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    arrow(final_pos, (final["copy"][0] + final["top"], final["copy"][1]), "答", 0.28)
    box(final["copy"][1], final["copy"][0] + final["top"], styles["答"][0], lw=2.0)
    arrow(final_pos, (final["qlast"][0] + final["top"], final["qlast"][1]), "回", -0.35)
    ex3 = parsed[2]
    demo_out = (ex3["top"], out_col)
    route([final_pos, (final_pos[0], width), (demo_out[0], width), demo_out], "例", zorder=4)
    box(out_col, ex3["top"], styles["例"][0], lw=1.6)

    for ex in parsed:
        ax.text(-0.2, ex["top"] + 1.5, ex["title"], ha="right", va="center", fontsize=12, fontproperties=FONT)
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 12.5), ("Output", 15.5)):
        ax.text(x, -0.55, text, ha="center", va="bottom", fontsize=12, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=lw, linestyle=linestyle, color=color)
        for color, lw, linestyle, _label in styles.values()
    ]
    ax.legend(handles, [item[3] for item in styles.values()], loc="upper center", bbox_to_anchor=(0.46, -0.02), ncol=1, frameon=False, prop=FONT)
    ax.set_xlim(-1.7, out_lane + 0.7)
    ax.set_ylim(total_h + 0.85, -1.85)
    ax.set_title("方格数据 move_to_match_0000　三个例子加一道问题　箭头从关注处指向被看到的格子", fontproperties=FONT, fontsize=13, pad=12)
    fig.tight_layout()
    out = ROOT / "temp/full_0000.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)
    for ex in parsed:
        print(ex["title"], ex["letter"], "F", ex["f"], "K", ex["k"], "copy", ex["copy"], "early", ex["early"])


if __name__ == "__main__":
    main()
