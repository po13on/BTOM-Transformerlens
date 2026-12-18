#!/usr/bin/env python3
"""散点数据 move_to_match_0015。只画散点上测到、并且分数高的关系。

冒号只框住正确候选的 9 格，不指向某一格。
output 第一格同时画同色第一格和真正答案格，这两格在这题里不是同一格。
"""
from __future__ import annotations

import itertools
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

from export_mtm_csv import split_canvas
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


def flat(grid):
    return [int(v) for row in grid for v in row]


def solve(items):
    qn, an = len(items[0][1]), len(items[0][2])
    found = []
    for qidx in itertools.permutations(range(9), qn):
        for aidx in itertools.permutations(range(9), an):
            if set(qidx) & set(aidx):
                continue
            winners, ok = [], True
            for cands, query, answer in items:
                owners = []
                for name, cand in zip("ABC", cands):
                    cells = flat(cand)
                    if all(cells[i] == query[t] for t, i in enumerate(qidx)) and all(
                        cells[i] == answer[t] for t, i in enumerate(aidx)
                    ):
                        owners.append(name)
                if len(owners) != 1:
                    ok = False
                    break
                winners.append(owners[0])
            if ok:
                found.append((qidx, aidx, winners))
                if len(found) > 1:
                    return None
    return found[0] if len(found) == 1 else None


def main():
    challenges = json.loads((ROOT / "data/dual_scat/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/dual_scat/test_solutions.json").read_text())
    task = challenges["move_to_match_0015"]
    gold = solutions["move_to_match_0015"][0]
    packed = [(f"示例 {i}", ex["input"], ex["output"]) for i, ex in enumerate(task["train"], 1)]
    packed.append(("问题", task["test"][0]["input"], gold))
    items = []
    for title, canvas, output in packed:
        cands, query = split_canvas(canvas)
        items.append((cands, flat(query), flat(output), title, canvas, query, output))
    solved = solve([(cands, query, answer) for cands, query, answer, *_ in items])
    if solved is None:
        raise SystemExit("rule not unique")
    qidx, aidx, winners = solved
    k_index, src_index = qidx[-1], aidx[0]

    parsed = []
    for (cands, _q, answer, title, canvas, query, output), winner in zip(items, winners):
        grid = cands["ABC".index(winner)]
        cells = flat(grid)
        # 候选从左到右的起点。分隔列整列是 10。
        seps = [c for c in range(len(canvas[0])) if all(int(canvas[r][c]) == 10 for r in range(len(canvas)))]
        start, blocks = 0, []
        for c in seps + [len(canvas[0])]:
            if c > start:
                blocks.append(start)
            start = c + 1
        origin = blocks["ABC".index(winner)]
        qcells = [(r, c) for r in range(len(canvas)) for c in range(blocks[3], blocks[3] + 1) if int(canvas[r][c]) != 10]
        # query 可能不止一列；按非 10 的最后一块收集。
        qcols = range(blocks[3], len(canvas[0]) if False else blocks[3])
        qcells = [
            (r, c)
            for r in range(len(canvas))
            for c in range(blocks[3], len(canvas[0]))
            if int(canvas[r][c]) != 10 and all(c == blocks[3] or True for _ in (0,))
        ]
        # 只取最后一块里的数字，行优先。
        qcells = [
            (r, c)
            for r in range(len(canvas))
            for c in range(blocks[3], (blocks[4] if len(blocks) > 4 else len(canvas[0])))
            if int(canvas[r][c]) != 10
        ]
        early = next(i for i, value in enumerate(cells) if value == answer[0])
        kr, kc = divmod(k_index, 3)
        sr, sc = divmod(src_index, 3)
        er, ec = divmod(early, 3)
        parsed.append(
            {
                "title": title,
                "canvas": canvas,
                "output": output,
                "winner": winner,
                "origin": origin,
                "qlast": qcells[-1],
                "k": (kr, origin + kc),
                "src": (sr, origin + sc),
                "early": (er, origin + ec),
            }
        )

    height, gap = 3, 2
    width = len(parsed[0]["canvas"][0])
    out_col = width + 1
    out_w = max(len(ex["output"][0]) for ex in parsed)
    total_w = out_col + out_w
    total_h = height * len(parsed) + gap * (len(parsed) - 1)
    board = np.full((total_h, total_w), 10, dtype=int)
    for ex in parsed:
        top = parsed.index(ex) * (height + gap)
        board[top : top + height, :width] = np.array(ex["canvas"], dtype=int)
        out = np.array(ex["output"], dtype=int)
        board[top : top + out.shape[0], out_col : out_col + out.shape[1]] = out
        ex["top"] = top

    fig, ax = plt.subplots(figsize=(15.4, 12.6))
    show_colored_grid(board.T, text=False, ax=ax)
    for r in range(total_h):
        for c in range(total_w):
            value = int(board[r, c])
            if value == 10:
                continue
            ax.text(c + 0.5, r + 0.5, str(value), ha="center", va="center", fontsize=11, color=ink(value), fontproperties=FONT, zorder=3)

    styles = {
        "格": ("#111111", 2.1, "-", "冒号 → 正确候选整张 9 格　(52,36) (52,51) (58,60)"),
        "同": ("#C46B00", 2.1, "-", "output 第 1 格 → 候选里同色第一格　(45,11) (41,44)"),
        "对": ("#0F766E", 1.9, (0, (4, 1.8)), "output 第 1 格 → 真正答案格　(45,8)"),
        "K": ("#BE185D", 1.8, "-", "query 末格 → 第 K 格　(48,3) (45,8) (45,14)"),
        "近": ("#5B2C6F", 2.0, "-", "问题 query 末格 → 示例 3　(41,14) (45,33)"),
        "远": ("#5B2C6F", 1.4, (0, (4, 2)), "问题 query 末格 → 示例 1　(42,48)"),
        "答": ("#15803D", 2.2, "-", "Final → 正确答案格　(55,39) (58,60) (54,22)"),
        "上": ("#1D4ED8", 1.9, "-", "Final → 示例 3 的 output 第一格　(47,20) (41,11)"),
        "头": ("#1D4ED8", 1.5, (0, (1.2, 1.4)), "Final → 示例 1 的 output 第一格　(47,17) (41,10)"),
        "中": ("#1D4ED8", 1.5, (0, (4, 1.6)), "Final → 示例 2 的 output 第一格　(42,36)"),
    }

    def arrow(src, dst, kind, rad):
        color, lw, linestyle, _label = styles[kind]
        patch = FancyArrowPatch(
            (src[1] + 0.5, src[0] + 0.5), (dst[1] + 0.5, dst[0] + 0.5),
            arrowstyle="-|>", mutation_scale=12, linewidth=lw, linestyle=linestyle, color=color,
            connectionstyle=f"arc3,rad={rad}", shrinkA=7, shrinkB=9, zorder=4, clip_on=False,
        )
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.4, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def route(points, kind, zorder=4):
        color, lw, linestyle, _label = styles[kind]
        verts = [(p[1] + 0.5, p[0] + 0.5) for p in points]
        path = MPath(verts, [MPath.MOVETO] + [MPath.LINETO] * (len(verts) - 1))
        patch = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=12, linewidth=lw, linestyle=linestyle, color=color, zorder=zorder, clip_on=False)
        patch.set_path_effects([pe.Stroke(linewidth=lw + 2.4, foreground="white"), pe.Normal()])
        ax.add_patch(patch)

    def box(col, row, color, lw=1.8, w=1, h=1):
        rect = Rectangle((col, row), w, h, fill=False, edgecolor=color, linewidth=lw, zorder=5, clip_on=False)
        rect.set_path_effects([pe.Stroke(linewidth=lw + 1.5, foreground="white"), pe.Normal()])
        ax.add_patch(rect)

    def tag(pos, text, color):
        ax.text(pos[1] + 0.78, pos[0] + 0.2, text, ha="center", va="center", fontsize=7, color=color, fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])

    ex1 = parsed[0]
    top = ex1["top"]
    colon = (top, width)
    ax.scatter([colon[1] + 0.5], [colon[0] + 0.5], s=220, c="white", zorder=6)
    ax.text(colon[1] + 0.5, colon[0] + 0.5, ":", ha="center", va="center", fontsize=14, color="#111111", fontproperties=FONT, zorder=7)
    box(ex1["origin"], top, styles["格"][0], lw=1.8, w=3, h=3)
    # 箭头停在 9 格方框的上沿，不落进某一格。
    # 停在方框左沿外面，避免箭头落进某一格。
    route([colon, (top - 1.05, colon[1]), (top - 1.05, ex1["origin"] - 0.2), (top - 0.2, ex1["origin"] - 0.2)], "格")
    out1 = (top, out_col)
    arrow(out1, (ex1["early"][0] + top, ex1["early"][1]), "同", 0.28)
    arrow(out1, (ex1["src"][0] + top, ex1["src"][1]), "对", -0.32)
    box(ex1["early"][1], ex1["early"][0] + top, styles["同"][0], lw=2.0)
    box(ex1["src"][1], ex1["src"][0] + top, styles["对"][0], lw=2.0)
    box(out_col, top, "#C46B00", lw=1.4)
    tag((ex1["early"][0] + top, ex1["early"][1]), "同", styles["同"][0])
    tag((ex1["src"][0] + top, ex1["src"][1]), "对", styles["对"][0])

    for ex in parsed:
        ql = (ex["qlast"][0] + ex["top"], ex["qlast"][1])
        kpos = (ex["k"][0] + ex["top"], ex["k"][1])
        arrow(ql, kpos, "K", -0.26)
        tag(kpos, "K", styles["K"][0])

    qlasts = [(ex["qlast"][0] + ex["top"], ex["qlast"][1]) for ex in parsed]
    near_lane = total_w + 0.9
    far_lane = total_w + 2.15
    route([qlasts[3], (qlasts[3][0], near_lane), (qlasts[2][0], near_lane), qlasts[2]], "近", zorder=5)
    route([qlasts[3], (qlasts[3][0], far_lane), (qlasts[0][0], far_lane), qlasts[0]], "远", zorder=4)

    outs = [(ex["top"], out_col) for ex in parsed]
    lanes = {"上": total_w + 3.3, "中": total_w + 4.45, "头": total_w + 5.6}
    final = parsed[-1]
    final_pos = (final["top"], width)
    ax.text(final_pos[1] + 0.5, final_pos[0] - 0.42, "Final", ha="center", va="center", fontsize=8, color=styles["答"][0], fontproperties=FONT, zorder=6, path_effects=[pe.withStroke(linewidth=3, foreground="white")])
    arrow(final_pos, (final["src"][0] + final["top"], final["src"][1]), "答", 0.3)
    box(final["src"][1], final["src"][0] + final["top"], styles["答"][0], lw=2.0)
    under = (final_pos[0] + 0.85, final_pos[1])
    for kind, index in (("上", 2), ("中", 1), ("头", 0)):
        dst = outs[index]
        lane = lanes[kind]
        route([final_pos, under, (under[0], lane), (dst[0], lane), dst], kind, zorder=4)
        box(dst[1], dst[0], styles[kind][0], lw=1.5)

    for ex in parsed:
        ax.text(-0.2, ex["top"] + 1.5, f"{ex['title']}　{ex['winner']}", ha="right", va="center", fontsize=11, fontproperties=FONT)
    for text, x in (("A", 1.5), ("B", 5.5), ("C", 9.5), ("Query", 12.5), ("Output", out_col + 0.5)):
        ax.text(x, -0.55, text, ha="center", va="bottom", fontsize=12, fontproperties=FONT)

    handles = [
        FancyArrowPatch((0, 0), (1, 0), arrowstyle="-|>", mutation_scale=12, linewidth=lw, linestyle=linestyle, color=color)
        for color, lw, linestyle, _label in styles.values()
    ]
    ax.legend(handles, [item[3] for item in styles.values()], loc="upper center", bbox_to_anchor=(0.48, -0.02), ncol=1, frameon=False, prop=FONT)
    ax.set_xlim(-2.3, lanes["头"] + 0.8)
    ax.set_ylim(total_h + 0.7, -1.9)
    ax.set_title("散点数据 move_to_match_0015　只画散点上测到且分数高的关系", fontproperties=FONT, fontsize=13, pad=12)
    fig.tight_layout()
    out = ROOT / "temp/scatter_0015.png"
    fig.savefig(out, dpi=140, bbox_inches="tight", facecolor="white")
    print(out)
    print("qidx", qidx, "aidx", aidx, "K", k_index, "src", src_index)
    for ex in parsed:
        print(ex["title"], ex["winner"], "K", ex["k"], "src", ex["src"], "early", ex["early"], "qlast", ex["qlast"])


if __name__ == "__main__":
    main()
