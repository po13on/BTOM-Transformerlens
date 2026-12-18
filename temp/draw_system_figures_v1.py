# -*- coding: utf-8 -*-
"""Academic figures for the midterm report: system architecture and attribution flow."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fontTools.ttLib import TTCollection
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
OUT = ROOT / "temp"
FONT_DIR = OUT / "fonts"
FONT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3A5F"
INK = "#1A1A1A"
SUB = "#2C3540"
EDGE = "#1F3A5F"
INNER_EDGE = "#5E7082"
ALT = "#F4F7FA"
WHITE = "#FFFFFF"
ARROW = "#1F3A5F"


def _extract(ttc_name, face, dest):
    path = FONT_DIR / dest
    if not path.exists():
        ttc = TTCollection(f"/usr/share/fonts/opentype/noto/{ttc_name}")
        ttc.fonts[face].save(str(path))
    return str(path)


REG = _extract("NotoSerifCJK-Regular.ttc", 2, "NotoSerifCJKsc-Regular.otf")
BOLD = _extract("NotoSerifCJK-Bold.ttc", 2, "NotoSerifCJKsc-Bold.otf")
font_manager.fontManager.addfont(REG)
font_manager.fontManager.addfont(BOLD)


def fp(weight="regular"):
    return font_manager.FontProperties(fname=BOLD if weight == "bold" else REG)


def new_ax(w, h):
    fig = plt.figure(figsize=(w, h), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.set_facecolor("white")
    return fig, ax


def rect(ax, x, y, w, h, fc, ec, lw=0.9, z=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, joinstyle="miter"))


def rrect(ax, x, y, w, h, fc, ec, lw=0.9, radius=0.08, z=2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, mutation_aspect=1,
        )
    )


def text(ax, x, y, s, size=9, weight="regular", color=INK, ha="center", va="center", z=4, ls=1.25):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, fontproperties=fp(weight), color=color, zorder=z, linespacing=ls)


def down_arrow(ax, x, y_top, y_bot):
    ax.add_patch(
        FancyArrowPatch(
            (x, y_top - 0.015), (x, y_bot + 0.015),
            arrowstyle="-|>", mutation_scale=9, linewidth=0.9, color=ARROW,
            shrinkA=0, shrinkB=0, zorder=5, clip_on=False,
        )
    )


def stack_text(ax, cx, cy, lines, default_size=8.5):
    """lines: str or (str, size, weight, color). Center the block on (cx, cy)."""
    parsed = []
    for line in lines:
        if isinstance(line, str):
            parsed.append((line, default_size, "regular", INK))
        else:
            s, size, weight = line[0], line[1], line[2]
            color = line[3] if len(line) > 3 else INK
            parsed.append((s, size, weight, color))
    heights = [size / 72 * 1.32 for _, size, _, _ in parsed]
    total = sum(heights)
    y = cy + total / 2
    for (s, size, weight, color), h in zip(parsed, heights):
        y -= h / 2
        text(ax, cx, y, s, size=size, weight=weight, color=color)
        y -= h / 2


def layer(ax, x, y, w, h, title, fc):
    rect(ax, x, y, w, h, fc, EDGE, lw=0.95, z=1)
    hh = 0.28
    rect(ax, x, y + h - hh, w, hh, NAVY, NAVY, lw=0.4, z=2)
    text(ax, x + 0.12, y + h - hh / 2, title, size=10, weight="bold", color="white", ha="left")
    return y + 0.08, h - hh - 0.16  # inner bottom, inner height


def inner(ax, x, y, w, h):
    rect(ax, x, y, w, h, WHITE, INNER_EDGE, lw=0.7, z=3)


def draw_architecture():
    W, H = 6.06, 6.38
    fig, ax = new_ax(W, H)
    x, w = 0.10, 5.86
    gap = 0.20

    obj_h, acc_h, sup_h, ana_h, orch_h = 0.78, 1.02, 0.92, 1.48, 1.22
    y = 0.12
    layers = {}
    for key, h in (("obj", obj_h), ("acc", acc_h), ("sup", sup_h), ("ana", ana_h), ("orch", orch_h)):
        layers[key] = (y, h)
        y += h + gap

    fills = {"orch": WHITE, "ana": ALT, "sup": WHITE, "acc": ALT, "obj": WHITE}
    titles = {
        "orch": "编排层",
        "ana": "分析层",
        "sup": "支撑层",
        "acc": "接入层",
        "obj": "对象层",
    }
    for key, (yy, hh) in layers.items():
        layer(ax, x, yy, w, hh, titles[key], fills[key])

    def inners_of(key, n, lines_list):
        yy, hh = layers[key]
        ib, ih = yy + 0.08, hh - 0.28 - 0.16
        pad, g = 0.10, 0.10
        bw = (w - 2 * pad - g * (n - 1)) / n
        for i, lines in enumerate(lines_list):
            bx = x + pad + i * (bw + g)
            inner(ax, bx, ib, bw, ih)
            stack_text(ax, bx + bw / 2, ib + ih / 2, lines)

    inners_of("orch", 3, [
        [("入口脚本", 9, "bold"), ("run_scat_targeted_attr.py", 7.2, "regular", SUB), ("按轮加载模型", 8.2, "regular"), ("并驱动归因", 8.2, "regular")],
        [("断点续跑", 9, "bold"), ("attribution_status.md", 7.2, "regular", SUB), ("记录当前轮次", 8.2, "regular"), ("中断后接着跑", 8.2, "regular")],
        [("实验回写", 9, "bold"), ("分析笔记本", 8.4, "regular", SUB), ("同步聚类、打分", 8.2, "regular"), ("与树扩展结果", 8.2, "regular")],
    ])
    inners_of("ana", 2, [
        [
            ("attribute.py", 8.6, "bold", NAVY),
            ("归因引擎", 9, "bold"),
            ("节点：输出层、注意力头（Q/K/V）、前馈层", 8.0, "regular"),
            ("集成梯度从输出端反向分摊", 8.0, "regular"),
            ("add_tree_node 把高分头挂成新节点", 8.0, "regular"),
        ],
        [
            ("vis.py", 8.6, "bold", NAVY),
            ("聚类与打分", 9, "bold"),
            ("按注意力模式把头部归组", 8.0, "regular"),
            ("用 Pattern Score 做功能打分", 8.0, "regular"),
            ("归组结果供下一轮选取", 8.0, "regular"),
        ],
    ])
    inners_of("sup", 2, [
        [("graph_registry.py", 8.4, "bold", NAVY), ("归因树的全局状态", 8.3, "regular")],
        [("dequant.py", 8.4, "bold", NAVY), ("4bit 权重反量化", 8.3, "regular"), ("供键、值与输出投影复算", 8.3, "regular")],
    ])
    inners_of("acc", 1, [[
        ("model_hooks.py", 8.6, "bold", NAVY),
        ("在 4bit 与分组查询注意力下抓取隐藏状态、注意力和 Q/K/V", 8.1, "regular"),
        ("适配 HuggingFace 与 TransformerLens；复算时补 QK 归一化与旋转位置编码", 8.1, "regular"),
    ]])
    inners_of("obj", 2, [
        [("模型", 11, "bold")],
        [("数据", 11, "bold")],
    ])

    cx = x + w / 2
    order = ["obj", "acc", "sup", "ana", "orch"]
    for a, b in zip(order, order[1:]):
        y_bot = layers[a][0] + layers[a][1]
        y_top = layers[b][0]
        down_arrow(ax, cx, y_top, y_bot)

    fig.savefig(OUT / "system_arch_layered.png", dpi=300)
    plt.close(fig)
    print("arch", W, H)


def capsule(ax, x, y, w, h, label, fc=NAVY, ec=NAVY, tc="white"):
    rrect(ax, x, y, w, h, fc, ec, lw=0.9, radius=h / 2, z=3)
    text(ax, x + w / 2, y + h / 2, label, size=9.5, weight="bold", color=tc)


def process(ax, x, y, w, h, lines):
    rect(ax, x, y, w, h, WHITE, EDGE, lw=0.9, z=3)
    stack_text(ax, x + w / 2, y + h / 2, lines, default_size=8.6)


def diamond(ax, cx, cy, w, h, lines):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=WHITE, edgecolor=EDGE, linewidth=0.95, zorder=3))
    stack_text(ax, cx, cy, lines, default_size=8.3)


def v_arrow(ax, x, y1, y2):
    down_arrow(ax, x, y1, y2)


def draw_flow():
    W = 6.06
    # Heights chosen so the loop, the return arrow and the two terminators fit one column.
    top = 0.14
    cap_h, one_h, two_h, dia_h = 0.34, 0.40, 0.52, 0.92
    ag = 0.16  # arrow gap
    specs = [
        ("cap", "开始", cap_h),
        ("two", [("装载 4bit 模型与方格样本", 8.7, "regular"), ("缓存隐藏状态、注意力和 Q/K/V", 8.7, "regular")], two_h),
        ("one", [("以输出层为种子建立归因图", 8.7, "regular")], one_h),
        ("one", [("用集成梯度得到当前贡献最高的一批头", 8.7, "regular")], one_h),
        ("loop", None, None),
    ]
    loop_items = [
        ("one", [("按注意力模式对头做聚类", 8.7, "regular")], one_h),
        ("two", [("计算 Pattern Score", 8.7, "regular"), ("为这些头做功能打分", 8.7, "regular")], two_h),
        ("two", [("选取前沿头", 8.7, "regular"), ("按 Q、K、V 建成节点", 8.7, "regular")], two_h),
        ("two", [("把新节点挂上归因树", 8.7, "regular"), ("继续向上归因", 8.7, "regular")], two_h),
        ("two", [("写入状态文件", 8.7, "regular"), ("同步本轮聚类、打分与扩展", 8.7, "regular")], two_h),
        ("dia", [("有新头，且", 8.4, "regular"), ("未到轮数上限？", 8.4, "regular")], dia_h),
    ]
    after = [
        ("two", [("输出归因树", 8.7, "regular"), ("保留可复算的头、边和分数", 8.7, "regular")], two_h),
        ("cap", "结束", cap_h),
    ]

    def block_h(items, extra_gap=0):
        h = 0
        for i, spec in enumerate(items):
            h += spec[2]
            if i < len(items) - 1:
                h += ag
        return h + extra_gap

    loop_pad_top, loop_pad_bot = 0.30, 0.12
    loop_h = loop_pad_top + block_h(loop_items) + loop_pad_bot
    body = block_h(specs[:-1]) + ag + loop_h + ag + block_h(after)
    H = top + body + 0.16
    fig, ax = new_ax(W, H)

    box_w = 3.72
    box_x = 0.78
    cx = box_x + box_w / 2

    y = H - top

    def place_box(kind, payload, h):
        nonlocal y
        y -= h
        bottom = y
        if kind == "cap":
            cw = 1.35
            capsule(ax, cx - cw / 2, bottom, cw, h, payload)
        elif kind == "dia":
            dw = 2.15
            diamond(ax, cx, bottom + h / 2, dw, h, payload)
        else:
            process(ax, box_x, bottom, box_w, h, payload)
        y -= ag
        return bottom, h

    placed = []
    for spec in specs[:-1]:
        placed.append((spec[0],) + place_box(*spec))

    # loop container
    y -= 0  # ag already consumed
    loop_top = y
    loop_bottom = y - loop_h
    rect(ax, 0.28, loop_bottom, 5.50, loop_h, "#F8FAFC", NAVY, lw=0.8, z=0)
    # dashed overlay
    ax.add_patch(Rectangle((0.28, loop_bottom), 5.50, loop_h, facecolor="none", edgecolor=NAVY,
                           linewidth=0.85, linestyle=(0, (3.2, 1.8)), zorder=1))
    text(ax, 0.40, loop_top - 0.16, "每一轮", size=9, weight="bold", color=NAVY, ha="left", va="center")

    y = loop_top - loop_pad_top
    loop_placed = []
    for i, spec in enumerate(loop_items):
        kind, payload, h = spec
        y -= h
        bottom = y
        if kind == "dia":
            dw = 2.20
            diamond(ax, cx, bottom + h / 2, dw, h, payload)
        else:
            process(ax, box_x, bottom, box_w, h, payload)
        loop_placed.append((kind, bottom, h))
        if i < len(loop_items) - 1:
            y -= ag
    # arrows inside loop
    for (k1, b1, h1), (k2, b2, h2) in zip(loop_placed, loop_placed[1:]):
        v_arrow(ax, cx, b1, b2 + h2)

    # return arrow: diamond right -> up -> into the first loop box
    _, d_bot, d_h = loop_placed[-1]
    _, first_bot, first_h = loop_placed[0]
    dia_cy = d_bot + d_h / 2
    dia_r = cx + 2.20 / 2
    ret_x = 5.48
    first_cy = first_bot + first_h / 2
    ax.plot([dia_r, ret_x], [dia_cy, dia_cy], color=ARROW, lw=0.9, zorder=4, solid_capstyle="butt")
    ax.plot([ret_x, ret_x], [dia_cy, first_cy], color=ARROW, lw=0.9, zorder=4, solid_capstyle="butt")
    ax.add_patch(
        FancyArrowPatch(
            (ret_x, first_cy), (box_x + box_w, first_cy),
            arrowstyle="-|>", mutation_scale=9, linewidth=0.9, color=ARROW,
            shrinkA=0, shrinkB=0, zorder=5,
        )
    )
    text(ax, ret_x - 0.08, (dia_cy + first_cy) / 2, "是", size=8.5, weight="bold", color=NAVY, ha="right")

    # arrow from prep into loop, and from diamond down out of the loop
    # connect last prep box to first loop box
    # The ag between prep and loop was already left; draw arrows across gaps.
    # Find vertical gaps by walking placed bottoms.

    # prep internal arrows
    prep_placed = []
    # recompute from placed list: (kind, bottom, h) stored as (kind, bottom, h) in place_box return
    # placed entries are (kind, bottom, h)
    for a, b in zip(placed, placed[1:]):
        v_arrow(ax, cx, a[1], b[1] + b[2])
    # into loop
    v_arrow(ax, cx, placed[-1][1], loop_placed[0][1] + loop_placed[0][2])

    # after loop
    y = loop_bottom - ag
    after_placed = []
    for spec in after:
        kind, payload, h = spec
        y -= h
        bottom = y
        if kind == "cap":
            cw = 1.35
            capsule(ax, cx - cw / 2, bottom, cw, h, payload)
        else:
            process(ax, box_x, bottom, box_w, h, payload)
        after_placed.append((kind, bottom, h))
        y -= ag
    # no-branch
    v_arrow(ax, cx, d_bot, after_placed[0][1] + after_placed[0][2])
    text(ax, cx + 0.12, (d_bot + after_placed[0][1] + after_placed[0][2]) / 2, "否", size=8.5, weight="bold", color=NAVY, ha="left")
    v_arrow(ax, cx, after_placed[0][1], after_placed[1][1] + after_placed[1][2])

    fig.savefig(OUT / "attribution_flow.png", dpi=300)
    plt.close(fig)
    print("flow", W, round(H, 3), "bottom", round(y, 3))


if __name__ == "__main__":
    draw_architecture()
