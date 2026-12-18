# -*- coding: utf-8 -*-
"""Academic figures for the midterm report: system architecture and attribution flow."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fontTools.ttLib import TTCollection
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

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
SANS = _extract("NotoSansCJK-Regular.ttc", 2, "NotoSansCJKsc-Regular.otf")
SANS_B = _extract("NotoSansCJK-Bold.ttc", 2, "NotoSansCJKsc-Bold.otf")
font_manager.fontManager.addfont(REG)
font_manager.fontManager.addfont(BOLD)
font_manager.fontManager.addfont(SANS)
font_manager.fontManager.addfont(SANS_B)


def fp(weight="regular"):
    return font_manager.FontProperties(fname=BOLD if weight == "bold" else REG)


def fp_sans(weight="regular"):
    return font_manager.FontProperties(fname=SANS_B if weight == "bold" else SANS)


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


def _tint(hex_color, mix=0.90):
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    mix_c = lambda c: int(c + (255 - c) * mix)
    return f"#{mix_c(r):02X}{mix_c(g):02X}{mix_c(b):02X}"


def _sans(ax, x, y, s, size=8, weight="regular", color=INK, ha="center", va="center", z=6):
    ax.text(
        x, y, s, ha=ha, va=va, fontsize=size, fontproperties=fp_sans(weight),
        color=color, zorder=z, linespacing=1.15,
    )


def _zone(ax, x, y, w, h, title, color):
    ax.add_patch(Rectangle(
        (x, y), w, h, facecolor=_tint(color, 0.93), edgecolor=color,
        linewidth=1.15, linestyle=(0, (3.4, 1.7)), zorder=1, joinstyle="miter",
    ))
    _sans(ax, x + 0.08, y + h - 0.15, title, size=8.4, weight="bold", color=color, ha="left")


def _mark(ax, kind, cx, cy, color):
    if kind == "grid":
        for i in range(3):
            for j in range(3):
                ax.add_patch(Rectangle(
                    (cx - 0.055 + i * 0.040, cy - 0.055 + j * 0.040), 0.030, 0.030,
                    facecolor=color, edgecolor="none", zorder=5,
                ))
    elif kind == "nodes":
        pts = [(cx, cy + 0.055), (cx - 0.055, cy - 0.035), (cx + 0.055, cy - 0.035)]
        ax.plot(
            [pts[0][0], pts[1][0], pts[2][0], pts[0][0]],
            [pts[0][1], pts[1][1], pts[2][1], pts[0][1]],
            color=color, lw=0.7, zorder=5,
        )
        for px, py in pts:
            ax.add_patch(Circle((px, py), 0.018, facecolor=color, edgecolor="none", zorder=6))
    elif kind == "db":
        ax.add_patch(Ellipse((cx, cy + 0.040), 0.11, 0.038, facecolor=color, edgecolor="none", zorder=6))
        ax.add_patch(Rectangle((cx - 0.055, cy - 0.040), 0.11, 0.080, facecolor=color, edgecolor="none", zorder=5))
        ax.add_patch(Ellipse((cx, cy - 0.040), 0.11, 0.034, facecolor=color, edgecolor="none", zorder=6))
    elif kind == "doc":
        ax.add_patch(FancyBboxPatch(
            (cx - 0.045, cy - 0.055), 0.09, 0.11,
            boxstyle="round,pad=0,rounding_size=0.01",
            facecolor=color, edgecolor="none", zorder=5,
        ))
        ax.add_patch(Polygon(
            [(cx + 0.012, cy + 0.055), (cx + 0.045, cy + 0.022), (cx + 0.045, cy + 0.055)],
            closed=True, facecolor=WHITE, edgecolor="none", zorder=6,
        ))
    elif kind == "chip":
        ax.add_patch(FancyBboxPatch(
            (cx - 0.055, cy - 0.040), 0.11, 0.080,
            boxstyle="round,pad=0,rounding_size=0.012",
            facecolor=color, edgecolor="none", zorder=5,
        ))


def _card(ax, x, y, w, h, title, lines, color, mark=None):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.045",
        facecolor=WHITE, edgecolor="#D5DDE6", linewidth=0.8, zorder=3,
    ))
    ax.add_patch(Rectangle((x + 0.012, y + 0.06), 0.040, max(0.08, h - 0.12), facecolor=color, edgecolor=color, linewidth=0, zorder=4))
    _sans(ax, x + 0.12, y + h - 0.20, title, size=8.2, weight="bold", color="#1C2430", ha="left", va="center")
    if mark:
        _mark(ax, mark, x + w - 0.16, y + h - 0.20, color)
    yy = y + h - 0.40
    for line, size, col in lines:
        _sans(ax, x + 0.12, yy, line, size=size, weight="regular", color=col, ha="left", va="center")
        yy -= 0.16


def _arrow(ax, x1, y1, x2, y2, label=None, label_at=0.5):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8.5,
        linewidth=0.95, color="#3A4654", shrinkA=0, shrinkB=0, zorder=5,
        joinstyle="miter",
    ))
    if label:
        lx = x1 + (x2 - x1) * label_at
        ly = y1 + (y2 - y1) * label_at
        ax.text(
            lx, ly, label, ha="center", va="center", fontsize=6.6, color="#3A4654",
            fontproperties=fp_sans("regular"), zorder=7,
            bbox=dict(boxstyle="round,pad=0.12", fc="#F3F5F8", ec="none"),
        )


def draw_architecture():
    """Reference-style zoned architecture: dashed groups, cards, and flow arrows."""
    W, H = 6.50, 4.80
    fig, ax = new_ax(W, H)
    fig.patch.set_facecolor("#F3F5F8")
    ax.set_facecolor("#F3F5F8")
    ink = "#243040"
    mute = "#5C6B7A"

    # Right rail spans the full height, like an observability column.
    _zone(ax, 4.92, 0.12, 1.46, 4.56, "记录", "#0F6F8C")
    _card(ax, 5.04, 3.16, 1.22, 1.20, "断点续跑", [
        ("attribution_status.md", 6.5, "#0F6F8C"),
        ("记下轮次", 7.4, mute),
        ("中断后接着跑", 7.4, mute),
    ], "#0F6F8C", "doc")
    _card(ax, 5.04, 1.74, 1.22, 1.20, "实验回写", [
        ("分析笔记本", 7.4, ink),
        ("同步聚类、打分", 7.4, mute),
        ("与树扩展", 7.4, mute),
    ], "#0F6F8C", "doc")
    _card(ax, 5.04, 0.32, 1.22, 1.20, "归因结果", [
        ("归因树", 7.4, ink),
        ("头、边与分数", 7.4, mute),
        ("供两条链路复算", 7.4, mute),
    ], "#0F6F8C", "nodes")

    # Control plane across the top of the working area.
    _zone(ax, 0.12, 3.62, 4.64, 1.06, "编排", "#1D4E89")
    _card(ax, 0.24, 3.78, 2.05, 0.72, "入口脚本", [
        ("run_scat_targeted_attr.py", 6.4, "#1D4E89"),
        ("按轮加载模型并驱动归因", 7.1, mute),
    ], "#1D4E89")
    _card(ax, 2.58, 3.78, 2.02, 0.72, "循环控制", [
        ("聚类、打分、扩展", 7.2, ink),
        ("无新头或到轮数上限即停", 7.1, mute),
    ], "#1D4E89")
    _arrow(ax, 2.29, 4.14, 2.58, 4.14)

    # Sources and the analysis core.
    _zone(ax, 0.12, 1.34, 1.52, 2.12, "数据", "#1F7A4D")
    _card(ax, 0.22, 2.42, 1.32, 0.82, "方格任务", [
        ("scat_targeted", 6.9, "#1F7A4D"),
        ("主分析", 7.3, mute),
        ("dual_scat 稳健性", 6.8, mute),
    ], "#1F7A4D", "grid")
    _card(ax, 0.22, 1.50, 1.32, 0.78, "位置字段", [
        ("赢家、F、K、Output", 6.9, ink),
        ("随样本刷新", 7.3, mute),
    ], "#1F7A4D")

    _zone(ax, 1.82, 1.34, 2.94, 2.12, "分析核心", "#C2410C")
    _card(ax, 1.94, 2.42, 1.30, 0.82, "归因引擎", [
        ("attribute.py", 6.7, "#C2410C"),
        ("集成梯度", 7.3, mute),
        ("add_tree_node", 6.7, mute),
    ], "#C2410C", "nodes")
    _card(ax, 3.34, 2.42, 1.28, 0.82, "聚类打分", [
        ("vis.py", 6.8, "#C2410C"),
        ("注意力模式聚类", 7.0, mute),
        ("Pattern Score", 6.8, mute),
    ], "#C2410C")
    _arrow(ax, 3.24, 2.96, 3.34, 2.96)
    # 回环：打分之后再扩展，回到归因引擎。弧线留在两张卡片上方，不穿过数字。
    ax.plot([4.48, 4.48, 2.55], [3.24, 3.38, 3.38], color="#C2410C", lw=0.9, zorder=5, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(
        (2.55, 3.38), (2.55, 3.26),
        arrowstyle="-|>", mutation_scale=8, linewidth=0.9, color="#C2410C",
        shrinkA=0, shrinkB=0, zorder=5,
    ))
    _sans(ax, 3.55, 3.40, "再扩展", size=6.6, color="#C2410C")
    _card(ax, 1.94, 1.50, 2.68, 0.76, "模型接入", [
        ("model_hooks.py    4bit 下抓取隐藏状态与 Q/K/V", 6.6, ink),
        ("HuggingFace / TransformerLens，并复算 QK 归一化与旋转位置编码", 6.3, mute),
    ], "#C2410C")

    # Model and shared utilities sit underneath and feed the core.
    _zone(ax, 0.12, 0.12, 2.20, 1.06, "模型", "#5B4B8A")
    _card(ax, 0.24, 0.26, 1.96, 0.70, "Qwen3-32B", [
        ("LoRA 合并后按 NF4 加载", 6.9, mute),
        ("64 层；64 查询头，8 组键值头", 6.7, mute),
    ], "#5B4B8A")

    _zone(ax, 2.48, 0.12, 2.28, 1.06, "支撑（分析与接入共用）", "#0369A1")
    _card(ax, 2.58, 0.26, 1.04, 0.70, "图与缓存", [
        ("graph_registry.py", 6.2, "#0369A1"),
        ("图状态、注意力缓存", 6.6, mute),
    ], "#0369A1", "db")
    _card(ax, 3.70, 0.26, 0.96, 0.70, "反量化", [
        ("dequant.py", 6.6, "#0369A1"),
        ("4bit 权重复算", 6.7, mute),
    ], "#0369A1", "chip")

    # Flows. Endpoints stop on the group borders so arrows stay in the gaps.
    _arrow(ax, 1.64, 2.40, 1.82, 2.40, "样本", 0.50)
    _arrow(ax, 3.29, 3.62, 3.29, 3.46, "调度", 0.55)
    _arrow(ax, 4.76, 2.55, 4.92, 2.55, "写出", 0.50)
    _arrow(ax, 2.06, 1.18, 2.06, 1.34, "读取", 0.45)
    _arrow(ax, 3.62, 1.18, 3.62, 1.34, "调用", 0.45)

    fig.savefig(OUT / "system_arch.png", dpi=300, facecolor=fig.get_facecolor())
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
        ("two", [("装载模型与数据集", 8.7, "regular"), ("正向传播时缓存注意力与各种隐藏状态", 8.5, "regular")], two_h),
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
    draw_flow()
