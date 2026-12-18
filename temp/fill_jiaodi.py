#!/usr/bin/env python3
"""Fill the Beijing Tingli disclosure template. Leave contact fields blank."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
FONT = "Noto Sans CJK JP"
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens/paper")
TEMPLATE = Path("/tmp/jiaodi/北京挺立--技术交底书模板.docx")
PNG = ROOT / "图1-自动化归因流程.png"
DOCX = ROOT / "技术交底书-自动化归因系统.docx"

def draw_flow():
    plt.rcParams["font.family"] = FONT
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(8.2, 11.4), dpi=180)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 142)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    def box(x, y, w, h, text, lw=1.2):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2,rounding_size=0.4",
            facecolor="white", edgecolor="black", linewidth=lw,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color="black")
        return (x, y, w, h)

    def term(x, y, w, h, text):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2,rounding_size=1.6",
            facecolor="white", edgecolor="black", linewidth=1.2,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
        return (x, y, w, h)

    def diamond(cx, cy, w, h, text):
        pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
        ax.add_patch(Polygon(pts, closed=True, facecolor="white", edgecolor="black", linewidth=1.2))
        ax.text(cx, cy + 0.35, text, ha="center", va="center", fontsize=8)
        return cx, cy, w, h

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=10,
            linewidth=1.0, color="black",
            shrinkA=0, shrinkB=0,
        ))

    cx, w, h, gap = 38, 46, 6.2, 1.55
    steps = [
        "开始",
        "S1  加载模型与题目，标注功能位置",
        "S2  前向计算，缓存注意力图和隐藏状态",
        "S3  以语言模型输出头为根建立归因图",
        "S4  集成梯度，得到上游头的贡献",
        "S5  按注意力分布对头聚类",
        "S6  按预定边计算模式分数",
        "S7  选出前沿头，按查询、键、值挂到树上",
    ]
    coords = []
    y = 132
    for i, text in enumerate(steps):
        if i == 0:
            coords.append(term(cx + 8, y, 30, h, text))
        else:
            coords.append(box(cx, y, w, h, text))
        y -= h + gap

    y -= 2.2
    dcx, dcy, dw, dh = diamond(cx + w / 2, y - 1.2, 52, 11.5, "是否继续扩展？\n有新节点，上游头集合变化，\n且未达到轮数上限")
    s7 = coords[-1]
    arrow(s7[0] + s7[2] / 2, s7[1], dcx, dcy + dh / 2)

    no_y = dcy - dh / 2 - gap - h
    s8 = box(cx, no_y, w, h, "S8  写出归因树、分数表和进度文件")
    arrow(dcx, dcy - dh / 2, s8[0] + s8[2] / 2, s8[1] + s8[3])
    ax.text(dcx + 2.2, dcy - dh / 2 - 0.7, "否", fontsize=8, ha="left", va="top")

    s9 = box(cx, s8[1] - gap - h, w, h, "S9  用同一套边定义核对第二种任务的全部头")
    arrow(s8[0] + s8[2] / 2, s8[1], s9[0] + s9[2] / 2, s9[1] + s9[3])
    end = term(cx + 8, s9[1] - gap - h, 30, h, "结束")
    arrow(s9[0] + s9[2] / 2, s9[1], end[0] + end[2] / 2, end[1] + end[3])

    s5 = coords[5]
    left_x = 8
    arrow(dcx - dw / 2, dcy, left_x, dcy)
    ax.plot([left_x, left_x], [dcy, s5[1] + s5[3] / 2], color="black", lw=1.0)
    arrow(left_x, s5[1] + s5[3] / 2, s5[0], s5[1] + s5[3] / 2)
    ax.text(dcx - dw / 2 - 1.2, dcy + 0.6, "是", fontsize=8, ha="right", va="bottom")

    ax.text(50, 140.2, "图1  自动化归因方法流程", ha="center", va="center", fontsize=12)
    note_y = end[1] - 3.2
    ax.text(
        50, note_y,
        "方格任务与散点任务只在 S1 产生不同的位置下标，S2 至 S8 使用同一循环。",
        ha="center", va="center", fontsize=8,
    )
    ax.set_ylim(note_y - 3, 143)
    fig.savefig(PNG, bbox_inches="tight", facecolor="white")
    plt.close()


def set_run_font(run, name, size, bold=False):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:eastAsia"), name)


def add_para(doc, text, *, bold=False, size=12, center=False, indent=True, space_before=0, space_after=4):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif indent and text:
        pf.first_line_indent = Pt(24)
    run = p.add_run(text)
    set_run_font(run, "仿宋", size, bold=bold)
    return p


def add_heading_line(doc, text):
    return add_para(doc, text, bold=True, size=14, indent=False, space_before=10, space_after=6)


def shade_header(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "D9D9D9")
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def set_cell(cell, text, bold=False, size=10.5):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    run = p.add_run(text)
    set_run_font(run, "仿宋", size, bold=bold)


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl = table._tbl
    tblPr = tbl.tblPr if tbl.tblPr is not None else OxmlElement("w:tblPr")
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)
    for j, h in enumerate(headers):
        set_cell(table.rows[0].cells[j], h, bold=True)
        shade_header(table.rows[0].cells[j])
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            set_cell(table.rows[i + 1].cells[j], val)
    doc.add_paragraph()
    return table


def fill():
    draw_flow()
    doc = Document(str(TEMPLATE))
    for p in doc.paragraphs:
        if p.text.strip() == "技术交底书撰写模版":
            for r in p.runs:
                r.text = ""
            if p.runs:
                p.runs[0].text = "技术交底书"
            break
    contact = None
    for p in doc.paragraphs:
        if p.text.startswith("（课题组接口人"):
            contact = p._element
            break
    body = doc.element.body
    if contact is not None:
        nxt = contact.getnext()
        while nxt is not None and nxt.tag != qn("w:sectPr"):
            following = nxt.getnext()
            body.remove(nxt)
            nxt = following

    add_para(
        doc,
        "发明名称：一种大语言模型上下文学习的自动化归因方法及系统",
        bold=True, size=14, center=True, indent=False, space_before=8, space_after=2,
    )
    add_para(
        doc,
        "技术领域：人工智能、自然语言处理、神经网络可解释性。",
        center=True, indent=False, space_after=8,
    )

    add_heading_line(doc, "1、本发明要解决的技术问题是什么？")
    add_para(doc, "本发明要解决的技术问题是：对一个已经能够根据提示中的示例完成合成上下文学习任务的大语言模型，自动确定哪些注意力头参与了这次作答，每个头在序列的哪个位置读取哪个位置，并把这些头连接成一条可以按同一批样本重新计算的归因链路。")
    add_para(doc, "该问题具体包括五点。第一，模型有 64 层、每层 64 个查询头，共 4096 个查询头，不能依靠人工逐头查看注意力热力图。第二，每一轮只保留贡献排名靠前的少数头时，分数同样达到标准但没有进入展示名单的头会被漏掉。第三，“读取输出”可能指输出的第一格，也可能指整段输出数字相加，两种算法必须分开记录。第四，“第 K 格”是各示例共用的查询下标在赢家网格上的位置，不能写成“与查询末位颜色相同的最后一格”。第五，一种任务几何上得到的头，必须用同一套位置定义在另一种任务几何上再测一次，才能判断这个头是否保持同一作用。")

    add_heading_line(doc, "2、介绍技术背景，并描述已有的与本发明最相近似的实现方案")
    add_para(doc, "（1）作为本发明基础的公知技术", bold=True, indent=False)
    add_para(doc, "Transformer 由多层组成。每一层包含多头注意力和前馈网络。多头注意力先计算查询（Query，下称 Q）与键（Key，下称 K）的相似度，再经过归一化指数函数（softmax）得到一行权重，该行权重之和为 1，然后用这行权重对值（Value，下称 V）加权。某一个头在某一个查询词元（token）上的这一行权重，称为该头的注意力模式。")
    add_para(doc, "本实施方式使用的模型是 Qwen3-32B。它有 64 层，每层 64 个查询头、8 组键和值，属于分组查询注意力（Grouped-Query Attention，GQA）。隐藏维度为 5120，每个头的维度为 128。模型先用低秩适配（Low-Rank Adaptation，LoRA）在对应任务上微调，再把适配权重合并进 16 位浮点（fp16）权重。测量时以 4 位正态浮点量化（NF4）加载，计算使用 fp16。")
    add_para(doc, "集成梯度（Integrated Gradients）是一种把输出变化分摊到中间量的公知方法：在基线激活和真实激活之间取若干采样点，对各点的梯度取平均。模式分数（Pattern Score）与集成梯度不是同一个量。模式分数是 softmax 之后、指定查询位置所在行、落在指定键位置上的注意力权重；键范围包含多格时，模式分数是这些格子的权重之和。")
    add_para(doc, "（2）与本发明最接近的实现方案", bold=True, indent=False)
    add_para(doc, "最接近的人工方案是：由分析人员指定层号和头编号，画出该头的注意力热力图，再凭一道或少数几道题判断这个头在看哪里。")
    add_para(doc, "最接近的自动方案是：从模型即将生成答案的位置做贡献排序，每一轮只把排名最前的若干头挂到一张图上，并用一个固定的轮数上限停止。该方案已经使用注意力缓存、贡献排序和命名后的若干条边，但展示结果只保留前若干名，并且把不同的键位置写在同一个名称下面。")

    add_heading_line(doc, "3、现有技术的缺点是什么？针对这些缺点，说明本发明的目的。")
    add_para(doc, "现有技术的缺点是技术上的，不是商业上的。")
    add_para(doc, "第一，覆盖不完整。64 层乘 64 个头共 4096 个查询头。人工热力图只能检查被点名的头。只保留每一轮前 12 名时，没有进入这 12 名、但在指定边上分数达到标准的头，会被记录成“没有发现”。本发明人曾因此把若干复制头记成只存在于一种数据集；用全部头的平均分重新核对后，这些头在另一种数据集上同样达到标准。")
    add_para(doc, "第二，同一条边的算法不固定，分数不能比较。最终位置读取“上一例输出”时，如果一边取输出第一格、另一边把整段输出相加，两个分数回答的不是同一个问题。查询末格读取“第 K 格”时，如果一边取各示例共享下标，另一边取与查询末位颜色相同的最后一格，两个键位置不是同一个词元。")
    add_para(doc, "第三，单道题不能代表一批题。例如在散点任务的查询首格看同色格这一关系上，头（33，2）的同色总和平均为 0.991，但在 18 道同色格不少于 4 个的题目中，只有 5 道同时满足“同色总和不低于 0.30 且最大一格占同色总和不超过 0.25”。只看其中一道分散的题，会把这个头写成均匀关注全部同色格。")
    add_para(doc, "第四，计算中断后不能续算。归因图如果只留在内存里，远程连接断开后只能从头再跑。一次前向若保存全部题目的完整注意力图，显存也不能承受。")
    add_para(doc, "本发明的目的是：给出一种自动化归因方法及实现该方法的系统。该方法从输出位置出发，按事先写明的查询位置、键范围、聚合方式和对照格为头打分；把被选中的头按查询、键、值三种角色挂到归因树上；把每一轮的节点、分数和停止原因写入文件；再用同一套边定义对第二种任务的全部查询头重新打分，区分两边都达到标准的头和只在一边达到标准的头。")

    add_heading_line(doc, "4、本发明技术方案的详细阐述")
    add_para(doc, "本发明同时包括方法和实现该方法的系统。下面先说明系统各模块及连接关系，再按图 1 说明方法步骤。阅读本节不看附图，也能够实施该方法。图 1 为黑白流程图。方格任务和散点任务只在位置标注一步产生不同的词元下标，从缓存前向开始进入同一个循环。")
    add_para(doc, "4.1 系统模块及连接关系", bold=True, indent=False)
    add_para(doc, "任务配置模块读取模型路径、题目路径、样本上限、量化方式和本轮要测量的边，并把这些参数传给模型加载模块和位置标注模块。")
    add_para(doc, "模型加载模块读取已经合并好的 fp16 权重，以 NF4 4 位量化装入 TransformerLens，并注册各层注意力和隐藏状态的前向钩子。4 位基座上不执行“合并后卸载”。低秩适配权重先在中央处理器上合并进 fp16，再做 4 位加载。钩子读出的查询头数与模型配置中的查询头数一致；键和值仍按 8 个分组共享。")
    add_para(doc, "位置标注模块接收一道题目的提示、三张候选网格、查询和标准答案，输出一组整数下标。这些下标是后面所有分数的键，不在这一步做注意力计算。")
    add_para(doc, "前向缓存模块把提示送入模型，保存每一层、每一个查询头在每个查询位置上的 softmax 后注意力图，以及隐藏状态、查询、键、值。注意力图按样本批写入，不把数百道题的完整注意力图同时留在显存中。")
    add_para(doc, "归因图模块保存当前树。根节点是语言模型输出头。其后每个节点包含层号、头编号、角色和边名称。角色只有三种：查询、键、值。全局图状态与注意力缓存放在独立的状态对象中，避免交互环境重新加载代码时丢掉已经挂上的节点。")
    add_para(doc, "集成梯度模块从归因图的当前节点列表出发，把最终位置上正确答案的损失分摊到更早层的组件，得到每个头的贡献，并取贡献绝对值之和最大的若干头作为本轮上游头。非有限数值记为 0。残差上的内积使用 32 位浮点计算。")
    add_para(doc, "聚类模块接收本轮上游头的注意力分布，输出若干组头。它只负责把看向相近位置的头放在一起，不代替模式分数。")
    add_para(doc, "模式分数模块接收注意力图和一条边定义，输出每个头在该边上的分数，以及在多格目标上的总和与最大一格占比。")
    add_para(doc, "扩展模块接收分数表，按第 4.3 节的优先顺序选出尚未挂接的头，为每个头建立查询、键、值节点，把边加到归因图上，再调用集成梯度模块进入下一轮。")
    add_para(doc, "状态模块在每一轮结束时写入当前树、分数表、已挂节点和停止原因；在批量核对时每完成 20 道题写入全部头的累计和。中断后从最后一份完整记录继续，不重复已完成的轮或已完成的题。")
    add_para(doc, "输出模块把归因树、全头分数表、跨任务对照表和可视化交给使用人。可视化中另有一个称为正边界（Positive Bound）的显示量，它不是模式分数，两者分列，不能互相替代。")

    add_para(doc, "4.2 输入", bold=True, indent=False)
    add_para(doc, "第一类输入是模型，如上所述的两个合并后模型：一个对应方格任务，一个对应散点任务。两个模型结构相同，权重不同，不能把一个模型的分数直接当成另一个模型的分数。")
    add_para(doc, "第二类输入是题目。每道题有三个示例和一个不给出答案的测试问题。每个示例有三张 3×3 候选网格、一块查询和一块输出，格子取值为 0 到 9。方格任务中，查询指定赢家网格上的若干下标，输出是从赢家切出的一块矩形。散点任务中，查询下标和答案下标是一组固定且互不重叠的位置，输出取这些答案下标上的值，这些格子不必相邻。两种题目的作用有两个：一是分别作为对应模型的微调数据；二是为归因提供可对齐的位置标注。它们不是外挂的规则库，系统也不把题目文本当成安全日志。")
    add_para(doc, "第三类输入是边定义。每一条边必须同时包含四项，缺任何一项都不进入打分：查询词元；键的范围；聚合方式，即取单格还是对多格求和；对照词元集合。系统中的边至少包括：最终位置到复制格（Final→Copy）；最终位置到上一例输出第一格（Final→DemoOut1）；最终位置到上一例整段输出（Final→DemoOutN）；最终位置到测试查询末格（Final→QLast）；测试查询末格到第 K 格；测试查询末格到各示例的查询末格；第 K 格到上一例第 K 格；第 K 格到上一例输出的全部数字之和。最终位置到最终位置、复制格到复制格只作为该位置是否看向自身的对照，不作为跨位置解释。")

    add_para(doc, "4.3 方法步骤", bold=True, indent=False)
    add_para(doc, "图 1 给出了从开始到结束的顺序。各步骤如下。")
    add_para(doc, "S1 位置标注。对三个示例同时求解唯一一组查询下标，使每个示例恰好有一张候选网格在这些下标上与查询一致。该候选记为赢家。查询下标从 0 起计，其最后一格在赢家上的位置记为第 K 格。【关键改进点 1】第 K 格与同色末格分开存储。同色末格是颜色等于查询末位、且在扫描顺序上最后出现的那一格，名称可以用 WinDigit，但它不是第 K 格，不能写入“查询末格到第 K 格”这条边的键范围。方格任务再在赢家上寻找与标准答案完全重合的矩形；若恰好有一个，其左上角记为复制格（Copy）。没有唯一矩形的方格题不参加复制格统计。散点任务的复制格是答案下标的第一格。同时记录测试查询末格、三个示例各自的查询末格、各示例输出第一格、各示例输出全部数字，以及赢家上除目标格以外的格子。测试提示不包含答案，最终位置取当前序列的最后一个词元，也就是模型即将写出答案第一个数字的位置。")
    add_para(doc, "S2 前向与缓存。将一道或一批提示输入 4 位模型。在每一层读取形状为“查询头 × 查询位置 × 键位置”的 softmax 后注意力。批量核对时按批执行，每 20 道题把累计分数写入检查点，避免一次保存全部注意力图。")
    add_para(doc, "S3 建立归因图。创建一个图，根节点为语言模型输出头，边名称记为“最终位置到最终位置”。数据集大小和隐藏维度写入图对象。根节点先做一次上游贡献计算，得到不超过 12 个贡献最大的头。")
    add_para(doc, "S4 集成梯度。对当前节点，沿基线激活到真实激活采样，把最终位置上正确词元的交叉熵损失分摊到更早层。注意力的值和注意力权重对输入是线性的，这两类量可以只做一次反向传播；其余组件使用多点集成梯度。只把当前节点所在层之前的组件计入。贡献先把非有限值置 0，再对每个头的绝对值求和，保留和最大的 k 个头。归因循环中 k 取 12。")
    add_para(doc, "S5 聚类。对本轮头的注意力分布做层次聚类，连接方式为 average，距离为詹森–香农散度（Jensen–Shannon divergence，JS 散度）。初始距离阈值是 0.35。若得到的组数少于 2，把阈值减 0.05，但不低于 0.15，再聚类一次。聚类失败时，把本轮全部上游头放入同一组，不中断后续打分。聚类图可以不显示，只保留分组和阈值。")
    add_para(doc, "S6 模式分数。对每一个进入本轮的头和每一条已定义的边，取查询词元所在行，再按聚合方式读取键范围。单格边的分数是该格权重。整段输出边的分数是这些格子的权重之和。【关键改进点 2】当键范围包含多格时，除总和外再计算最大一格占该总和的比例。总和接近 1 只说明权重落在目标集合内；占比用于区分权重是铺开的还是集中在少数格上。分散的判定同时要求：目标集合不少于 4 格，总和不低于 0.30，最大一格占比不高于 0.25。集中的判定同时要求：总和不低于 0.50，最大一格占比不低于 0.40。只满足总和、不满足占比的头，不记为均匀关注。")
    add_para(doc, "S7 选择前沿头并挂接。第 1 轮取模式分数表中排名最前的 2 个头。每个头按键、查询、值三种角色各建一个节点，边名称取该头在预定边中分数最高的一条。若这 2 个头在“最终位置到复制格”上的最高分低于 0.01，则不采用这次残差排序的结果，改为从第 32 层到最后一层，直接统计最终位置所在行到复制格所在列的注意力，取得分不低于 0.01 的前 2 个头；若仍然没有，才退回残差排序的前 2 个头。第 1 轮同时记录一个门槛：取“最终位置到复制格”最高分的一半；若使用了直接探测，门槛取探测最高分的一半。从第 2 轮起，按下列优先顺序为每个头选择第一条达到门槛的边：最终位置到复制格，角色为键；查询末格到同色末格，角色为查询；最终位置到上一例输出第一格，角色为键；查询末格到示例查询末格，角色为查询；最终位置到查询末格，角色为查询；最终位置到同色末格，角色为键；最终位置到上一例整段输出，角色为键。这里的“同色末格”只用于这条历史边的名称，不写入第 K 格的键范围。一条边达到门槛，是指其模式分数不低于 max(第 1 轮门槛, 0.05)。每轮最多新增 6 个节点。已经挂过的“层、头、角色、边名称”四元组不再挂接。新节点与当前节点之间加边，然后对新节点重复 S4。键角色把下一轮的前沿移到该头所读的词元；查询角色留在原查询位置。")
    add_para(doc, "循环停止。若某一轮没有新节点，停止原因记为“归因停滞”。若本轮贡献最大的头集合与上一轮相同，停止原因记为“上游头集合未变”。若已完成 5 轮仍未出现上述两种情况，停止原因记为“达到轮数上限”。【关键改进点 3】达到轮数上限只表示循环结束，不表示链路已经完整。是否把一条边写入最终解释，还要看 S9 的批量过线结果，不能只看循环停在第几轮。")
    add_para(doc, "S8 写出结果。输出当前树的文本、已挂节点清单、每条边的模式分数表、门槛、参考头、停止原因，以及可选的头可视化。工作记录写在持久化文件中。交互笔记本里，只覆盖两个固定标记之间的单元格，不改标记本身，以便断线后从最后一轮继续。")
    add_para(doc, "S9 跨任务全头核对。【关键改进点 1 的使用方式】对同一条边，分别在方格模型和散点模型上重复 S1、S2 和 S6，并且对 4096 个查询头全部保留平均分和过线样本数，不只保留前 12 名。一个头在一条边上过线，必须同时满足：平均模式分数不低于 0.15；该分数高于同一查询词元上的对照集合；至少 30% 的样本满足前两个条件。对照集合至少包含该查询词元自身。读取复制格时，对照还包括赢家上除复制格以外的格子和上一例输出。读取第 K 格时，对照还包括赢家上的其他格，以及其他候选在同一下标上的格子。一个头被记为两边作用相同，仅当四项边定义一致，并且两边都过线。只出现在某一边前 12 名中，不能作为“另一边没有该头”的结论。")
    add_para(doc, "归因循环和批量核对是前后两段，不是同一个阈值。循环里用于决定是否挂节点的数是第 1 轮门槛和 0.05；批量核对里用于判断两边是否同作用的数是 0.15 和 30% 样本比例。循环使用的答对样本目标数是 8，最多前向扫描 40 道题。批量核对使用各 500 道题。两段都使用 S1 的位置定义和 S6 的模式分数。")

    add_para(doc, "4.4 输出", bold=True, indent=False)
    add_para(doc, "输出有四类。第一类是归因树：节点含层号、头编号、角色和边名称，边连接该节点与它的上游。第二类是全头分数表：每条边、每个头的平均模式分数、过线样本数和样本总数。第三类是对照表：两边都过线的头，以及只在一边过线或在另一边平均低于 0.15、过线样本不足三成的头。第四类是在一道具体网格上画出的边，箭头指向对应格子，图例给出头编号。热力图只用于查看某一行的权重分布。")

    add_para(doc, "4.5 主要参数", bold=True, indent=False)
    add_table(
        doc,
        ["参数", "取值", "作用"],
        [
            ["查询头保留数 k", "归因循环取 12", "每一轮按贡献绝对值之和保留的上游头数量"],
            ["聚类阈值", "JS 散度 0.35；不足两组时减 0.05，最低 0.15", "把注意力分布相近的头分组"],
            ["第 1 轮挂接头数", "2", "每个头再拆成查询、键、值三个节点"],
            ["其后每轮新增节点上限", "6", "控制一轮扩展的宽度"],
            ["挂接分数下限", "max(复制格最高分的一半, 0.05)", "决定一条边能否在循环中挂节点"],
            ["直接探测触发", "复制格最高分低于 0.01", "从第 32 层起改用注意力列统计"],
            ["轮数上限", "5", "只结束循环，不代表链路完整"],
            ["循环样本", "答对 8 条，最多扫描 40 条", "用于建树"],
            ["批量过线", "平均不低于 0.15，高于对照，且至少 30% 样本满足", "用于两种任务比较"],
            ["批量样本", "每种任务 500 条；方格复制格为其中来源唯一的 158 条", "全头分数的统计范围"],
            ["检查点间隔", "20 条", "批量核对中断后续算"],
        ],
    )
    add_para(doc, "图 1 中，S5、S6、S7 与判断框构成循环。判断结果为“是”时回到 S5；为“否”时进入 S8 和 S9。", indent=False)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run()
    run.add_picture(str(PNG), width=Cm(14.5))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run("图1  自动化归因方法流程（黑白）")
    set_run_font(r, "仿宋", 12, bold=True)

    add_heading_line(doc, "5、本发明的关键点和发明点")
    add_para(doc, "发明点 1：边的四项定义与全头保留。每一条边同时绑定查询词元、键范围、聚合方式和对照集合。系统保存全部 4096 个查询头的平均模式分数和过线样本数。过线必须同时满足平均不低于 0.15、高于对照、且至少 30% 的样本满足该条件。前 12 名只是展示用的截断，截断之外的头只要过线就仍然记为该边的头。第 K 格与同色末格使用不同的键下标，不能因为名称相近而共用一条边。")
    add_para(doc, "发明点 2：两种几何任务共用从缓存到挂接的同一循环。方格任务的输出是矩形，散点任务的输出格子不必相邻。位置标注模块吸收这种差异，并在方格上来源矩形不唯一时拒绝为该题产生复制格下标。聚类、模式分数、挂接和停止条件不为两种任务各写一套。数据集提供的是微调后的模型权重和可对齐的位置，不是一组人工如果–那么规则。")
    add_para(doc, "发明点 3：多格目标同时输出总和与最大一格占比，并且把“循环停止”和“边是否成立”分开。总和与占比分别回答“权重是否落在目标集合”和“权重是否铺开”。归因循环可以用 5 轮上限结束，但一条边是否写入两种任务的对照表，只由发明点 1 的过线条件决定。")

    add_heading_line(doc, "6、本发明的优点及量化的实验数据")
    add_para(doc, "优点与第 3 节的缺点对应。")
    add_para(doc, "针对漏检：全头分数表可以找回没有进入前 12 名、但已经过线的头。若干复制头在两种任务上的平均模式分数都高于 0.15，且多数样本过线；只看前若干名时，它们曾被记成单侧头。")
    add_para(doc, "针对边定义不一致：同一套查询位置、键范围和对照集合可以在两个模型上各跑 500 道题，并直接列出两边都过线的头和只在一边过线的头。由此能够看出链路中哪一段共用头、哪一段换了头。")
    add_para(doc, "针对单题结论：同色总和与最大一格占比被同时保存。散点任务 20 道题中，有 18 道的查询首格拥有不少于 4 个同色格。头（40，58）在这 18 道上的同色总和平均为 0.997，最大一格占比平均为 0.514，满足分散条件的题目数为 0，满足集中条件的题目数为 16。因此该头被记为看同色格且权重集中，不被记为均匀关注每一个同色格。")
    add_para(doc, "针对中断：批量核对每 20 道题保存全部头的累计和；归因循环每轮保存树和停止原因。断线后从最后一份完整记录继续。")
    add_para(doc, "下列数字全部来自模式分数，不是遮蔽该头之后重新生成答案的准确率，也不是与人工分析相比的耗时。本发明人没有测量“相对人工的准确率提高百分之几”或“生成一条链路的时间缩短百分之几”，这两类百分比不写入本申请。过线的含义与第 4.3 节 S9 相同。")
    add_table(
        doc,
        ["关系", "任务", "样本数", "头（层，头）", "平均模式分数", "过线样本"],
        [
            ["最终位置读复制格", "散点", "500", "（55，39）", "0.711", "470"],
            ["最终位置读复制格", "方格", "158", "（54，22）", "0.732", "136"],
            ["最终位置读上一例输出第一格", "散点", "500", "（47，20）", "0.707", "494"],
            ["最终位置读上一例输出第一格", "方格", "500", "（41，15）", "0.704", "497"],
            ["测试查询末格读第 K 格", "散点", "500", "（48，3）", "0.598", "376"],
            ["测试查询末格读第 K 格", "方格", "500", "（45，8）", "0.578", "372"],
            ["第 K 格读上一例输出全部数字之和", "散点", "500", "（44，38）", "0.224", "334"],
            ["第 K 格读上一例输出全部数字之和", "方格", "500", "（27，20）", "0.536", "410"],
            ["同上，换到另一任务", "散点", "500", "（27，20）", "0.091", "91"],
            ["同上，换到另一任务", "方格", "500", "（44，38）", "0.084", "73"],
        ],
    )
    add_para(doc, "表中“第 K 格读上一例输出”使用的是上一例输出全部数字的权重之和，查询位置是第二例的第 K 格，不是输出第一格。方格上这条边最强的头是（27，20），410/500 过线；同一头在散点上平均只有 0.091，91/500 过线。散点上这条边最强的头是（44，38），334/500 过线；同一头在方格上平均只有 0.084，73/500 过线。因此这一段不记为两边共用同一个头。")
    add_para(doc, "四个示例位置同时锁定第 K 格，是更严的计数，不是上表中的单次过线数。散点上（48，3）有 104/500 道题在四个位置同时过线；方格上（45，8）有 102/500 道题同时过线。不能写成每一个示例位置都锁定了第 K 格。")
    add_para(doc, "方格上“第一例输出第一格读答案来源格”只在来源矩形唯一的题目上计算，样本数为 157。头（45，11）平均 0.457，85/157 过线。散点任务没有这条矩形来源边，不能补写成散点上也测量了该边。")

    add_heading_line(doc, "7、可替代的实施方式")
    add_para(doc, "下列替代仍然完成本发明的目的：用固定的边定义给头打分，把选中的头挂成可重算的归因树，并在两种任务上用同一标准比较。替代实施方式改变的是距离、采样点数、停止条件或模型，不改变四项边定义。")
    add_para(doc, "第一，聚类距离可以由 JS 散度改为余弦距离。余弦距离的取值范围与 JS 散度不同，初始阈值改用 0.3 量级，而不是 0.35。组数仍至少为 2；不足时降低阈值后重试。聚类仍然只分组，不代替模式分数。")
    add_para(doc, "第二，对注意力值这种对输入线性的量，可以不取多个集成梯度采样点，只做一次反向传播。查询、键以及非线性路径仍使用多点集成梯度。两种做法都输出每个头的贡献，再按绝对值之和取前 k 个。")
    add_para(doc, "第三，可以不设 5 轮上限，只在“没有新节点”或“上游头集合与上一轮相同”时停止。若保留轮数上限，该上限只结束循环。无论哪种停止方式，一条边是否成立都由平均不低于 0.15、高于对照、且至少 30% 样本过线来决定。")
    add_para(doc, "第四，0.15 和 30% 可以在相近范围内调整，例如平均阈值取 0.10 至 0.20、样本比例取 20% 至 40%。一旦选定，两种任务必须使用同一组数。调整阈值不能改变查询词元、键范围、求和方式和对照集合。")
    add_para(doc, "第五，模型不限于 Qwen3-32B。只要能输出各查询头 softmax 之后的注意力图，并能对中间激活求梯度，就可以接入。权重可以是 fp16，也可以是先合并再做 4 位量化。直接在 4 位基座上合并后卸载，不作为替代实施方式。")
    add_para(doc, "第六，任务不限于方格和散点。新任务只要能为每个示例确定赢家，并标出最终位置、查询位置、键范围和对照格，就使用同一循环。若某一格在几何上不唯一，该题不参加依赖该格的统计，而不是用一个最近的格子代替。")
    add_para(doc, "第七，直接探测的起始层 32 可以改为其他层。该探测只在第 1 轮“最终位置到复制格”的最高分低于 0.01 时启用。")

    add_heading_line(doc, "8、其他有助于专利代理人理解本技术的资料")
    add_para(doc, "术语以本节为准，全文保持一致。", indent=False)
    add_table(
        doc,
        ["用语", "含义"],
        [
            ["最终位置", "测试提示的最后一个词元，模型即将写出答案第一个数字的位置"],
            ["模式分数", "softmax 之后，查询位置所在行在键范围上的注意力；多格时为权重之和"],
            ["第 K 格", "各示例共享的查询下标中的最后一格，落在赢家网格上的那一格"],
            ["同色末格", "颜色等于查询末位、按扫描顺序最后出现的一格；不是第 K 格"],
            ["复制格", "方格：赢家上与标准答案矩形唯一重合区域的左上角；散点：答案下标的第一格"],
            ["过线", "平均模式分数不低于 0.15，高于同一查询位置的对照，且至少 30% 样本满足"],
            ["查询 / 键 / 值节点", "同一个头的三种角色。键节点把下一轮前沿移到被读的词元"],
            ["正边界", "可视化界面中的另一个显示量，不是模式分数"],
        ],
    )
    add_para(doc, "实现上述模块的程序包括：图状态与注意力缓存、集成梯度与建树、层次聚类、模型钩子与 4 位权重读取，以及驱动整段循环的脚本。权利要求可以按第 4 节的模块功能撰写，不必把源代码文件名写进权利要求。")
    add_para(doc, "请代理人注意三件不能写成技术效果的事项。第一，第 6 节的数字是注意力权重，不是删掉某个头以后答案是否仍然正确。第二，方格复制格和来源格的样本数是 158 和 157，不是 500。第三，四个示例位置同时锁定第 K 格只占约两成样本，不能概括成所有示例位置都锁定第 K 格。")
    add_para(doc, "图 1 的电子版与本交底书放在同一目录，文件名为“图1-自动化归因流程.png”，为黑白图，可直接贴入申请文件。若代理人需要可编辑的框图，按图中 S1 至 S9 的顺序重画即可：判断框为“是”时回到 S5，为“否”时进入 S8、S9。")

    add_heading_line(doc, "注意：")
    add_para(doc, "1. 请尽量全面、清楚地描述具体技术方案，不能只有原理或仅做功能介绍。", indent=False)
    add_para(doc, "2. 英文缩写请尽量标注中文译文和英文原词。", indent=False)
    add_para(doc, "3. 应注意全文术语统一，避免术语出现前后不一致。", indent=False)

    doc.save(DOCX)
    print(DOCX)
    print(PNG)


if __name__ == "__main__":
    fill()
