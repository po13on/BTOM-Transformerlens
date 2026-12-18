# -*- coding: utf-8 -*-
"""Insert the architecture figure, the attribution flowchart, and the schedule table."""
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

SRC = Path("/home/hushengchun/project/BTOM-transformerlens/paper/中期.docx")
ARCH = Path("/home/hushengchun/project/BTOM-transformerlens/temp/system_arch.png")
FLOW = Path("/home/hushengchun/project/BTOM-transformerlens/temp/attribution_flow.png")
BACKUP = Path("/tmp/中期_bak_charts.docx")

CAP2 = (
    "图 2　自动化归因系统的分层结构。编排层按轮调度模型、记录断点并回写实验；"
    "分析层完成建图、集成梯度归因和头的聚类打分；支撑层保存图状态并反量化 4bit 权重，"
    "供分析层和接入层共用，不单独构成流程中的一步；接入层在分组查询注意力下抓取激活；"
    "对象层是本报告测量所用的模型与两种方格数据。箭头表示自上而下的调度与读取。"
)
CAP3 = (
    "图 3　自动化归因的执行流程。系统先缓存前向，再以输出层为种子做集成梯度；"
    "随后进入虚线框中的循环：按注意力模式聚类，用 Pattern Score 做功能打分，"
    "选取前沿头并按 Q、K、V 扩展归因树，同时写入断点。有新头且未到轮数上限时回到聚类，"
    "否则输出可复算的归因树。"
)
CAP_TBL = "表 2　中期以后的工作计划"

ROWS = [
    ["阶段", "时间", "工作内容", "验收口径"],
    [
        "微调前后对照",
        "2026.12–2027.2",
        "用合并前的 Qwen3-32B 重跑核心集 13 题，并补测合并前的行为基线。比较的头限于 (41,14)、(42,48)、(42,51)，第 45 层的 (45,8)、(45,9)、(45,11)、(45,13)，以及 (48,3) 和 (58,60)。同时继续追第 K 格的键由谁写成。",
        "指标与中期相同：Pattern Score、查询侧梯度投影、残差擦除。若合并前模型在测试位置做不对，只报告行为差异，不解释它并不使用的回路。若仍没有单个头超过前馈层，把“键是分布式写成的”写成否定结果，不再扩大扫描。",
    ],
    [
        "扩展一个任务深度",
        "2027.3",
        "优先把 dual_scat 扩到与 scat_targeted 同等的查询侧、键侧归因和干预。若字段对齐仍不稳，则改把方格任务上最终位置的两条候选关系补到与 K 链路同等级的干预。安全微调只放在讨论中。",
        "得到 dual_scat 的同深度记录，或最终位置这两条关系的干预记录。二者做一项，不并行加开新任务。",
    ],
    [
        "学位论文初稿",
        "2027.4",
        "章节只按能核对的证据排列：合成任务与方格数据，测量定义与 4bit 实现约束，示例数量和预测位置，冒号链路，K 链路，被干预否定的边，以及微调前后对照。",
        "提交学位论文初稿。未完成的多模型实验不写成结果。",
    ],
    [
        "送审与答辩",
        "2027.5–2027.6",
        "5 月送审并按评阅意见修改，6 月答辩。",
        "形成定稿并完成答辩。具体月份以学院当年通知为准。",
    ],
]
WIDTHS = [1860, 1680, 3020, 3020]  # 9580 dxa


def set_run_font(run, name, size, bold=False):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    rPr = run._element.get_or_add_rPr()
    rF = rPr.find(qn("w:rFonts"))
    if rF is None:
        rF = OxmlElement("w:rFonts")
        rPr.append(rF)
    rF.set(qn("w:ascii"), "Times New Roman")
    rF.set(qn("w:hAnsi"), "Times New Roman")
    rF.set(qn("w:eastAsia"), name)


def replace_once(paragraph, old, new):
    if old not in paragraph.text:
        raise SystemExit(f"missing text: {old[:40]}")
    if "blip" in paragraph._p.xml:
        raise SystemExit("refuse to edit a paragraph that contains a picture")
    if len(paragraph.runs) != 1:
        raise SystemExit(f"expected one run, got {len(paragraph.runs)}: {paragraph.text[:30]}")
    paragraph.runs[0].text = paragraph.runs[0].text.replace(old, new, 1)


def insert_paragraph_after(paragraph):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    return Paragraph(new_p, paragraph._parent)


def set_spacing(paragraph, before=0, after=120, line=360, first=None, align="center"):
    pPr = paragraph._p.get_or_add_pPr()
    for tag in ("w:spacing", "w:ind", "w:jc"):
        old = pPr.find(qn(tag))
        if old is not None:
            pPr.remove(old)
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:before"), str(before))
    spacing.set(qn("w:after"), str(after))
    spacing.set(qn("w:line"), str(line))
    spacing.set(qn("w:lineRule"), "auto")
    pPr.append(spacing)
    ind = OxmlElement("w:ind")
    ind.set(qn("w:firstLine"), "0" if first is None else str(first))
    pPr.append(ind)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), align)
    pPr.append(jc)


def add_caption(after, text, bold):
    p = insert_paragraph_after(after)
    set_spacing(p, before=120, after=80, line=360, align="center")
    run = p.add_run(text)
    set_run_font(run, "宋体", 10.5, bold=bold)
    return p


def add_picture(after, path, width_cm):
    p = insert_paragraph_after(after)
    set_spacing(p, before=120, after=40, line=240, align="center")
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    return p


def shade_header(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), "F4F7FA")
    tcPr.append(shd)


def write_cell(cell, text, header=False, center=False):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    valign = tcPr.find(qn("w:vAlign"))
    if valign is None:
        valign = OxmlElement("w:vAlign")
        tcPr.append(valign)
    valign.set(qn("w:val"), "center")
    p = cell.paragraphs[0]
    for extra in list(cell.paragraphs[1:]):
        extra._element.getparent().remove(extra._element)
    for run in list(p.runs):
        run._element.getparent().remove(run._element)
    set_spacing(p, before=40, after=40, line=240, align="center" if (header or center) else "left")
    run = p.add_run(text)
    set_run_font(run, "黑体" if header else "宋体", 10.5, bold=header)
    if header:
        shade_header(cell)


def set_table_geometry(table, widths):
    tbl = table._tbl
    tblPr = tbl.find(qn("w:tblPr"))
    style = OxmlElement("w:tblStyle")
    style.set(qn("w:val"), "a9")
    tblPr.insert(0, style)
    total = sum(widths)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(total))
    tblW.set(qn("w:type"), "dxa")
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    jc = tblPr.find(qn("w:jc"))
    if jc is None:
        jc = OxmlElement("w:jc")
        tblPr.append(jc)
    jc.set(qn("w:val"), "center")
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tblPr.append(borders)
    grid = tbl.find(qn("w:tblGrid"))
    for child in list(grid):
        grid.remove(child)
    for w in widths:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w))
        grid.append(gc)
    for row in table.rows:
        tr = row._tr
        trPr = tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for cell, w in zip(row.cells, widths):
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = OxmlElement("w:tcW")
                tcPr.append(tcW)
            tcW.set(qn("w:w"), str(w))
            tcW.set(qn("w:type"), "dxa")
    trPr = table.rows[0]._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    trPr.append(header)


def main():
    shutil.copy(SRC, BACKUP)
    doc = Document(str(SRC))

    # Renumber existing information-flow figures before the new 图 2 / 图 3 exist.
    s3 = doc.tables[2].rows[1].cells[0]
    replace_once(
        next(p for p in s3.paragraphs if p.text.startswith("图 2　move_to_match")),
        "图 2　",
        "图 4　",
    )
    replace_once(
        next(p for p in s3.paragraphs if p.text.startswith("图 3　题目")),
        "图 3　",
        "图 5　",
    )
    replace_once(
        next(p for p in s3.paragraphs if "图 2、图 3 是信息流图" in p.text),
        "图 1 是任务结构图，图 2、图 3 是信息流图，图上已标注参与各条边的头。",
        "图 1 是任务结构图，图 2、图 3 是自动化归因系统的结构与流程，图 4、图 5 是信息流图。信息流图上已标注参与各条边的头。",
    )

    s1 = doc.tables[1].rows[6].cells[0]
    tech = next(p for p in s1.paragraphs if p.text.startswith("核心模块分工如下"))
    replace_once(
        tech,
        "系统按“种子位置 → 打分扩展 → 聚类命名 → 再扩展”的循环推进，直到没有新头出现或达到轮数上限。中期的两条链路，正是这套循环在方格任务上跑出的结果。",
        "系统先以输出层为种子做集成梯度，再进入“聚类、功能打分、扩展归因树”的循环，直到没有新头出现或达到轮数上限。中期的两条链路，正是这套循环在方格任务上跑出的结果。模块之间的依赖见图 2，每一轮的步骤见图 3。",
    )
    pic2 = add_picture(tech, ARCH, 15.2)
    cap2 = add_caption(pic2, CAP2, bold=False)
    pic3 = add_picture(cap2, FLOW, 15.2)
    add_caption(pic3, CAP3, bold=False)

    # Point the postponed step at the new schedule table.
    nested = doc.tables[2].rows[0].cells[0].tables[0]
    evidence = nested.rows[5].cells[3]
    if evidence.text != "见第四板块":
        raise SystemExit(f"unexpected evidence cell: {evidence.text}")
    write_cell(evidence, "见第四板块表 2", center=False)

    sec4 = doc.tables[3].rows[0].cells[0]
    intro = sec4.paragraphs[1]
    replace_once(
        intro,
        "不再并行打开多模型榜和安全微调。",
        "不再并行打开多模型榜和安全微调。各阶段的时间、工作和验收口径见表 2。",
    )
    cap = add_caption(intro, CAP_TBL, bold=True)
    table = sec4.add_table(rows=len(ROWS), cols=4)
    cap._p.addnext(table._tbl)
    set_table_geometry(table, WIDTHS)
    for r, row_text in enumerate(ROWS):
        for c, text in enumerate(row_text):
            write_cell(
                table.rows[r].cells[c],
                text,
                header=(r == 0),
                center=(c < 2 or r == 0),
            )
    # Air between the table and the month-by-month paragraphs.
    nxt = table._tbl.getnext()
    if nxt is not None and nxt.tag == qn("w:p"):
        pPr = nxt.get_or_add_pPr() if hasattr(nxt, "get_or_add_pPr") else nxt.find(qn("w:pPr"))
        spacing = pPr.find(qn("w:spacing")) if pPr is not None else None
        if spacing is not None:
            spacing.set(qn("w:before"), "160")

    doc.save(str(SRC))
    print("saved", SRC)


if __name__ == "__main__":
    main()
