# -*- coding: utf-8 -*-
"""Apply the second full-review comments that can be fixed from the proposal and the measurements."""
from copy import deepcopy

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

SRC = "/home/hushengchun/project/BTOM-transformerlens/paper/中期.docx"
ROOT = "/home/hushengchun/project/BTOM-transformerlens/temp"


def repl(paragraph, old, new):
    if old not in paragraph.text:
        raise SystemExit("MISSING: " + old[:60])
    hits = [r for r in paragraph.runs if old in r.text]
    if len(hits) != 1:
        raise SystemExit(f"runs {len(hits)} for {old[:40]!r}")
    hits[0].text = hits[0].text.replace(old, new, 1)
    print("ok", old[:36])


def insert_after(paragraph, text):
    new_el = deepcopy(paragraph._p)
    for t in new_el.iter(qn("w:t")):
        t.text = ""
    # put the whole sentence in the first w:t that we can find, drop extra runs' text
    texts = list(new_el.iter(qn("w:t")))
    if not texts:
        raise SystemExit("no w:t to clone")
    texts[0].text = text
    for extra in texts[1:]:
        extra.text = ""
    paragraph._p.addnext(new_el)
    return Paragraph(new_el, paragraph._parent)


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


def write_cell(cell, text, header=False):
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    run = p.add_run(text)
    set_run_font(run, "黑体" if header else "宋体", 10.5, bold=header)


def main():
    doc = Document(SRC)
    s1 = doc.tables[1].rows[6].cells[0]
    s2 = doc.tables[2].rows[0].cells[0]
    s3 = doc.tables[2].rows[1].cells[0]
    s4 = doc.tables[3].rows[0].cells[0]
    s5 = doc.tables[3].rows[1].cells[0]

    repl(s1.paragraphs[3],
         "有工作为这类分析建立了数学框架[18]",
         "Transformer 回路的数学框架见[18]")
    repl(s1.paragraphs[4], "白箱化", "白盒化")
    repl(s1.paragraphs[8], "没有任何一步需要题目之外的知识", "没有任何一步需要题外知识")
    repl(s1.paragraphs[11], "课题想要的白箱", "课题想要的白盒")
    repl(s1.paragraphs[12],
         "隐藏维度 5120，头维度 128",
         "隐藏维度 5120，头维度 128。查询投影是 64×128=8192，大于隐藏维度，再由输出投影回到 5120，这是该模型的分组查询设定，不是笔误")
    repl(s1.paragraphs[12],
         "缓存注意力模式和残差[4]",
         "缓存注意力模式和残差（每一层写回、并交给后面层的隐藏状态）[4]")
    repl(s1.paragraphs[18],
         "不交付微调前模型上的同一套分数，所以现在不能判断这些回路是预训练里就有的，还是这次监督微调写成的",
         "不交付未微调的基座 Qwen3-32B 上的同一套分数，所以现在不能判断这些回路是基座里就有的，还是这次监督微调写成的")
    repl(s1.paragraphs[31],
         "金标 logit 指模型在最终位置赋给正确数字 token 的 softmax 之前的分数，用来衡量干预对输出的影响。",
         "正确答案的 logit 指模型在计分位置赋给正确数字 token 的、softmax 之前的分数，用来衡量干预对输出的影响。")
    repl(s1.paragraphs[38],
         "推迟到中期以后的目标有四项，按顺序执行：一是用同一批 13 题、同一套头和同一种干预重跑合并前的模型，补微调前后对照（对应 Q4）；二是把 dual_scat 上的稳健性核对扩展到与 scat_targeted 同等的查询侧、键侧归因和干预深度；三是讨论这些回路能否作为安全审计的观测点；四是多模型行为基线，放在最后，避免测量口径还没固定就横向比较。四项之间的取舍标准也先定下来：如果微调前模型在这批题上根本做不对，就如实报告行为差异，不硬解释一条它并不使用的回路，把对比结论写成“该回路为微调所建立或显著加强”；如果做对了，再用同一套分数比较回路差异。两种结果都能回答 Q4，只是答案不同。",
         "2026 年 11 月以后还要做的事不在这里展开，统一见第四部分表 2。对照对象是未微调的基座 Qwen3-32B，也就是 LoRA 微调之前的权重，不是把已经训好的 LoRA 合并回权重之前的那个中间状态。")
    insert_after(s1.paragraphs[18],
                 "本阶段实际做完的，可以收成四项：一是一套可断点续跑的自动化归因系统；二是按 move_to_match 的规则重新生成的两个数据集，各 2000 题；三是核心集 13 题上逐头的归因与干预记录；四是两条经过干预的链路，一条在第一个示例的冒号，一条从第二个示例起锁定第 K 格。")

    repl(s2.paragraphs[2],
         "对照开题报告的六步研究路线，第 1 步（合成任务数据集构建与验证）已经完成，第 4 步已完成微调与合并（其对行为的影响待第 3 步补测），第 2、3、6 步未做，第 5 步（微调前后内部机制对比）推迟到 2026 年 12 月至 2027 年 2 月（原因见下文）。",
         "开题写的是三项实验，没有排月份，也没有“六步”这张表。三项是：（1）多模型在合成任务上的行为基准；（2）在未微调的基座上做机制剖析；（3）监督微调之后用同一套方法重测并比较。中期把它们拆成六项来对照：第 1 项数据集对应开题里的程序化生成，第 2、3 项就是实验（1）（2），第 4、5 项是实验（3）拆开的微调和对比，第 6 项缺陷分析开题没有单列。第 1 项已经完成，第 4 项已完成微调与合并（其对行为的影响要等基座上的行为基线，随第 3 项补测），第 2、3、6 项未做，第 5 项推迟到 2026 年 12 月至 2027 年 2 月。")
    repl(s2.paragraphs[3], "表 1　开题六步的完成状态", "表 1　对照开题三项实验的完成状态")
    repl(s2.paragraphs[5],
         "还没在合并前的模型上重跑",
         "还没在未微调的基座 Qwen3-32B（LoRA 微调之前的权重）上重跑")
    repl(s2.paragraphs[5], "第 3 步在合并前模型上算出的分数", "第 3 步在未微调基座上算出的分数")
    repl(s2.paragraphs[8],
         "与表外那项回路工序对应的，是开题最需要的那类证据：",
         "六步之外、本期实际做完的回路测量，给出的是开题最需要的那类证据：")

    nt = s2.tables[0]
    write_cell(nt.rows[2].cells[1], "—（开题实验（1），未定时间）")
    write_cell(nt.rows[3].cells[1], "—（开题实验（2），未定时间）")
    write_cell(nt.rows[6].cells[1], "—（开题未单列）")
    repl(nt.rows[4].cells[3].paragraphs[0], "由本报告完成", "由本人完成")
    repl(nt.rows[4].cells[3].paragraphs[0], "合并前基线", "未微调基座上的行为基线")

    repl(s3.paragraphs[2],
         "故比第一部分（三）的 17 题多 3 题",
         "20 题 = 第一部分（三）那 17 题赢家唯一，再加 3 题块可定位但赢家不唯一")
    repl(s3.paragraphs[2],
         "三个示例时第一格全对（20/20），两个示例对 17 题，一个示例对 16 题。",
         "三个示例、两个示例、一个示例的第一格正确率分别是 20/20、17/20、16/20。准确率按生成程序记录的 Output 第一格判定；赢家不唯一的 3 题也以这条记录为准，不把其他候选上对得上的格子算成对。")
    repl(s3.paragraphs[2],
         "一个示例时，最后一例和第一个示例是同一个位置，但这两组头的交集是空的。",
         "一个示例时，最后一例和第一个示例落在同一个位置，但这两组头的交集是空的。这说明“钉在示例 1 上”和“跟着最后一例走”是两批头，不是同一批头因为位置重合而撞在一起。")
    repl(s3.paragraphs[3],
         "在未用于示例数量实验的题里取末格预测正确的 100 题（题号 move_to_match_0040 起；与核心集 13 题有 4 题重叠，但这类题没进示例数量实验）",
         "另取末格预测正确的 100 题（题号从 move_to_match_0040 起）。这 100 题和示例数量实验的 20 题并不独立：已核对的名单里至少有 0053、0055、0056、0058 四题两边都在，完整交集没有逐题清单。重叠题在两个实验里用的是不同提示，数字仍分开报")
    repl(s3.paragraphs[3],
         "把 47 个仍读 CopyN 的头的输出置零，金标 logit 从 29.315 降到 23.125（差 −6.190），末格正确率从 100/100 降到 60/100；把全部 58 个强复制头置零，logit 从 29.315 降到 23.318（差 −5.997），正确率降到 58/100。多出来的 11 个头里有净负贡献，把平均跌幅抵消了 0.193，所以 58 个头的 logit 跌幅反而小于其中 47 个；正确率则再降 2 题，两个指标不是同一方向。",
         "把 47 个在末格位置上仍按第一格方式读数的头的输出置零，正确答案的 logit 从 29.315 降到 23.125（差 −6.190），末格正确率从 100/100 降到 60/100；把全部 58 个强复制头置零，logit 从 29.315 降到 23.318（差 −5.997），正确率降到 58/100。多出来的 11 个头和其余 47 个有冗余：联合置零时 logit 只比 47 个那次高 0.193，正确率再降 2 题。100 题上 2 题的差别落在抽样波动里，因此不从这两次联合置零推断这 11 个头各自的贡献方向。")
    repl(s3.paragraphs[3],
         "所以，把赢家里对应格子的内容抄到要预测的位置，这一路对输出有明确的因果影响；只读上一例同一角色的那一路，弱得多。",
         "所以，在已经比较的这几组头之间，把赢家里对应格子的内容抄到要预测的位置，对输出的影响明显更大；只读上一例同一角色的那一路，弱得多。还没有“同层随机抽同样数量的头置零”的对照，因此这里不把“相对随机也更强”写成已经证实的结论，这项补测列在第五部分。")
    repl(s3.paragraphs[5],
         "第一个示例的 query 首格，这些头的平均候选份额约为 0.39；query 末格约为 0.41，都只比基线高 0.06–0.08",
         "第一个示例的 query 首格，这些头的平均候选份额约为 0.39；query 末格约为 0.41，都只比随机水平 0.33 高 0.06–0.08。query 首格和末格没有像冒号那样给出逐题取并集后的头数，这里只报跨题均值")
    repl(s3.paragraphs[5], "均匀基线约为 9/27≈0.33", "随机水平约为 9/27≈0.33")
    repl(s3.paragraphs[6],
         "但不是冒号当场又把 query 数字读了一遍。",
         "但不是冒号当场又把 query 数字读了一遍。屏蔽 query 和屏蔽候选格都不改变份额，说明偏向也不是当场从这两路读来的；它的具体输入来源还没有定位，目前只知道在第 47 层之前已经写进残差。")
    repl(s3.paragraphs[8],
         "第一个示例是 K 上 0.233、其余同色格 0.409",
         "第一个示例是 K 上 0.233、其余同色格合计 0.409")
    repl(s3.paragraphs[8],
         "第二个示例是 K 上 0.502、其余同色格 0.274",
         "第二个示例是 K 上 0.502、其余同色格合计 0.274")
    repl(s3.paragraphs[8],
         "测试问题上是 K 上 0.696、其余同色格 0.154",
         "测试问题上是 K 上 0.696、其余同色格合计 0.154")
    repl(s3.paragraphs[9],
         "第 45 层的 (45,8)、(45,9)、(45,11)、(45,13) 看第 K 格约在 0.40 到 0.51",
         "第 45 层的 (45,8)、(45,9)、(45,11)、(45,13) 四个头各自看第 K 格的注意力约在 0.40 到 0.51")
    repl(s3.paragraphs[16],
         "这份质量主要在左上角第一格，平均约 0.38，右上角约 0.10，左下、右下两格约等于 0",
         "这份质量主要在左上角第一格，平均约 0.38，右上角约 0.10，左下、右下两格约等于 0。四格相加约 0.48，与合计 0.52 相差约 0.04，差额在 Output 区块里这四格以外的位置，不计入第一格")
    repl(s3.paragraphs[19], "压低金标 logit", "压低正确答案的 logit")
    repl(s3.paragraphs[20],
         "相对开题，这一阶段的进展可收成三条可检验的主张，每条都有证据。其一，",
         "相对开题，这一阶段的测量可以收成三条发现，每条都有证据；方法上的贡献是前面那套可断点续跑的归因系统，不和这三条发现混在一起。发现一，")
    repl(s3.paragraphs[20], "其二，", "发现二，")
    repl(s3.paragraphs[20], "其三，", "发现三，")
    repl(s3.paragraphs[20],
         "功能分组因此比“复制、绑定、抑制”更细",
         "功能分组因此比间接宾语识别里的“复制名字、压住干扰项、读问题”[3]更细")
    repl(next(p for p in s3.paragraphs if p.text.startswith("图 1　")) if False else s1.paragraphs[7],
         s1.paragraphs[7].text,
         "图 1　方格任务 move_to_match_0000 的结构，只画格子，不画注意力。前三行是示例：绿框为赢家，红框为 F 与 K。问题行不标赢家，也不标 F、K；Output 第一格是虚线问号。")
    # The above uses s1[7] which is 图 1. Verify start.
    repl(next(p for p in s3.paragraphs if p.text.startswith("图 4　")),
         next(p for p in s3.paragraphs if p.text.startswith("图 4　")).text,
         "图 4　move_to_match_0000 上从示例 2 到问题的关系。问题的上一例是示例 3：紫线只连问题到示例 3、示例 3 到示例 2。红线从 query 末格指向本例第 K 格，0.502 与 0.696 是 (48,3)。绿线从第 K 格指向上一例 Output 第一格，橙线指向上一例第 K 格。示例 1 不在图中，它不锁定 K。")

    repl(s4.paragraphs[3], "用合并前的 Qwen3-32B 重跑这 13 题，同时补测合并前的行为基线",
         "用未微调的基座 Qwen3-32B 重跑这 13 题，同时补测基座上的行为基线")
    repl(s4.paragraphs[3], "如果预训练模型在测试位置上做不对", "如果未微调的基座在测试位置上做不对")
    repl(s4.paragraphs[3], "写成否定结果", "写成负结果")
    repl(s5.paragraphs[1],
         "多模型则在六步之内、但排在第 5 步之后（见表 1）",
         "多模型是开题实验（1），排在基座对照之后，见表 2")
    repl(s5.paragraphs[2], "写成否定结果", "写成负结果")
    repl(s5.paragraphs[2],
         "范围风险：安全微调只放在讨论里，等方格回路在微调前后的差异测完再决定是否单独立项，不提前写成计划。",
         "范围风险：安全微调只放在讨论里，等方格回路在基座与微调模型上的差异测完再决定是否单独立项。另外补一项同层随机置零：与 58 个强复制头数量相同、层也相同，抽几次，报告 logit 降幅的均值和范围，用来判断现在的跌幅是不是只在已命名的头之间成立。")

    t2 = s4.tables[0]
    repl(t2.rows[1].cells[2].paragraphs[0],
         "用合并前的 Qwen3-32B 重跑核心集 13 题，并补测合并前的行为基线。",
         "用未微调的基座 Qwen3-32B 重跑核心集 13 题，并补测基座上的行为基线。")
    repl(t2.rows[1].cells[3].paragraphs[0], "若合并前模型在测试位置做不对", "若未微调的基座在测试位置做不对")
    repl(t2.rows[1].cells[3].paragraphs[0], "写成否定结果", "写成负结果")
    new = t2.add_row()
    values = [
        "多模型行为基线",
        "2027.4",
        "口径固定之后再做，只报行为准确率，不重做回路。至少含未微调的基座和当前微调模型，再加一个对照模型。",
        "一张方格任务准确率表。不写成机制结论。",
    ]
    for cell, text, center in zip(new.cells, values, (True, True, False, False)):
        write_cell(cell, text)
        # center short columns
        if center:
            pPr = cell.paragraphs[0]._p.get_or_add_pPr()
            jc = pPr.find(qn("w:jc"))
            if jc is None:
                jc = OxmlElement("w:jc")
                pPr.append(jc)
            jc.set(qn("w:val"), "center")
    # place before 学位论文初稿 (row 3 before the append; after append it is still row 3)
    t2.rows[3]._tr.addprevious(new._tr)

    def replace_pic(paragraph, path, cm):
        for r in list(paragraph.runs):
            r._element.getparent().remove(r._element)
        paragraph.add_run().add_picture(path, width=Cm(cm))

    jobs = [
        (s1, "图 1　", ROOT + "/task_structure_0000.png", 15.5),
        (s3, "图 4　", ROOT + "/chain_0000.png", 15.5),
        (s3, "图 5　", ROOT + "/final_0000.png", 15.5),
    ]
    for cell, key, path, cm in jobs:
        for i, p in enumerate(cell.paragraphs):
            if p.text.startswith(key):
                img = cell.paragraphs[i - 1]
                if "blip" not in img._p.xml:
                    raise SystemExit("no picture before " + key)
                replace_pic(img, path, cm)
                print("pic", key)
                break
        else:
            raise SystemExit("no " + key)

    doc.save(SRC)
    print("saved")


if __name__ == "__main__":
    main()
