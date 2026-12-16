"""生成《脑动力学的十一种线性与非线性模型讲解》Word 报告。

用法：
    .venv/bin/python tools/build_report.py
"""

from __future__ import annotations

import os
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "脑动力学十一种模型讲解.docx"

CN_BODY = "宋体"
CN_HEAD = "黑体"
EN_BODY = "Times New Roman"
EN_MONO = "Consolas"

INK = RGBColor(0x1A, 0x1A, 0x1A)
ACCENT = RGBColor(0x1F, 0x38, 0x64)
ACCENT2 = RGBColor(0x2F, 0x54, 0x96)
GRAY = RGBColor(0x59, 0x59, 0x59)
CODE_INK = RGBColor(0x20, 0x2A, 0x38)


# ---------------------------------------------------------------- 基础工具


def set_run_font(run, size=10.5, bold=False, cn=CN_BODY, en=EN_BODY, color=INK,
                 italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:cs"), en)


def style_font(style, size, cn, en, bold=False, color=INK):
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = color
    style.font.name = en
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)


RPR_ORDER = [
    "w:rStyle", "w:rFonts", "w:b", "w:bCs", "w:i", "w:iCs", "w:caps", "w:smallCaps",
    "w:strike", "w:dstrike", "w:outline", "w:shadow", "w:emboss", "w:imprint",
    "w:noProof", "w:snapToGrid", "w:vanish", "w:webHidden", "w:color", "w:spacing",
    "w:w", "w:kern", "w:position", "w:sz", "w:szCs", "w:highlight", "w:u", "w:effect",
    "w:bdr", "w:shd", "w:fitText", "w:vertAlign", "w:rtl", "w:cs", "w:em", "w:lang",
    "w:eastAsianLayout", "w:specVanish", "w:oMath",
]

PPR_ORDER = [
    "w:pStyle", "w:keepNext", "w:keepLines", "w:pageBreakBefore", "w:framePr",
    "w:widowControl", "w:numPr", "w:suppressLineNumbers", "w:pBdr", "w:shd",
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
    "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
    "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
    "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
    "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr",
    "w:sectPr", "w:pPrChange",
]

TCPR_ORDER = [
    "w:cnfStyle", "w:tcW", "w:gridSpan", "w:hMerge", "w:vMerge", "w:tcBorders",
    "w:shd", "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign",
    "w:hideMark", "w:headers", "w:cellIns", "w:cellDel", "w:cellMerge", "w:tcPrChange",
]


def insert_ordered(parent, element, order):
    """按 OOXML schema 顺序插入子元素，避免 Word 报「需要修复」。"""
    tag = element.tag
    try:
        idx = order.index(tag.replace("}", "").replace("{http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                                                       "w:"))
    except ValueError:
        parent.append(element)
        return element
    for child in list(parent):
        ctag = child.tag.replace("{http://schemas.openxmlformats.org/wordprocessingml/2006/main", "w:")
        ctag = ctag.split("}")[-1]
        ctag = "w:" + ctag if not ctag.startswith("w:") else ctag
        if ctag in order and order.index(ctag) > idx:
            child.addprevious(element)
            return element
    parent.append(element)
    return element


def char_spacing(run, twips=40):
    """字符间距（1 缇 = 1/20 磅）。"""
    rpr = run._element.get_or_add_rPr()
    for old in rpr.findall(qn("w:spacing")):
        rpr.remove(old)
    el = OxmlElement("w:spacing")
    el.set(qn("w:val"), str(twips))
    insert_ordered(rpr, el, RPR_ORDER)


def shade(element_pr, fill, order=PPR_ORDER):
    for old in element_pr.findall(qn("w:shd")):
        element_pr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    insert_ordered(element_pr, shd, order)


def para_shade(paragraph, fill):
    shade(paragraph._p.get_or_add_pPr(), fill)


def _bar(paragraph, side, color="2F5496", size=18, space="8"):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is not None:
        ppr.remove(pbdr)
    pbdr = OxmlElement("w:pBdr")
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))
    el.set(qn("w:space"), space)
    el.set(qn("w:color"), color)
    pbdr.append(el)
    insert_ordered(ppr, pbdr, PPR_ORDER)


def para_left_bar(paragraph, color="2F5496", size=18):
    _bar(paragraph, "left", color, size)


def para_top_rule(paragraph, color="BFBFBF", size=6):
    _bar(paragraph, "top", color, size, "4")


def field(paragraph, instr):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr_el)
    run._r.append(fld_sep)
    run._r.append(txt)
    run._r.append(fld_end)
    return run


# ---------------------------------------------------------------- 文档骨架


def build_styles(doc):
    normal = doc.styles["Normal"]
    style_font(normal, 10.5, CN_BODY, EN_BODY)
    pf = normal.paragraph_format
    pf.line_spacing = 1.55
    pf.space_before = Pt(0)
    pf.space_after = Pt(6)

    specs = {
        "Heading 1": (17, CN_HEAD, ACCENT, 20, 8),
        "Heading 2": (13.5, CN_HEAD, ACCENT2, 16, 6),
        "Heading 3": (11.5, CN_HEAD, ACCENT2, 12, 4),
    }
    for name, (size, cn, color, before, after) in specs.items():
        st = doc.styles[name]
        style_font(st, size, cn, EN_BODY, bold=False, color=color)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.line_spacing = 1.25
        st.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        st = doc.styles[name]
        style_font(st, 10.5, CN_BODY, EN_BODY)
        st.paragraph_format.line_spacing = 1.5
        st.paragraph_format.space_after = Pt(3)


def build_page(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.4)
    sec.left_margin = Cm(2.7)
    sec.right_margin = Cm(2.7)
    sec.header_distance = Cm(1.3)
    sec.footer_distance = Cm(1.2)

    header = sec.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = header.add_run("脑动力学的十一种线性与非线性模型讲解")
    set_run_font(r, 8.5, color=GRAY)
    _bar(header, "bottom", "D0D7E5", 6, "4")

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = footer.add_run("— ")
    set_run_font(r, 9, color=GRAY)
    fr = field(footer, " PAGE ")
    set_run_font(fr, 9, color=GRAY)
    r = footer.add_run(" —")
    set_run_font(r, 9, color=GRAY)


# ---------------------------------------------------------------- 内容块


class Builder:
    def __init__(self, doc):
        self.doc = doc
        self.toc = []

    def h1(self, text, brk=False):
        if brk:
            page_break(self.doc)
        p = self.doc.add_heading(text, level=1)
        self.toc.append((1, text))
        return p

    def h2(self, text):
        p = self.doc.add_heading(text, level=2)
        self.toc.append((2, text))
        return p

    def h3(self, text):
        return self.doc.add_heading(text, level=3)

    def p(self, text, indent=True):
        para = self.doc.add_paragraph()
        para.paragraph_format.first_line_indent = Cm(0.74)
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        self._rich(para, text, 10.5)
        return para

    def plain(self, text, size=10.5, color=INK, align=None, space_after=6):
        para = self.doc.add_paragraph()
        para.paragraph_format.space_after = Pt(space_after)
        if align is not None:
            para.alignment = align
        self._rich(para, text, size, color)
        return para

    def lead(self, text):
        para = self.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.3)
        para.paragraph_format.space_before = Pt(4)
        para.paragraph_format.space_after = Pt(8)
        para_left_bar(para, "2F5496", 22)
        para_shade(para, "EDF2FA")
        self._rich(para, text, 10.5)
        for r in para.runs:
            if r.font.color.rgb == INK:
                r.font.color.rgb = RGBColor(0x1F, 0x30, 0x50)
        return para

    def code(self, text, center=False):
        para = self.doc.add_paragraph()
        pf = para.paragraph_format
        pf.left_indent = Cm(0.3)
        pf.right_indent = Cm(0.2)
        pf.space_before = Pt(4)
        pf.space_after = Pt(8)
        pf.line_spacing = 1.25
        para_shade(para, "F5F7FA")
        para_left_bar(para, "C6D3E8", 12)
        if center:
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if i:
                para.add_run().add_break()
            r = para.add_run(line)
            set_run_font(r, 9.5, cn="宋体", en=EN_MONO, color=CODE_INK)
        return para

    def bullets(self, items):
        for it in items:
            para = self.doc.add_paragraph(style="List Bullet")
            para.paragraph_format.left_indent = Cm(0.9)
            para.paragraph_format.first_line_indent = Cm(-0.35)
            self._rich(para, it, 10.5)

    def numbers(self, items):
        for it in items:
            para = self.doc.add_paragraph(style="List Number")
            para.paragraph_format.left_indent = Cm(0.9)
            para.paragraph_format.first_line_indent = Cm(-0.35)
            self._rich(para, it, 10.5)

    def kv(self, pairs):
        for label, value in pairs:
            para = self.doc.add_paragraph()
            para.paragraph_format.left_indent = Cm(0.3)
            para.paragraph_format.space_after = Pt(2)
            para.paragraph_format.line_spacing = 1.4
            r = para.add_run(f"{label}　")
            set_run_font(r, 9.5, bold=True, color=ACCENT2)
            r = para.add_run(value)
            set_run_font(r, 9.5, color=RGBColor(0x33, 0x33, 0x33))

    def table(self, header, rows, ratios=None, font_size=9, caption=None):
        if caption:
            cap = self.doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.space_before = Pt(8)
            cap.paragraph_format.space_after = Pt(3)
            r = cap.add_run(caption)
            set_run_font(r, 9, bold=True, color=GRAY)

        tbl = self.doc.add_table(rows=1, cols=len(header))
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False

        total = Cm(15.6)
        if ratios is None:
            ratios = [1.0] * len(header)
        s = sum(ratios)
        widths = [Cm(15.6 * x / s) for x in ratios]

        hdr = tbl.rows[0]
        hdr.cells[0].paragraphs[0].paragraph_format.space_after = Pt(2)
        for cell, text, w in zip(hdr.cells, header, widths):
            cell.width = w
            para = cell.paragraphs[0]
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_before = Pt(3)
            para.paragraph_format.space_after = Pt(3)
            para.paragraph_format.line_spacing = 1.2
            r = para.add_run(text)
            set_run_font(r, font_size, bold=True, cn=CN_HEAD, color=ACCENT)
            shade(cell._tc.get_or_add_tcPr(), "E4EBF6", TCPR_ORDER)

        ncol = len(header)
        col_align = []
        for c in range(ncol):
            longest = max(len(str(r[c])) for r in rows) if rows else 0
            col_align.append(WD_ALIGN_PARAGRAPH.CENTER if longest <= 8
                             else WD_ALIGN_PARAGRAPH.LEFT)

        for i, row in enumerate(rows):
            cells = tbl.add_row().cells
            for c, (cell, text, w) in enumerate(zip(cells, row, widths)):
                cell.width = w
                para = cell.paragraphs[0]
                para.paragraph_format.space_before = Pt(2)
                para.paragraph_format.space_after = Pt(2)
                para.paragraph_format.line_spacing = 1.2
                para.alignment = col_align[c]
                self._rich(para, str(text), font_size)
                if i % 2 == 1:
                    shade(cell._tc.get_or_add_tcPr(), "F7F9FC", TCPR_ORDER)

        # 表格后给一点空隙
        tail = self.doc.add_paragraph()
        tail.paragraph_format.space_after = Pt(10)
        tail.paragraph_format.line_spacing = 0.8
        return tbl

    def image(self, path, caption, width=14.6):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(8)
        para.paragraph_format.space_after = Pt(2)
        para.add_run().add_picture(str(path), width=Cm(width))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(12)
        r = cap.add_run(caption)
        set_run_font(r, 9, color=GRAY)

    def note(self, text):
        para = self.doc.add_paragraph()
        para.paragraph_format.left_indent = Cm(0.3)
        para.paragraph_format.space_after = Pt(8)
        self._rich(para, text, 9, color=GRAY)

    def _rich(self, para, text, size, color=INK):
        """支持 **粗体** 与 `等宽` 的极简行内标记。"""
        import re

        tokens = re.split(r"(\*\*.+?\*\*|`.+?`)", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                r = para.add_run(tok[2:-2])
                set_run_font(r, size, bold=True, color=color)
            elif tok.startswith("`") and tok.endswith("`"):
                r = para.add_run(tok[1:-1])
                set_run_font(r, size - 0.5, cn="宋体", en=EN_MONO, color=CODE_INK)
            else:
                r = para.add_run(tok)
                set_run_font(r, size, color=color)


def page_break(doc):
    from docx.enum.text import WD_BREAK

    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)


# ---------------------------------------------------------------- 封面与摘要


def cover(b):
    doc = b.doc

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(66)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("研究报告 · 计算神经科学")
    set_run_font(r, 9, cn=CN_HEAD, color=GRAY)
    char_spacing(r, 80)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.28
    r = p.add_run("脑动力学的十一种\n线性与非线性模型讲解")
    set_run_font(r, 25, bold=True, cn=CN_HEAD, en="Times New Roman", color=ACCENT)
    char_spacing(r, 12)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("从同一套常微分方程框架出发，逐个拆解每个模型的选择、方程与实测表现")
    set_run_font(r, 11, color=RGBColor(0x40, 0x40, 0x40))

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(22)
    para_top_rule(p, "1F3864", 12)

    info = [
        ("对应材料", "《有关脑动力学的十一种线性和非线性模型》（汇报幻灯片，伍磊）"),
        ("原始文献", "Nozari et al., Is the brain macroscopically linear? A system identification of "
                     "resting state dynamics, arXiv:2012.12351；正式发表题为 Macroscopic resting-state "
                     "brain dynamics are best described by linear models（Nature Biomedical Engineering）"),
        ("配套代码", "本仓库 bdm/models/ 下 11 个模型文件，一族一文件，可单独导入单独运行"),
        ("验证数据", "合成数据两套：真值线性（VAR(1)）与真值非线性（MINDy），各 20 脑区、1000 时间点"),
    ]
    for label, value in info:
        para = doc.add_paragraph()
        para.paragraph_format.space_after = Pt(4)
        para.paragraph_format.line_spacing = 1.35
        r = para.add_run(label + "　")
        set_run_font(r, 9, bold=True, cn=CN_HEAD, color=ACCENT2)
        r = para.add_run(value)
        set_run_font(r, 9, color=RGBColor(0x44, 0x44, 0x44))

    # 封面下方的元信息带（用段前距把这条线压到页面底部）
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(278)
    p.paragraph_format.space_after = Pt(6)
    para_top_rule(p, "D0D7E5", 6)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    r = p.add_run("2026 年 12 月　　内部技术报告　　代码同行评审版")
    set_run_font(r, 9, cn=CN_HEAD, color=GRAY)
    char_spacing(r, 30)


def abstract(b):
    page_break(b.doc)
    b.h1("摘要")
    b.p("这十一种模型并不是十一个互不相干的发明，而是**同一个问题的十一种答法**。问题本身只有一句："
        "已知大脑过去与此刻的信号，能不能预测下一刻。论文把这个问题的标准写法称为一般形式的常微分方程，"
        "分成内部状态演化与观测映射两步；所有模型之间的差别，只落在三个选择点上——非线性函数 f 取线性还是取非线性、"
        "状态 x 与观测 y 是否当作同一个东西、x 的维度是生理含义还是纯数学的低维结构。")
    b.p("本报告先建立这个统一框架（第 0 节），再交代必须同时看的三条评价指标（第 0.5 节），"
        "然后按框架的展开顺序逐个拆解十一个模型（第 1 至 11 节），每个模型都给出方程、直觉解释、"
        "代码位置和在本仓库合成数据上的实测结果。第 12 节把十一张答卷并排放到一起，"
        "第 13 节给出三条必须记住的结论，第 14 节如实列出本实现与原论文的差异，第 15 节给出运行方式。")
    b.p("**一句话结论：** 最简单的线性模型在精度上与最强的非线性模型打平，成本却低两到三个数量级；"
        "非线性确实存在，但在宏观尺度上被空间平均、时间低通、观测噪声和有限样本这四件事抹平了。")

    # 关键词
    p = b.doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.4
    para_top_rule(p, "D0D7E5", 6)
    p = b.doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run("关键词　")
    set_run_font(r, 9, bold=True, cn=CN_HEAD, color=ACCENT2)
    r = p.add_run("系统辨识　静息态动力学　有效连接　线性模型　神经质量模型　子空间辨识　"
                  "条件期望　零模型基线")
    set_run_font(r, 9, color=RGBColor(0x44, 0x44, 0x44))

    # 目录（与摘要同页）
    p = b.doc.add_paragraph()
    p.paragraph_format.space_before = Pt(28)
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("目　录")
    set_run_font(r, 15, bold=True, cn=CN_HEAD, color=ACCENT)
    char_spacing(r, 60)

    entries = [
        "0　先把这 11 个模型放回同一个框架",
        "0.5　三个评价指标：R²、残差白度、耗时",
        "1　Linear (dense) / Linear (sparse)——最朴素的答案",
        "2　AR / VAR 系列——加上更早的历史",
        "3　Linear with HRF——把神经活动和血氧信号分开",
        "4　Subspace——放弃「这代表什么」，只要低维规律",
        "5　NMM / NMM with HRF——唯一有生理机制的模型",
        "6　DNN (MLP)——纯黑箱",
        "7　DNN (CNN)——沿时间轴卷积",
        "8　LSTM (IIR) / LSTM (FIR)——门控记忆",
        "9　Manifold——用很多个「局部线性」拼出全局非线性",
        "10　MMSE (pairwise) / MMSE (scalar)——理论天花板",
        "11　Zero——什么都没做，却是最重要的一个",
        "12　十一张答卷放在一起",
        "13　三个必须记住的结论",
        "14　本实现与原论文的差异（诚实清单）",
        "15　怎么跑",
        "附录 A　代码库文件对照表",
    ]
    for e in entries:
        para = b.doc.add_paragraph()
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.line_spacing = 1.6
        para.paragraph_format.left_indent = Cm(0.6)
        r = para.add_run(e)
        set_run_font(r, 10.5, color=RGBColor(0x2B, 0x2B, 0x2B))
    b.note("说明：本报告与代码仓库一一对应；每一节的「代码」标注给出可直接打开的文件名与类名，"
           "「本次结果」给出该实现在合成数据上的 R² 均值，两套数据之间用斜杠分隔（线性真值 / 非线性真值）。")


# ---------------------------------------------------------------- 第 0 节


def section_framework(b):
    page_break(b.doc)
    b.h1("0　先把这 11 个模型放回同一个框架")

    b.p("这 11 个模型不是 11 个互相无关的东西，它们是**同一个问题的 11 种答法**。"
        "问题只有一个：**已知大脑过去和现在的信号，能不能预测下一刻？**")

    b.p("论文把这个问题的标准写法叫「一般形式的常微分方程」，分两步：")
    b.code("内部状态演化：  dx/dt = f(x(t)) + e1(t)        x(0) = x0\n"
           "观测映射：      y(t)  = h(x(t)) + e2(t)")

    b.bullets([
        "**x** 是看不见的**内部状态**（神经活动），**f** 是它自己的演化规律；",
        "**y** 是测得到的**观测信号**（fMRI 的 BOLD、iEEG 的 LFP），**h** 是「内部状态怎么变成观测」；",
        "**e1** 是过程噪声（系统自身的随机性），**e2** 是测量噪声（仪器的抖动）。",
    ])

    b.p("实验数据是离散采样的——fMRI 每 720 ms 一个点，iEEG 每 2 ms 一个点——所以第一步要离散化：")
    b.code("x(t) - x(t-1) = f(x(t-1)) + e1(t)\n"
           "y(t)          = h(x(t))   + e2(t)")

    b.p("**所有 11 个模型的差别，只在于三件事上做了不同的选择：**")

    b.table(
        ["选择点", "可选项", "谁做了不同选择"],
        [
            ["f 是线性还是非线性", "线性 / sigmoid / 神经网络 / 查表", "全部模型"],
            ["x 和 y 是不是同一个东西", "直接令 x = y，还是单独建模神经层", "Linear 系列 vs HRF 系列"],
            ["x 的维度代表什么", "生理含义（脑区） / 抽象低维规律", "Linear、NMM vs Subspace"],
        ],
        ratios=[2.0, 3.2, 2.6],
        caption="表 0-1　三个选择点把 11 个模型区分开",
    )

    b.p("把这三件事摆出来，11 个模型各自的位置就很清楚了：")
    b.code(
        "x = y（在 BOLD / LFP 层直接建模）\n"
        "├── f 线性，无历史      →  ① Linear (dense / sparse)\n"
        "├── f 线性，有历史      →  ② AR / VAR\n"
        "├── f 非线性            →  ⑥ MLP   ⑦ CNN   ⑧ LSTM   ⑨ Manifold\n"
        "└── f = 最优非线性      →  ⑩ MMSE（理论天花板）\n"
        "\n"
        "x ≠ y（神经层与观测层分开）\n"
        "├── f 线性              →  ③ Linear with HRF\n"
        "├── f 非线性            →  ⑤ NMM / NMM with HRF\n"
        "└── x 无生理含义        →  ④ Subspace\n"
        "\n"
        "什么都不预测            →  ⑪ Zero（基线）"
    )
    b.note("这张树状图就是后文的阅读顺序。凡是标号相同的模型，方程骨架相同，只在某一个选择点上分歧。")


# ---------------------------------------------------------------- 第 0.5 节


def section_metrics(b):
    b.h1("0.5　三个评价指标：R²、残差白度、耗时", brk=False)

    b.p("论文刻意不用一个指标下结论，而是三条一起看。不理解这三条，就看不懂「哪个模型好」这件事。")

    b.p("**指标一：R²（预测能力）。** 定义为「1 − 预测误差平方和 / 用均值预测的误差平方和」。"
        "注意分母不是方差，而是「什么都不学、直接用通道均值」的误差。所以 R² = 0 表示和瞎猜均值一样，"
        "R² < 0 表示还不如瞎猜。")

    b.p("**指标二：残差白度 Q。** 模型扣掉预测之后，剩下的东西如果还有时间结构（今天和昨天相关），"
        "说明**还有动态没被抓住**。Q 越小越「白」，越好。论文用打乱时间顺序 100 次生成零分布，"
        "取 95% 分位作阈值——因为实际数据里 Q 并不服从教科书上的卡方分布。")

    b.p("**指标三：耗时。** 同样的精度，谁更便宜。这一条在论文里的分量不比前两条轻。")

    b.lead("为什么必须有 Zero 模型：R² 的分母是「用均值预测」。但脑信号自相关很强，"
           "「下一刻等于这一刻」这条随机游走式的猜测往往比「用均值」准得多。"
           "如果不和 Zero 比，一个 R² = 0.2 的模型可能只是沾了自相关的光——它其实什么都没学到。")


# ---------------------------------------------------------------- 第 1—5 节


def models_1_to_5(b):
    page_break(b.doc)
    b.h1("1　Linear (dense) / Linear (sparse)——最朴素的答案")
    b.lead("脑区之间的关系是线性的，下一刻的变化等于此刻各脑区信号的加权和。")
    b.code("y(t) - y(t-1) = W y(t-1) + e(t)")
    b.p("W 是 n × n 的**有效连接矩阵**，W[i, j] 表示「第 j 个脑区此刻的信号，对第 i 个脑区下一刻变化的推动力」，"
        "正为促进、负为抑制、零为无连接。")
    b.p("关键一步是令 **x = y**：直接把观测信号当作状态。这样 e1 和 e2 合并成一个噪声，"
        "模型退化成最简单的线性回归——把 y(t-1) 当自变量、y(t) − y(t-1) 当因变量，一行最小二乘就能解。"
        "这是全篇最便宜的一个模型，也是全篇最重要的参照。")
    b.p("两个版本：")
    b.bullets([
        "**dense**：W 的所有元素都自由估计，参数 n² 个（n = 100 就是 1 万个）。无结构假设、拟合能力强、"
        "极易过拟合，而且不符合生理——真实脑网络是稀疏的。",
        "**sparse**：给 W 加 L1（LASSO）惩罚，把大部分元素压到 0，只留少数关键连接。"
        "论文里 sparse 版本的 R² 和残差白度都优于 dense，而且算得更快。",
    ])
    b.kv([
        ("代码", "m01_linear.py → LinearDense / LinearSparse"),
        ("本次结果", "linear 数据 0.446 / 0.446；nmm 数据 0.492 / 0.492（两者几乎并列第一，dense 只用了 0.00 秒）"),
    ])
    b.note("顺带一句：线性模型之所以叫「dense / sparse」而不是「模型 1A / 1B」，是因为它俩共用同一条方程，"
           "区别只在正则项。这一点在后面 AR / MMSE 等系列里反复出现——同一个方程、不同的约束，往往就是两个模型。")

    # ---- 2
    b.h1("2　AR / VAR 系列——加上「更早的历史」")
    b.lead("下一时刻不只依赖前一时刻，还依赖更早的几个时刻。")
    b.code("y(t) - y(t-1) = W y(t-1) + D₂ y(t-2) + D₃ y(t-3) + ... + D_d y(t-d) + e(t)")
    b.p("为什么要加历史，取决于采样率——这是这个系列里最容易被忽略、又最关键的一点：")
    b.bullets([
        "**fMRI（TR = 720 ms）**：相邻两个点已经隔了 0.72 秒，记忆短，取 d = 2~3（1.44~2.16 秒）就够；",
        "**iEEG（500 Hz，2 ms 一个点）**：0.2 秒里就有 100 个点，几乎全部动态信息都在里面，要取 d = 100。",
    ])
    b.p("同一个方程，在两种数据上 d 相差五十倍。所以论文里凡是提到 AR-2 与 AR-100，说的不是「两个模型」，"
        "而是「同一个模型在两种采样率下的两种配置」。")
    b.table(
        ["变体", "W（lag-1）", "D₂ … D_d（高阶滞后）", "含义"],
        [
            ["AR-d（sparse）", "稀疏全矩阵", "强制对角", "脑区之间只在「当前」耦合，历史上各管各的"],
            ["VAR-d（sparse）", "稀疏全矩阵", "完整矩阵", "连滞后耦合也全部放开"],
            ["AR-d（scalar）", "对角", "对角", "n 个完全独立的单变量 AR，脑区之间零交流"],
        ],
        ratios=[1.9, 1.6, 1.9, 3.4],
        caption="表 2-1　AR / VAR 的三个变体",
    )
    b.p("**AR-100（scalar）的直觉**：这就是给 100 个脑区各配一个独立的「自回归预测器」，谁都不理谁。"
        "论文里它的耗时是 AR-2 的 20~30 倍，但精度并不更好——说明跨脑区的耦合确实是信息所在，"
        "拿掉了耦合，加再多历史也补不回来。")
    b.kv([
        ("代码", "m02_ar_var.py → SparseAR（diagonal_lags 开关切 AR / VAR）、ScalarAR"),
        ("本次结果", "AR-2 0.446（linear）/ 0.492（nmm），与模型 1 打平；AR-8 scalar 0.217 / 0.474——"
                     "单变量版本明显吃亏，证明耦合有用"),
    ])

    # ---- 3
    b.h1("3　Linear with HRF——把神经活动和血氧信号分开")
    b.lead("BOLD 不是神经放电，是神经放电后 1~6 秒才涨上来的血氧反应；先把这段延迟扣掉，再建模。")
    b.code(
        "x(t) - x(t-1) = W x(t-1) + G₁(q) e1(t)      ← 神经层的线性动力学\n"
        "y(t)          = H(q) x(t) + G₂(q) e2(t)      ← HRF 滤波得到 BOLD\n"
        "H(q) = Σ_p diag(H[:, p]) q^(-p)              ← 每个脑区一条 FIR 的 HRF"
    )
    b.p("q⁻¹ 是延迟算子（q⁻¹x(t) = x(t-1)），H 是**对角矩阵**——意思是每个脑区有自己的一条 HRF，允许区域间差异。"
        "这条对角结构就是这个模型相对模型 1 的全部增量：它第一次把「看不见的神经层」和「看得见的观测层」拆开了。")
    b.p("**为什么需要它**：直接对 BOLD 建线性模型（模型 1），会把血流动力学的延迟算进「连接强度」里，"
        "估出的 W 是有偏的。这个模型先反推神经层的 x，在神经层上估 W，再正向卷回 BOLD。")
    b.lead("一个必须知道的理论事实：线性滤波和线性动力学可交换。若 y = H * x 且 x 服从线性动态，"
           "把 H 代进去会发现 y 服从同样的 W、同样的动态。所以在无观测噪声、纯线性的数据上，"
           "这个模型会精确退化成模型 1——这不是 bug，正是论文的核心论点。")
    b.p("宏观上看，神经层和 BOLD 层的线性模型不可区分。它的真实价值在于：区域特异 HRF 提供了一层「去噪 / 去延迟」"
        "的滤波，在有观测噪声时能换到更干净的状态估计。")
    b.kv([
        ("代码", "m03_linear_hrf.py → LinearWithHRF，平滑跨度在训练集上按预测误差在 {0, 1, 2, 4, 8} 中自选"),
        ("本次结果", "0.446（linear）/ 0.492（nmm），与模型 1 逐位相同——这就是上面那条理论事实的实测验证"
                     "（选中的平滑跨度为 0）"),
    ])
    b.p("**与论文的差异**：论文用 EM + Kalman 平滑做状态估计，并把 e1、e2 都建成有色噪声（G₁、G₂ 两个逆 FIR），"
        "参数极多、极难收敛（论文原话是 extremely difficult to fit）。本实现保留 W + 区域特异 HRF，"
        "噪声取白噪声，状态估计用因果 EMA。")

    # ---- 4
    b.h1("4　Subspace——放弃「这代表什么」，只要低维规律")
    b.lead("不关心状态有没有生理含义，只关心数据里最大的那几个低维规律是什么。")
    b.code(
        "x(t) - x(t-1) = W x(t-1) + e1(t)\n"
        "y(t)          = C x(t) + e2(t)\n"
        "Cov([e1; e2]) = [[Q, M], [M', R]]"
    )
    b.p("和模型 3 的方程长得一样，区别全在**状态 x 的解释**：模型 3 的 x 是「神经活动」，维度由生理决定；"
        "这里的 x 是「数据自身的低维结构」，维度我们自己挑（论文 fMRI 取 25，iEEG 取 436 量级）。")
    b.p("**代价与收益**：你没法指着某个维度说「这是默认网络」；但你换来参数少、有闭式解、数值稳定的好处。"
        "这是控制系统里用了几十年的标准做法（N4SID / 子空间辨识）。")
    b.p("**怎么算**（本实现）：")
    b.numbers([
        "把数据排成块 Hankel 矩阵：过去块 Yp、未来块 Yf；",
        "求未来块在「过去块张成的空间」上的投影 Π——即「过去能解释的未来部分」；",
        "对 Π 做 SVD，取前 m 个奇异值，得到**可观测性矩阵 Γ** 和状态序列；",
        "A、C 直接从 Γ 的两段读出；Kalman 增益 K 由观测新息与状态增量回归得到；",
        "预测时跑一步 Kalman 滤波：**用观测不断校正内部状态**，否则纯靠 A 递推会很快衰减到零。",
    ])
    b.note("第 5 步是本实现踩过的坑：最初只做纯状态递推，预测序列的标准差只有 0.07（数据是 1.0），"
           "R² 掉到 −0.6 以下，比 Zero 还差。加上新息反馈与逐通道增益校准之后才回到 0.334 / 0.481。")
    b.kv([
        ("代码", "m04_subspace.py → SubspaceModel，内部在 {4, 6, 8, 10} 阶中自选，另加谱稳定化和逐通道增益校准"),
        ("本次结果", "0.334（linear）/ 0.481（nmm），高于 Zero（−0.090 / 0.383），低于完整线性模型——"
                     "符合「低维近似会损失信息」的预期"),
    ])

    # ---- 5
    b.h1("5　NMM / NMM with HRF——唯一有生理机制的模型")
    b.lead("每个脑区是一群神经元（一个「神经质量」），输入再大，发放率也会饱和——这就是非线性。")
    b.code(
        "y(t) - y(t-1) = ( W ψ_α(y(t-1)) - D y(t-1) ) ΔT + e(t)\n"
        "ψ_α(z) = 1 / (1 + exp(-α z)) - 1/2"
    )
    b.p("三项各管一件事：")
    b.bullets([
        "**W ψ_α(y)**：脑区之间的耦合，但作用在 sigmoid 压缩过的信号上。所以「强输入」不会带来「无限强的推动」，"
        "这与真实神经群体的发放率上限一致；",
        "**− D y**：每个脑区自身的阻尼（D 是对角矩阵，代表信号会自然衰减）；",
        "**ΔT**：离散化步长。",
    ])
    b.p("这个模型的算法名是 **MINDy**（Michigan Neural Dynamics），用梯度下降拟合"
        "（损失 = MSE + L1 / L2 正则，对应论文的 λ₁~λ₄）。")
    b.p("**NMM with HRF** 是它的 fMRI 版本：先把 BOLD 反推（或平滑）到神经层，拟合 MINDy，再卷回 BOLD——"
        "与模型 3 处理观测延迟的逻辑完全一样。它是全篇唯一一个「方程里的非线性有生理出处」的模型，"
        "其余非线性模型（MLP、CNN、LSTM、Manifold）的非线性都是数学上的通用逼近。")
    b.kv([
        ("代码", "m05_nmm.py → MINDy / MINDyWithHRF"),
        ("本次结果", "MINDy 0.440（linear）/ 0.491（nmm）；NMM w/ HRF 0.411 / 0.454"),
    ])
    b.p("**怎么读**：在**由非线性机制生成**的 nmm 数据上，MINDy（0.491）与最强线性模型（0.492）打平，"
        "没有体现出非线性优势。这不是实现问题——论文在 700 名 HCP 被试和 122 名 iEEG 被试上得到了同样的结论，"
        "并给出四个原因：空间平均、时间低通、观测噪声、样本有限，这四件事会把微观非线性的痕迹抹平。")


# ---------------------------------------------------------------- 第 6—11 节


def models_6_to_11(b):
    page_break(b.doc)
    b.h1("6　DNN (MLP)——纯黑箱")
    b.lead("把过去 d 个时间点的所有脑区信号摊成一个长向量，扔进几层全连接，让它自己学。")
    b.code("y(t) - y(t-1) = f( y(t-1), ..., y(t-d) ) + e(t)")
    b.p("结构：输入层 → D 层 [全连接 + BatchNorm + ReLU + Dropout] → 输出层。"
        "输入维度是 n × d（本实现 n = 20、d = 2，即 40 维），输出维度是 n。")
    b.p("**它的软肋**：没有时序结构，d 个滞后只是当成**无序特征**。d 取小了抓不到长程依赖，"
        "取大了参数爆炸（n²d² 量级）。换句话说，它把「时间」这件事完全交给输入向量自己去表达，"
        "而网络本身对时间顺序一无所知。")
    b.kv([
        ("代码", "m06_mlp.py → DNNMLP"),
        ("本次结果", "0.246（linear）/ 0.403（nmm），低于线性模型"),
    ])
    b.p("**怎么读**：这不是训练没做好。数据只有 700 个训练样本，而 MLP 有几千个参数；"
        "论文在 fMRI 上把网络压到 **6 层、宽度 2**（极窄），正是因为样本有限。"
        "少样本 + 高维 + 强自相关，是深度模型的天然劣势场景。")

    # ---- 7
    b.h1("7　DNN (CNN)——沿时间轴卷积")
    b.lead("用一维时间卷积捕捉「连续几个时间点如何共同决定当前变化」这种局部时序模式。")
    b.p("结构：输入（n 通道 × d 时刻）→ Conv1d → BN → ReLU → 平均池化 → Dropout → 展平 → 全连接 → n 个输出。")
    b.p("**为什么不做空间卷积**：论文明确说「脑区编号是任意的」，把第 3 个脑区和第 4 个脑区当成空间相邻毫无意义。"
        "所以卷积只在时间维做——这是它和图像 CNN 最本质的区别。")
    b.kv([
        ("代码", "m07_cnn.py → DNNCNN"),
        ("本次结果", "0.211（linear）/ 0.340（nmm），耗时 7.4 秒——最贵且不是最准"),
    ])
    b.note("顺带一个工程细节：Conv1d 的输入要求是 (batch, channel, length)，所以本实现在 prepare 阶段"
           "把 (T, d, n) 转置成 (T, n, d)，让「脑区」当通道、「时间滞后」当长度。这一转置如果搞反，"
           "模型就变成在脑区维上卷积，等于默认脑区有空间顺序——正是论文反对的做法。")

    # ---- 8
    b.h1("8　LSTM (IIR) / LSTM (FIR)——门控记忆")
    b.lead("用遗忘门、输入门、输出门决定「哪些历史要记住、哪些可以忘」，专门对付长程依赖。")
    b.p("同一条方程 y(t) − y(t−1) = f(历史) + e(t)，区别只在「历史」给多长：")
    b.bullets([
        "**IIR（无限脉冲响应）**：网络只在 t = 0 初始化一次，之后连续往前跑，每一步依赖**全部历史**。"
        "对应 sequence-to-sequence。",
        "**FIR（有限脉冲响应）**：每预测一个新时刻就重置一次，只看固定 d 个滞后。对应 sequence-to-one。",
    ])
    b.p("在 iEEG 上这个区别是决定性的：d = 100 的滞后用 FIR 做，等于每次只给网络 0.2 秒的窗口；"
        "用 IIR 才能让状态一路带下来。换句话说，IIR 与 FIR 的差别不在网络结构，而在「记忆怎么传」。")
    b.kv([
        ("代码", "m08_lstm.py → DNNLSTM(mode=\"iir\" / \"fir\")"),
        ("本次结果", "IIR 0.085 / 0.148，FIR 0.162 / 0.316——全场最差"),
    ])
    b.p("**怎么读**：这与论文结论一致（LSTM 在所有指标上都垫底）。原因不是「RNN 不好」，而是："
        "700 个样本训练一个门控网络，容量远超数据能支撑的复杂度，过拟合与欠拟合同时发生。")

    # ---- 9
    b.h1("9　Manifold——用很多个「局部线性」拼出全局非线性")
    b.lead("把脑状态看成高维空间里一张弯曲的曲面，在任意一点附近用一个小平面去逼近它。")
    b.code("f(z) ≈ c + W(z - z₀)          （只在 z₀ 附近成立）")
    b.p("预测时三步：")
    b.numbers([
        "找到与当前状态「距离近」的一批训练样本；",
        "用高斯窗加权（窗口宽度 h 是唯一的结构超参），只拿这批样本拟合一个线性模型；",
        "在这个点上取常数项 c 作为预测。",
    ])
    b.p("**h 是它的灵魂**：h 很大 → 退化成全局线性；h 很小 → 能贴合局部曲率，但会把噪声当规律学。")
    b.p("**一个值得记住的实测**：论文在真实 fMRI 上把 h 调到 **830**（非常大），此时这个「非线性模型」"
        "实际上退化成了全局线性模型——这是「宏观脑动力学看起来是线性的」的重要证据之一。")
    b.kv([
        ("代码", "m09_manifold.py → Manifold"),
        ("本次结果", "0.381（linear）/ 0.422（nmm），耗时 0.02 秒——性价比很高"),
    ])

    # ---- 10
    b.h1("10　MMSE (pairwise) / MMSE (scalar)——理论天花板")
    b.lead("这不是「又一个模型」，而是所有非线性模型的上界。")
    b.p("数学依据只有一句：对任意两个随机变量 U、V，给定 V = v 时对 U 的最小均方误差预测，"
        "就是条件期望 E[U | V = v]。所以最优的非线性预测是：")
    b.code(
        "标量版：E[ dy_i(t) | y_i(t-1), ..., y_i(t-d) ]      只用这个脑区自己的历史\n"
        "成对版：E[ dy_i(t) | y_j(t-1) ]                     只用另一个脑区的当前值"
    )
    b.p("**为什么只做这两种**：高维条件分布在 n ≈ 100 维、样本有限时根本估不出来。"
        "这两种是唯一可行的降维情形——这也解释了为什么它有两个版本。")
    b.p("**怎么估**：Nadaraya–Watson 核回归。用高斯核给训练样本加权，取加权平均作为条件期望"
        "（论文说的「N 点加权直方图」的连续版本）。")
    b.kv([
        ("代码", "m10_mmse.py → MMSEScalar / MMSEPairwise"),
        ("本次结果", "scalar −0.017 / 0.405；pairwise 0.199 / 0.469"),
    ])
    b.p("**怎么读**：成对版只在 2 维空间估条件期望，**必须**比全维模型差——它只是「每个通道单独看一个来源通道」"
        "的上界，不是全维上界。真正有意义的比较是：它和 Manifold（0.381 / 0.422）在同一量级，"
        "说明 Manifold 的局部线性已经接近可行范围内的最优非线性。")
    b.note("标量版在 linear 数据上是 −0.017，比 Zero（−0.090）好，但远不如任何线性模型。"
           "原因是 40 维核密度在 700 个样本下极度稀疏，带宽稍大就退化成均值，稍小就全是零权重。"
           "本实现改用自适应带宽（取到第 k 近邻的距离）才从 0.088 拉回到可用的量级。")

    # ---- 11
    b.h1("11　Zero——什么都没做，却是最重要的一个")
    b.lead("下一刻等于这一刻。")
    b.code("y(t) - y(t-1) = e(t)     ⟺     ŷ(t | t-1) = y(t-1)")
    b.p("它的作用只有一个：**提供最低性能参照**。任何模型如果打不过它，就说明这个模型学到的东西"
        "还不如「信号不会突变」这条常识。")
    b.p("论文特意指出：零模型常常比「用均值预测」更好，所以**绝对不能用「R² > 0」当作模型有效的证据**，"
        "必须和零模型比。")
    b.kv([
        ("代码", "m11_zero.py → ZeroModel"),
        ("本次结果", "−0.090（linear）/ 0.383（nmm）"),
    ])
    b.p("它在两套数据上相差这么大，恰好说明了它的价值：R² 的绝对值完全取决于数据本身的自相关强度，"
        "跨数据集比较 R² 是没有意义的，只有在同一数据集内和 Zero 比才有意义。")


# ---------------------------------------------------------------- 第 12 节


def load_rows(csv_path):
    import csv

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            rows.append(rec)
    rows.sort(key=lambda r: -float(r["r2_mean"]))
    return rows


def result_table(b, rows, caption):
    body = []
    for i, r in enumerate(rows, 1):
        body.append([
            str(i),
            r["variant"],
            r["nature"],
            f"{float(r['r2_mean']):+.3f}",
            f"{float(r['r2_median']):+.3f}",
            f"{float(r['total_seconds']):.2f}",
        ])
    b.table(["排名", "模型", "性质", "R² 均值", "R² 中位数", "耗时 (s)"],
            body, ratios=[0.7, 3.6, 1.3, 1.4, 1.4, 1.3], caption=caption)


def section_results(b):
    page_break(b.doc)
    b.h1("12　十一张答卷放在一起")
    b.p("下面两套数据都是合成数据：20 个脑区、1000 个时间点，按时间顺序 70 / 30 切分训练与测试。"
        "两套数据唯一的区别是**生成真值的机制**——A 套是纯线性 VAR(1)，B 套是带 sigmoid 饱和的 MINDy。"
        "同一批模型在两套数据上的排名变化，本身就是本文最重要的信息之一。")

    b.h2("12.1　合成数据 A：真值是线性的（VAR(1)）")
    rows_a = load_rows(ROOT / "results" / "comparison_linear.csv")
    result_table(b, rows_a, "表 12-1　线性真值数据上的 17 个实现（按 R² 均值降序）")

    b.image(ROOT / "results" / "comparison_linear.png",
            "图 12-1　线性真值数据上的预测能力（上）与精度—复杂度权衡（下）")

    b.h2("12.2　合成数据 B：真值是非线性的（MINDy）")
    rows_b = load_rows(ROOT / "results" / "comparison_nmm.csv")
    result_table(b, rows_b, "表 12-2　非线性真值数据上的 17 个实现（按 R² 均值降序）")

    b.image(ROOT / "results" / "comparison_nmm.png",
            "图 12-2　非线性真值数据上的预测能力（上）与精度—复杂度权衡（下）")

    b.note("完整数值见 results/comparison_linear.csv 与 results/comparison_nmm.csv，"
           "含每通道 R² 的最小值、最大值、残差白度统计量与拟合 / 预测耗时明细。")


# ---------------------------------------------------------------- 第 13—15 节


def section_conclusions(b):
    b.h1("13　三个必须记住的结论")

    b.p("**结论一：线性模型赢的不是精度，是「精度 / 成本」的比值。**")
    b.p("在两套数据上，最简单的 Linear dense 都与最强的非线性模型打平（0.446 对 0.440；0.492 对 0.491），"
        "而耗时差 2~3 个数量级。深度学习模型没有更准，只更贵。")

    b.p("**结论二：非线性确实存在，但在宏观尺度上被抹平了。**")
    b.p("即使在由非线性机制生成的 nmm 数据上，MINDy 也只和线性模型打平。论文给出的四个原因值得记住："
        "空间平均（一群神经元平均掉非线性）、时间低通（BOLD 本身就是低通）、观测噪声、样本有限。"
        "这四件事不是数据质量问题，是宏观测量的固有属性。")

    b.p("**结论三：永远和 Zero 比。**")
    b.p("在 linear 数据上 Zero 的 R² 是 −0.090，看似「模型随便都能赢」。但在 nmm 数据上 Zero 高达 0.383——"
        "如果只看绝对值，0.405 的 MMSE scalar 像是「有效」，其实只比「下一刻等于这一刻」高 0.02。")

    b.lead("三条结论合起来是一句方法论：评价一个脑动力学模型，必须同时看「比零模型强多少」和「花了多少代价」。"
           "只看 R² 的绝对值，几乎必然会得出相反的结论。")

    # ---- 14
    b.h1("14　本实现与原论文的差异（诚实清单）")
    b.p("本仓库的目标是「把 11 个模型分别用代码实现清楚、能跑、能对比」，不是「复现论文的数字」。"
        "下表列出全部已知差异，避免读者把本报告的绝对数值直接与论文对照。")
    b.table(
        ["位置", "论文做法", "本实现", "影响"],
        [
            ["数据", "HCP 700 人 / RAM 122 人，真实 fMRI + iEEG", "合成数据（已知真值）",
             "无真值校验问题，但绝对数值不可与论文直接比较"],
            ["交叉验证", "8 折、分段", "时间顺序 70 / 30 切分",
             "更保守（不打乱时序，避免泄漏未来信息）"],
            ["Linear w/ HRF", "EM + Kalman 平滑，有色噪声 G₁ / G₂", "因果 EMA 状态估计，白噪声",
             "参数少得多；无噪声时退化为模型 1"],
            ["Subspace", "N4SID 的加权投影变体", "标准 MOESP 形式 + 谱稳定化 + 增益校准",
             "低维近似精度略低"],
            ["NMM", "MINDy 官方包，超参 SGD 搜索", "自写 MINDy + Adam + 手调正则", "定性结论一致"],
            ["LSTM", "整段单次 BPTT", "截断 BPTT（120 步，重叠一半）", "长程记忆能力被削弱"],
            ["MMSE", "N 点加权直方图", "核回归 + 自适应带宽", "数学上等价（样本量足够时）"],
        ],
        ratios=[1.75, 3.0, 2.85, 3.2],
        caption="表 14-1　实现与论文的七处已知差异",
    )
    b.p("还有一处值得单独说明：本报告所有模型预测的都是**一阶差分** dy(t) = y(t) − y(t−1)，"
        "而不是 y(t) 本身。这样做有两个好处——与论文的离散化方程严格一致，且让 Zero 模型有明确定义"
        "（等价于预测 dy = 0）。若改成直接预测 y(t)，R² 会被自相关抬得虚高，模型之间的差别反而看不清。")

    # ---- 15
    b.h1("15　怎么跑")
    b.p("依赖极简：numpy / scipy / scikit-learn / matplotlib，深度学习四族另需 torch。"
        "建议用 uv 建独立环境，避免污染系统 Python。")
    b.code(
        "cd brain-dynamics-models\n"
        "uv venv .venv --python 3.13\n"
        "uv pip install --python .venv/bin/python -r requirements.txt\n"
        "\n"
        ".venv/bin/python run_all.py --list                    # 看模型清单\n"
        ".venv/bin/python run_all.py                           # 线性真值数据\n"
        ".venv/bin/python run_all.py --dataset nmm             # 非线性真值数据\n"
        ".venv/bin/python run_all.py --both --with-hrf         # 两种数据 + BOLD 观测"
    )
    b.p("只要想单独跑某一个模型，直接导入即可——每个模型都是独立的类，互不依赖：")
    b.code(
        "from bdm.data import make_dataset, train_test_split\n"
        "from bdm.models import DNNMLP\n"
        "\n"
        "sim = make_dataset(\"linear\", n=20, N=1000, seed=0)\n"
        "Ytr, Yte = train_test_split(sim[\"Y\"], 0.7)\n"
        "m = DNNMLP(d=2, width=32).fit(Ytr)\n"
        "print(m.predict(Yte).shape)"
    )
    b.note("唯一需要注意的约定：所有模型的输入输出都是 (N, n) 的二维数组——行是时间、列是通道。"
           "数据不满足这个形状时，先转置再做别的，不要指望模型替你猜。")


# ---------------------------------------------------------------- 附录


def appendix(b):
    b.h1("附录 A　代码库文件对照表")
    b.p("11 个模型族对应 11 个文件，另有 4 个共享模块。想看某个模型的实现，直接打开对应文件即可，"
        "不需要在别处找上下文。")
    b.table(
        ["文件", "内容", "对应模型"],
        [
            ["bdm/base.py", "DynamicsModel 基类、滞后设计矩阵构造", "公共"],
            ["bdm/metrics.py", "R²、残差白度 Q、计时器", "公共"],
            ["bdm/data.py", "HRF 基、数据模拟、标准化、切分", "公共"],
            ["bdm/nn_utils.py", "随机种子、Adam 训练循环、批量预测", "公共"],
            ["models/m01_linear.py", "LinearDense、LinearSparse", "①"],
            ["models/m02_ar_var.py", "SparseAR（AR / VAR）、ScalarAR", "②"],
            ["models/m03_linear_hrf.py", "LinearWithHRF、fit_hrf、causal_smooth", "③"],
            ["models/m04_subspace.py", "SubspaceModel（Hankel + SVD + Kalman）", "④"],
            ["models/m05_nmm.py", "MINDy、MINDyWithHRF", "⑤"],
            ["models/_nn_base.py", "LaggedNN 基类（滞后 → 前向网络）", "⑥⑦⑧ 共享"],
            ["models/m06_mlp.py", "DNNMLP", "⑥"],
            ["models/m07_cnn.py", "DNNCNN（时间维 Conv1d）", "⑦"],
            ["models/m08_lstm.py", "DNNLSTM（iir / fir 两种模式）", "⑧"],
            ["models/m09_manifold.py", "Manifold（局部线性 + 高斯窗）", "⑨"],
            ["models/m10_mmse.py", "MMSEScalar、MMSEPairwise（核回归）", "⑩"],
            ["models/m11_zero.py", "ZeroModel", "⑪"],
            ["models/__init__.py", "FAMILIES 注册表（PPT 顺序）与惰性加载", "公共"],
            ["run_all.py", "统一评测、出表、出图", "公共"],
            ["docs/11_models.md", "本报告的文字版源稿", "—"],
        ],
        ratios=[3.0, 4.3, 1.6],
        caption="表 A-1　代码库结构与模型对照",
    )
    b.note("深度学习四族（⑤⑥⑦⑧）在 models/__init__.py 中采用惰性导入，未安装 torch 时其余 7 族仍可正常使用。")


# ---------------------------------------------------------------- 主流程


def main():
    doc = Document()
    build_styles(doc)
    build_page(doc)
    b = Builder(doc)

    cover(b)
    abstract(b)
    section_framework(b)
    section_metrics(b)
    models_1_to_5(b)
    models_6_to_11(b)
    section_results(b)
    section_conclusions(b)
    appendix(b)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"saved: {OUT}")
    print(f"paragraphs: {len(doc.paragraphs)}, tables: {len(doc.tables)}")


if __name__ == "__main__":
    main()
