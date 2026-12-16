"""把生成的 DOCX 按真实排版参数渲染成 HTML，用于视觉校验（不参与交付）。

规则保持简单：
- 字号、粗体、颜色、中文字体直接取自 w:rPr；
- 段落间距 / 缩进取自 w:pPr；
- 底纹、左边框、表格列宽按实际值还原；
- 遇到 w:br type="page" 就开新的一页，页高固定 29.7cm，超出部分不裁剪（便于肉眼发现溢出）。

用法：
    .venv/bin/python tools/docx_preview.py docs/xx.docx out.html
"""

from __future__ import annotations

import base64
import sys
import zipfile
from pathlib import Path

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

FONT_MAP = {
    "宋体": "'Songti SC', 'STSong', serif",
    "黑体": "'Heiti SC', 'STHeiti', sans-serif",
    "Consolas": "Consolas, Menlo, monospace",
    "Times New Roman": "'Times New Roman', serif",
}


def val(el, tag, default=None):
    if el is None:
        return default
    child = el.find(W + tag)
    if child is None:
        return default
    return child.get(W + "val", default)


def twips_to_pt(v):
    try:
        return float(v) / 20.0
    except (TypeError, ValueError):
        return None


def sz(el):
    """w:sz 单位是半磅。"""
    v = val(el, "sz")
    if v is None:
        return None
    return float(v) / 2.0


def run_style(run, rpr):
    """从 run 的 rPr 里取样式，缺省从段落样式继承。"""
    size = sz(rpr)
    bold = rpr is not None and rpr.find(W + "b") is not None
    color = "1A1A1A"
    font = None
    if rpr is not None:
        c = rpr.find(W + "color")
        if c is not None:
            color = "#" + c.get(W + "val", "1A1A1A")
        rf = rpr.find(W + "rFonts")
        if rf is not None:
            font = rf.get(W + "eastAsia")
    segs = []
    for node in run:
        tag = node.tag.split("}")[-1]
        if tag == "t":
            segs.append(("t", node.text or ""))
        elif tag == "br" and node.get(W + "type") != "page":
            segs.append(("br", ""))
    return segs, size, bold, color, font


STYLE_DEFAULT = {
    "Normal": (10.5, "宋体", False, "#1A1A1A"),
    "Heading 1": (17, "黑体", False, "#1F3864"),
    "Heading 2": (13.5, "黑体", False, "#2F5496"),
    "Heading 3": (11.5, "黑体", False, "#2F5496"),
    "List Bullet": (10.5, "宋体", False, "#1A1A1A"),
    "List Number": (10.5, "宋体", False, "#1A1A1A"),
}


def para_html(p, images, rels):
    ppr = p.find(W + "pPr")
    pstyle = val(ppr, "pStyle", "Normal") or "Normal"
    base_size, base_cn, base_bold, base_color = STYLE_DEFAULT.get(
        pstyle, STYLE_DEFAULT["Normal"])

    # 段落级属性
    align = val(ppr, "jc", "left") if ppr is not None else "left"
    align = {"both": "justify", "center": "center", "right": "right"}.get(align, "left")
    ind = ppr.find(W + "ind") if ppr is not None else None
    left = twips_to_pt(ind.get(W + "left")) if ind is not None else None
    first = twips_to_pt(ind.get(W + "firstLine")) if ind is not None else None
    hanging = twips_to_pt(ind.get(W + "hanging")) if ind is not None else None
    if hanging:
        first = -hanging
    sp = ppr.find(W + "spacing") if ppr is not None else None
    before = twips_to_pt(sp.get(W + "before")) if sp is not None else None
    after = twips_to_pt(sp.get(W + "after")) if sp is not None else None
    line = sp.get(W + "line") if sp is not None else None
    line_rule = sp.get(W + "lineRule") if sp is not None else None

    shd = ppr.find(W + "shd") if ppr is not None else None
    bg = "#" + shd.get(W + "fill") if shd is not None else None

    bdr = ppr.find(W + "pBdr") if ppr is not None else None
    bars = {}
    if bdr is not None:
        for side in ("left", "top", "bottom"):
            el = bdr.find(W + side)
            if el is not None:
                szv = float(el.get(W + "sz", "4")) / 8.0
                bars[side] = f"{szv}pt solid #{el.get(W + 'color', '000000')}"

    css = [
        f"text-align:{align}",
        f"margin:{(before or 0)}pt 0 {(after or 0)}pt 0",
    ]
    if left:
        css.append(f"margin-left:{left}pt")
    if first:
        css.append(f"text-indent:{first}pt")
    if line and line_rule == "auto":
        css.append(f"line-height:{float(line) / 240.0:.3f}")
    if bg:
        css.append(f"background:{bg}")
    for side, rule in bars.items():
        css.append(f"border-{side}:{rule}")
    if bars.get("left"):
        css.append("padding-left:5pt")

    # 行内内容
    parts = []
    for run in p.findall(W + "r"):
        segs, size, bold, color, font = run_style(run, run.find(W + "rPr"))
        fam = FONT_MAP.get(font or base_cn, FONT_MAP[base_cn])
        style = (f"font-size:{size or base_size}pt;color:{color};"
                 f"font-family:{fam};")
        if bold or base_bold:
            style += "font-weight:700;"
        for kind, text in segs:
            if kind == "br":
                parts.append("<br>")
            elif text:
                esc = (text.replace("&", "&amp;").replace("<", "&lt;")
                       .replace(">", "&gt;"))
                parts.append(f'<span style="{style}">{esc}</span>')
        # 图片
        for blip in run.iter(
                "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"):
            rid = blip.get(R + "embed")
            target = rels.get(rid)
            if target and target in images:
                parts.append(
                    f'<img src="data:image/png;base64,'
                    f'{base64.b64encode(images[target]).decode()}" style="width:14.6cm">')

    if not parts:
        return f'<p style="{";".join(css)}">&nbsp;</p>'
    return f'<p style="{";".join(css)}">{"".join(parts)}</p>'


def table_html(tbl):
    rows = []
    for tr in tbl.findall(W + "tr"):
        cells = []
        for tc in tr.findall(W + "tc"):
            tcpr = tc.find(W + "tcPr")
            w = None
            if tcpr is not None:
                tcw = tcpr.find(W + "tcW")
                if tcw is not None:
                    w = float(tcw.get(W + "w", "0")) / 567.0  # twips -> cm
            shd = tcpr.find(W + "shd") if tcpr is not None else None
            bg = f"#{shd.get(W + 'fill')}" if shd is not None else "transparent"
            inner = "".join(para_html(p, {}, {}) for p in tc.findall(W + "p"))
            style = f"border:0.5pt solid #7f7f7f;padding:2pt 3pt;background:{bg};"
            if w:
                style += f"width:{w:.2f}cm;"
            cells.append(f'<td style="{style}">{inner}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return ('<table style="border-collapse:collapse;width:15.6cm;margin:2pt 0 10pt;">'
            + "".join(rows) + "</table>")


def render(docx_path, out_path):
    z = zipfile.ZipFile(docx_path)
    root = etree.fromstring(z.read("word/document.xml"))
    rels = {}
    images = {}
    try:
        rel_root = etree.fromstring(z.read("word/_rels/document.xml.rels"))
        for rel in rel_root:
            rid = rel.get("Id")
            tgt = rel.get("Target")
            rels[rid] = tgt
            if "media/" in tgt:
                try:
                    images[tgt] = z.read("word/" + tgt.replace("\\", "/"))
                except KeyError:
                    pass
    except KeyError:
        pass

    body = root.find(W + "body")
    pages, cur = [], []
    for child in body:
        if child.tag == W + "p":
            cur.append(para_html(child, images, rels))
            brs = child.findall(".//" + W + "br")
            if any(b.get(W + "type") == "page" for b in brs):
                pages.append(cur)
                cur = []
        elif child.tag == W + "tbl":
            cur.append(table_html(child))
    if cur:
        pages.append(cur)

    # 表格内嵌图片（本报告无）——忽略
    blocks = []
    for i, page in enumerate(pages, 1):
        marker = (f'<div style="position:relative;border-top:1px dashed #b0b8c8;'
                  f'margin:0 0 0;color:#8a93a6;font:8pt sans-serif;'
                  f'padding-top:2px">第 {i} 页起</div>')
        if i > 1:
            blocks.append(marker)
        blocks.append("<div>" + "".join(page) + "</div>")

    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
 body {{ margin:0; background:#e9ecf1; }}
 .sheet {{ width:21cm; margin:0 auto; background:#fff;
           padding:2.54cm 2.7cm 2.4cm 2.7cm; box-sizing:border-box; }}
 p {{ margin:0; }}
</style></head><body><div class="sheet">{"".join(blocks)}</div></body></html>"""
    Path(out_path).write_text(html, encoding="utf-8")
    print(f"{out_path}  pages~{len(pages)}")


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
