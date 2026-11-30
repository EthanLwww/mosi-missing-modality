"""Build the formal course report using the Codex bundled python-docx runtime."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE as RT


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/mvp/PJ_REPORT.md"
TARGET = SOURCE.with_suffix(".docx")


def font(run, *, size=None, bold=None, color="000000", face=None):
    run.font.name = face or "Times New Roman"
    run.font.color.rgb = RGBColor.from_string(color)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    props = run._element.get_or_add_rPr()
    fonts = props.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        props.insert(0, fonts)
    for field, value in (("ascii", face or "Times New Roman"), ("hAnsi", face or "Times New Roman"), ("eastAsia", "SimHei" if bold else "SimSun")):
        fonts.set(qn("w:" + field), value)
    return run


def inline(paragraph, text):
    expression = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")
    for token in expression.split(text):
        if not token:
            continue
        if token.startswith("**"):
            font(paragraph.add_run(token[2:-2]), bold=True)
        elif token.startswith("`"):
            font(paragraph.add_run(token[1:-1]), face="Consolas", size=10)
        elif match := re.fullmatch(r"\[([^\]]+)\]\(([^)]+)\)", token):
            label, target = match.groups()
            if target.startswith(("https://", "http://")):
                link = OxmlElement("w:hyperlink")
                link.set(qn("r:id"), paragraph.part.relate_to(target, RT.HYPERLINK, is_external=True))
                run = OxmlElement("w:r")
                props = OxmlElement("w:rPr")
                color = OxmlElement("w:color"); color.set(qn("w:val"), "000000"); props.append(color)
                underline = OxmlElement("w:u"); underline.set(qn("w:val"), "single"); props.append(underline)
                run.append(props)
                text_node = OxmlElement("w:t"); text_node.text = label; run.append(text_node)
                link.append(run); paragraph._p.append(link)
            else:
                font(paragraph.add_run(label))
        else:
            font(paragraph.add_run(token))


def setup(document):
    # The bundled template contains a blue Title border. Clear paragraph borders
    # rather than inheriting a decorative rule into the academic report.
    for border in list(document.styles.element.xpath(".//w:pBdr")):
        border.getparent().remove(border)
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(.78)
    section.left_margin = section.right_margin = Inches(.85)
    section.footer_distance = Inches(.35)
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"; normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0,0,0)
    normal.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "SimSun")
    language=OxmlElement("w:lang")
    language.set(qn("w:val"),"zh-CN"); language.set(qn("w:eastAsia"),"zh-CN")
    normal.element.get_or_add_rPr().append(language)
    kinsoku=OxmlElement("w:kinsoku"); kinsoku.set(qn("w:val"),"1")
    normal.element.get_or_add_pPr().append(kinsoku)
    break_rules=OxmlElement("w:doNotUseEastAsianBreakRules"); break_rules.set(qn("w:val"),"0")
    document.settings.element.append(break_rules)
    normal.paragraph_format.line_spacing = 1.25
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.widow_control = True
    for style_name, size in (("Title", 21), ("Subtitle", 12), ("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)):
        style = document.styles[style_name]
        style.font.name = "Arial"; style.font.size = Pt(size); style.font.color.rgb = RGBColor(0,0,0)
        style.font.bold = style_name != "Subtitle"
        style.font.italic = False
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "SimHei")
        style.paragraph_format.space_before = Pt(12 if "Heading" in style_name else 0)
        style.paragraph_format.space_after = Pt(6)
        if "Heading" in style_name:
            style.paragraph_format.keep_with_next = True
    cap = document.styles["Caption"]
    cap.font.name = "Times New Roman"; cap.font.size = Pt(10); cap.font.color.rgb = RGBColor(0,0,0)
    cap.font.bold = False
    cap.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "SimSun")
    cap.paragraph_format.space_after = Pt(7)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE"); footer._p.append(field)
    document.core_properties.title = "模态缺失下的多模态情感分析项目报告"
    document.core_properties.subject = "机器学习课程项目6"
    document.core_properties.author = ""


def math_run(text):
    node = OxmlElement("m:r")
    element = OxmlElement("m:t"); element.text = text; node.append(element)
    return node


def math_sub(base, sub):
    node = OxmlElement("m:sSub")
    e = OxmlElement("m:e"); e.append(math_run(base)); node.append(e)
    s = OxmlElement("m:sub"); s.append(math_run(sub)); node.append(s)
    return node


def math_frac(numerator, denominator):
    node = OxmlElement("m:f")
    num = OxmlElement("m:num")
    for child in numerator: num.append(child)
    den = OxmlElement("m:den")
    for child in denominator: den.append(child)
    node.append(num); node.append(den)
    return node


def add_equation(document, name):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(8)
    math = OxmlElement("m:oMath")
    math.append(math_run("MAE = " if name=="mae" else "r = "))
    if name=="mae":
        math.append(math_frac([math_run("1")],[math_run("N")]))
        math.append(math_run(" "))
        sigma = OxmlElement("m:nary")
        props = OxmlElement("m:naryPr")
        char = OxmlElement("m:chr"); char.set(qn("m:val"),"∑"); props.append(char)
        limits = OxmlElement("m:limLoc"); limits.set(qn("m:val"),"subSup"); props.append(limits)
        sigma.append(props)
        sub = OxmlElement("m:sub"); sub.append(math_run("i=1")); sigma.append(sub)
        sup = OxmlElement("m:sup"); sup.append(math_run("N")); sigma.append(sup)
        body = OxmlElement("m:e")
        for child in [math_run("|"),math_sub("ŷ","i"),math_run(" − "),math_sub("y","i"),math_run("|")]: body.append(child)
        sigma.append(body); math.append(sigma)
    else:
        math.append(math_frac([math_run("cov(y, ŷ)")],[math_run("std(y) × std(ŷ)")]))
    paragraph._p.append(math)


def make_table(document, lines):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r":?-+:?", cell.replace(" ","")) for cell in row)]
    ncols = len(rows[0])
    table = document.add_table(rows=0, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    width = 6.8
    if ncols == 2:
        widths = [1.6, 5.2]
    elif ncols == 3:
        widths = [1.8, 2.0, 3.0]
    elif ncols == 4:
        widths = [2.3, 1.5, 1.5, 1.5]
    elif ncols == 5:
        widths = [2.15, 1.2, 1.2, 1.15, 1.1]
    elif ncols == 6:
        widths = [1.8, 1, 1, 1, 1, 1]
    else:
        widths = [width/ncols] * ncols
    if rows[0]==["条件","片段 ID","标签","预测","绝对误差"]:
        widths=[1.5,2.3,1,1,1]
    if rows[0]==["序号","姓名","学号","实际贡献"]:
        widths=[.5,1.1,1.3,3.9]
    for col, w in zip(table.columns, widths):
        col.width = Inches(w)
    props = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = OxmlElement("w:"+edge)
        for attr, value in (("val","single"),("sz","4"),("color","D9D9D9")):
            border.set(qn("w:"+attr),value)
        borders.append(border)
    props.append(borders)
    for r_index, values in enumerate(rows):
        row = table.add_row()
        trpr = row._tr.get_or_add_trPr()
        no_split = OxmlElement("w:cantSplit"); trpr.append(no_split)
        if r_index == 0:
            header = OxmlElement("w:tblHeader"); trpr.append(header)
        for c_index, cell in enumerate(row.cells):
            cell.width = Inches(widths[c_index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for edge in ("top","left","bottom","right"):
                element = OxmlElement("w:"+edge); element.set(qn("w:w"),"85" if edge in {"top","bottom"} else "95"); element.set(qn("w:type"),"dxa"); margins.append(element)
            tcpr.append(margins)
            shading = OxmlElement("w:shd"); shading.set(qn("w:fill"),"E6EDF3" if r_index==0 else "FFFFFF"); tcpr.append(shading)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after=Pt(0)
            p.paragraph_format.line_spacing=1.15
            if r_index==0 or (rows[0][0]=="序号" and r_index<len(rows)-1):
                p.paragraph_format.keep_with_next=True
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_index==0 else WD_ALIGN_PARAGRAPH.CENTER
            inline(p,values[c_index] if c_index<len(values) else "")
            for run in p.runs:
                font(run,size=10.0,bold=(r_index==0))
    document.add_paragraph().paragraph_format.space_after=Pt(0)


def build():
    document = Document()
    setup(document)
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    i=0; in_code=False
    while i < len(lines):
        line=lines[i].strip()
        if not line:
            i+=1; continue
        if line.startswith("```"):
            in_code=not in_code; i+=1; continue
        if in_code:
            p=document.add_paragraph()
            p.paragraph_format.line_spacing=1.05
            p.paragraph_format.space_after=Pt(2)
            font(p.add_run(lines[i]),size=9,face="Consolas")
            i+=1; continue
        if line.startswith("|"):
            table_lines=[]
            while i<len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i]); i+=1
            make_table(document,table_lines); continue
        if image:=re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)",line):
            p=document.add_paragraph()
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next=True
            picture=p.add_run().add_picture(str(SOURCE.parent/image.group(2)),width=Inches(6.7))
            picture._inline.docPr.set("descr",image.group(1))
            i+=1; continue
        if heading:=re.match(r"^(#{1,4})\s+(.+)$",line):
            depth=len(heading.group(1))
            p=document.add_paragraph(style="Title" if depth==1 else f"Heading {depth-1}")
            inline(p,heading.group(2))
            if heading.group(2).startswith("附录 A"):
                p.paragraph_format.page_break_before=True
            if depth==1:
                for r in p.runs: font(r,size=21,bold=True)
            i+=1; continue
        if line.startswith("MAE ="):
            add_equation(document,"mae"); i+=1; continue
        if line.startswith("r ="):
            add_equation(document,"pearson"); i+=1; continue
        if line.startswith("> "):
            line=line[2:]
        style=None
        if re.match(r"^[-*]\s+",line):
            style="List Bullet"; line=re.sub(r"^[-*]\s+","",line)
        elif re.match(r"^\d+\.\s+",line):
            style="List Number"; line=re.sub(r"^\d+\.\s+","",line)
        if line=="基于 CMU-MOSI 的对照实验":
            style="Subtitle"
        p=document.add_paragraph(style=style)
        inline(p,line)
        if re.match(r"^图\s*\d+",line):
            p.style=document.styles["Caption"]
            p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        elif re.match(r"^表\s*\d+",line):
            p.style=document.styles["Caption"]
            p.paragraph_format.keep_with_next=True
        elif not style and not line.startswith(("[", "关键词", "课程", "报告日期")):
            p.paragraph_format.first_line_indent=Pt(22)
        i+=1
    document.save(TARGET)
    print(f"Built {TARGET.name}: {len(document.paragraphs)} paragraphs, {len(document.tables)} tables")


if __name__ == "__main__":
    build()
