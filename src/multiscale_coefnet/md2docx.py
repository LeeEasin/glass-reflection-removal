# -*- coding: utf-8 -*-
"""把 markdown 速览转成 docx（标题/表格/列表/代码块/粗体）"""
import re
import os
import sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

SRC = sys.argv[1] if len(sys.argv) > 1 else \
    r"D:\数字图像处理大作业\反射去除\文献中文翻译\必读文献中文速览.md"
DST = sys.argv[2] if len(sys.argv) > 2 else \
    r"D:\数字图像处理大作业\反射去除\文献中文翻译\必读文献中文速览.docx"


def cn(run, name="宋体", size=10.5, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_inline(p, text, size=10.5):
    """处理 **粗体** 与 `行内公式/文件名`（去掉反引号）"""
    parts = re.split(r"(\*\*.+?\*\*|`[^`]+`)", text)
    for seg in parts:
        if not seg:
            continue
        if seg.startswith("**") and seg.endswith("**"):
            r = p.add_run(seg[2:-2])
            cn(r, "宋体", size, True)
        elif seg.startswith("`") and seg.endswith("`"):
            inner = seg[1:-1]
            r = p.add_run(inner)
            is_math = any(ch in inner for ch in "=Σ⊗∈ₖαβδσ")
            cn(r, "Times New Roman" if is_math else "宋体", size)
        else:
            r = p.add_run(seg)
            cn(r, "宋体", size)


def main():
    lines = open(SRC, encoding="utf-8").read().split("\n")
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "宋体"
    st.font.size = Pt(10.5)
    st._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        # 表格
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                ncol = max(len(r) for r in rows)
                t = doc.add_table(rows=0, cols=ncol)
                t.style = "Table Grid"
                for ri, row in enumerate(rows):
                    cells = t.add_row().cells
                    for ci in range(ncol):
                        val = row[ci] if ci < len(row) else ""
                        cells[ci].text = ""
                        p = cells[ci].paragraphs[0]
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        r = p.add_run(val)
                        cn(r, "宋体", 9.5, ri == 0)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue
        # 代码块 / 公式块
        if ln.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            txt = "\n".join(buf)
            # 短块且含数学符号 → 按公式排版（居中、Times New Roman）
            is_formula = len(buf) <= 4 and any(ch in txt for ch in "=Σ⊗∈ₖαβδσ")
            p = doc.add_paragraph()
            if is_formula:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(8)
                r = p.add_run(txt)
                cn(r, "Times New Roman", 11.5)
            else:
                p.paragraph_format.left_indent = Cm(0.6)
                r = p.add_run(txt)
                cn(r, "Consolas", 9)
            continue
        # 标题
        if ln.startswith("### "):
            p = doc.add_paragraph()
            r = p.add_run(ln[4:])
            cn(r, "黑体", 11.5, True)
            p.paragraph_format.space_before = Pt(8)
            i += 1
            continue
        if ln.startswith("## "):
            p = doc.add_paragraph()
            r = p.add_run(ln[3:])
            cn(r, "黑体", 13, True)
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(6)
            i += 1
            continue
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(ln[2:])
            cn(r, "黑体", 18, True)
            p.paragraph_format.space_after = Pt(14)
            i += 1
            continue
        # 引用
        if ln.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            # 引用块里不支持行内格式，去掉 markdown 的 ** 标记，避免 docx 里出现星号
            r = p.add_run(ln[2:].replace("**", ""))
            r.italic = True
            cn(r, "宋体", 9.5, color=RGBColor(0x55, 0x55, 0x55))
            i += 1
            continue
        # 列表
        if ln.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, ln[2:])
            i += 1
            continue
        m = re.match(r"^(\d+)\.\s+(.*)$", ln)
        if m:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.space_after = Pt(2)
            add_inline(p, m.group(2))
            i += 1
            continue
        # 分隔线
        if ln.strip() == "---":
            i += 1
            continue
        # 正文
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(21)
        p.paragraph_format.space_after = Pt(6)
        add_inline(p, ln)
        i += 1

    doc.save(DST)
    print("saved", DST, "%.0f KB" % (os.path.getsize(DST) / 1024))


if __name__ == "__main__":
    main()
