"""Export saved, single- or multi-step analysis reports without rerunning analyses."""
from base64 import b64decode, b64encode
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from html.parser import HTMLParser
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import quote


REPORT_FORMATS = {
    ".html": "网页报告 (*.html)",
    ".pdf": "PDF 文档 (*.pdf)",
    ".docx": "Word 文档 (*.docx)",
    ".doc": "Word 97–2003 文档 (*.doc)",
    ".md": "Markdown (*.md)",
    ".txt": "纯文本 (*.txt)",
}
FONT = "Microsoft YaHei"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
DOC_MAGIC = bytes.fromhex("D0CF11E0A1B11AE1")


@dataclass(frozen=True)
class Text:
    tag: str
    value: str


@dataclass(frozen=True)
class Table:
    rows: list[list[str]]


@dataclass(frozen=True)
class Figure:
    caption: str
    png: bytes

    def print_size(self, max_width, max_height):
        width = int.from_bytes(self.png[16:20], "big")
        height = int.from_bytes(self.png[20:24], "big")
        scale = min(max_width / width, max_height / height)
        return int(width * scale), int(height * scale)


class ReportParser(HTMLParser):
    """Read the HTML saved by both the current and earlier versions of the workbench."""

    TEXT_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre"}

    def __init__(self):
        super().__init__()
        self.blocks = []
        self.ignored = None
        self.block = None
        self.rows = self.row = self.cell = None
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if self.ignored:
            return
        if tag in {"title", "style", "script"}:
            self.ignored = tag
        elif tag == "table":
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.row = []
        elif tag in {"th", "td"} and self.row is not None:
            self.cell = []
        elif tag in self.TEXT_TAGS and self.rows is None:
            self.block, self.parts = tag, []
        elif tag == "br":
            self.handle_data("\n")
        elif tag == "img":
            options = dict(attrs)
            source = options.get("src") or ""
            prefix = "data:image/png;base64,"
            if source.startswith(prefix):
                png = b64decode(source[len(prefix):], validate=True)
                if len(png) >= 24 and png.startswith(PNG_MAGIC) and all(
                    int.from_bytes(png[offset:offset+4], "big") for offset in (16, 20)
                ):
                    self.blocks.append(Figure(options.get("alt") or "分析图表", png))

    def handle_endtag(self, tag):
        if self.ignored:
            if tag == self.ignored:
                self.ignored = None
        elif tag in {"td", "th"} and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.rows is not None:
            if self.rows:
                self.blocks.append(Table(self.rows))
            self.rows = None
        elif tag == self.block:
            value = "".join(self.parts).strip()
            if value:
                self.blocks.append(Text(tag, value))
            self.block, self.parts = None, []

    def handle_data(self, data):
        if self.ignored:
            return
        data = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "\ufffd", data)
        if self.cell is not None:
            self.cell.append(data)
        elif self.block:
            self.parts.append(data)


def report_target(filename, selected_filter):
    target = Path(filename)
    typed = target.suffix.lower()
    extension = next((suffix for suffix, label in REPORT_FORMATS.items() if label == selected_filter),
                     typed if typed in REPORT_FORMATS else ".html")
    if typed in REPORT_FORMATS:
        return target if typed == extension else target.with_suffix(extension)
    return target.with_name(target.name + extension)


def paged_table(table, width=6):
    """Fit large tables into print columns, retaining their row label in each part."""
    columns = max(map(len, table.rows))
    if columns <= width:
        yield [row + [""] * (columns - len(row)) for row in table.rows]
        return
    heading = table.rows[0]
    keys = 2 if len(heading) > 1 and heading[1] in {"分组", "组别", "月份", "水平", "比较组"} else 1
    keys = min(keys, width - 1)
    for first in range(keys, columns, width - keys):
        indices = [*range(keys), *range(first, min(first + width - keys, columns))]
        yield [[row[index] if index < len(row) else "" for index in indices] for row in table.rows]


def markdown_text(value):
    return re.sub(r"([\\`*_[\]|#])", r"\\\1", escape(" ".join(value.split()), quote=False))


def write_text(blocks, path, assets_name=None, assets_path=None):
    markdown = path.suffix == ".md"
    content, number = [], 0
    for block in blocks:
        if isinstance(block, Text):
            value = markdown_text(block.value) if markdown else block.value
            if block.tag == "li":
                value = "- " + value
            elif markdown and block.tag.startswith("h"):
                value = "#" * int(block.tag[1]) + " " + value
            content.append(value)
        elif isinstance(block, Table):
            if markdown:
                rows = [[markdown_text(cell) for cell in row] for row in block.rows]
                rows.insert(1, ["---"] * len(rows[0]))
                content.append("\n".join("| " + " | ".join(row) + " |" for row in rows))
            else:
                content.append("\n".join("\t".join(row) for row in block.rows))
        else:
            number += 1
            if markdown:
                image = f"figure-{number:03d}.png"
                (assets_path / image).write_bytes(block.png)
                content.append(f"![{markdown_text(block.caption)}]({quote(assets_name)}/{image})")
            else:
                content.append(f"[图 {number}　{block.caption}]")
    path.write_text("\n\n".join(content) + "\n", encoding="utf-8" if markdown else "utf-8-sig")


@lru_cache(maxsize=1)
def pdf_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont, TTFError

    directory = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Fonts"
    for regular, bold in (("msyh.ttc", "msyhbd.ttc"), ("simsun.ttc", "simsun.ttc"), ("simhei.ttf", "simhei.ttf")):
        normal_path, bold_path = directory / regular, directory / bold
        if not normal_path.is_file():
            continue
        try:
            normal = TTFont("ReportChinese", str(normal_path))
            strong = TTFont("ReportChineseBold", str(bold_path if bold_path.is_file() else normal_path))
        except (TTFError, OSError):
            continue
        pdfmetrics.registerFont(normal)
        pdfmetrics.registerFont(strong)
        return normal.fontName, strong.fontName
    font = UnicodeCIDFont("STSong-Light")
    pdfmetrics.registerFont(font)
    return font.fontName, font.fontName


def write_pdf(blocks, path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, LongTable, Paragraph, SimpleDocTemplate, Spacer

    normal, bold = pdf_fonts()
    title = next((block.value for block in blocks if isinstance(block, Text) and block.tag == "h1"), "分析报告")
    document = SimpleDocTemplate(str(path), pagesize=A4, title=title, leftMargin=16*mm, rightMargin=16*mm,
                                 topMargin=16*mm, bottomMargin=16*mm)
    body = ParagraphStyle("Body", fontName=normal, fontSize=10, leading=15, spaceAfter=5, wordWrap="CJK")
    headings = {f"h{level}": ParagraphStyle(f"H{level}", parent=body, fontName=bold,
                 fontSize=20 if level == 1 else 14 if level == 2 else 12, leading=25 if level == 1 else 18,
                 spaceBefore=10, spaceAfter=6, keepWithNext=True) for level in range(1, 7)}
    cell_style = ParagraphStyle("Cell", parent=body, fontSize=8.5, leading=12, spaceAfter=0)
    header_style = ParagraphStyle("Header", parent=cell_style, fontName=bold, alignment=TA_CENTER)
    width, height = document.width - 12, document.height - 20
    story = []
    for block in blocks:
        if isinstance(block, Text):
            value = escape(block.value).replace("\n", "<br/>")
            if block.tag == "li":
                value = "• " + value
            story.append(Paragraph(value, headings.get(block.tag, body)))
        elif isinstance(block, Table):
            for rows in paged_table(block):
                cells = [[Paragraph(escape(value), header_style if i == 0 else cell_style)
                          for value in row] for i, row in enumerate(rows)]
                table = LongTable(cells, colWidths=[width / len(rows[0])] * len(rows[0]), repeatRows=1, splitInRow=1,
                                  style=[("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9edf1")),
                                         ("GRID", (0, 0), (-1, -1), .35, colors.HexColor("#c7cdd2")),
                                         ("VALIGN", (0, 0), (-1, -1), "TOP")])
                story.extend([table, Spacer(1, 7)])
        else:
            image_width, image_height = block.print_size(width, height)
            story.append(Image(BytesIO(block.png), width=image_width, height=image_height))
    document.build(story)


def write_docx(blocks, path):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Mm(18)
    for name in ("Normal", "Title", "List Bullet", *(f"Heading {i}" for i in range(1, 6))):
        style = document.styles[name]
        style.font.name = FONT
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), FONT)
    document.styles["Normal"].font.size = Pt(10.5)
    document.styles["Title"].paragraph_format.keep_with_next = True
    for border in document.styles["Title"].element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    for block in blocks:
        if isinstance(block, Text):
            style = {"h1": "Title", "li": "List Bullet"}.get(block.tag, "Normal")
            if block.tag.startswith("h") and block.tag != "h1":
                style = f"Heading {int(block.tag[1])-1}"
            document.add_paragraph(block.value, style)
        elif isinstance(block, Table):
            for rows in paged_table(block):
                table = document.add_table(rows=0, cols=len(rows[0]))
                table.style = "Table Grid"
                for index, values in enumerate(rows):
                    row = table.add_row()
                    if index == 0:
                        row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
                    for cell, value in zip(row.cells, values):
                        paragraph = cell.paragraphs[0]
                        paragraph.paragraph_format.space_after = Pt(3)
                        paragraph.paragraph_format.space_before = Pt(3)
                        paragraph.add_run(value).bold = index == 0
                document.add_paragraph().paragraph_format.space_after = Pt(0)
        else:
            width, _ = block.print_size(480, 680)
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            picture = paragraph.add_run().add_picture(BytesIO(block.png), width=Pt(width))
            picture._inline.docPr.set("descr", block.caption)
    document.save(path)


def office_command(arguments, working_dir, environment=None):
    return subprocess.run(arguments, cwd=working_dir, env=environment, capture_output=True, timeout=90,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)


def convert_legacy_doc(source, path):
    """Ask an installed Office engine to create an actual Word 97–2003 binary file."""
    candidates = [shutil.which("soffice.com"), shutil.which("soffice")]
    candidates.extend(Path(value) / "LibreOffice/program/soffice.com" for key in ("ProgramFiles", "ProgramW6432")
                      if (value := os.environ.get(key)))
    office = next((str(item) for item in candidates if item and Path(item).is_file()), None)
    if office:
        office_command([office, f"-env:UserInstallation={(path.parent/'lo-profile').as_uri()}", "--headless",
                        "--convert-to", "doc:MS Word 97", "--outdir", str(path.parent), str(source)], path.parent)
    else:
        system_powershell = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        powershell = str(system_powershell) if system_powershell.is_file() else shutil.which("powershell.exe")
        if not powershell:
            raise ValueError("导出 DOC 需要本机安装 Microsoft Word 或 LibreOffice。")
        script = r'''
$ErrorActionPreference = 'Stop'
$word = $null
$report = $null
$source = $env:RESEARCH_REPORT_SOURCE
$target = $env:RESEARCH_REPORT_TARGET
$no = $false
$yes = $true
$word97 = 0
$dontSave = 0
$empty = ''
try {
    $word = New-Object -ComObject Word.Application
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $report = $word.Documents.Open([ref]$source, [ref]$no, [ref]$yes, [ref]$no)
    $report.SaveAs2([ref]$target, [ref]$word97, [ref]$no, [ref]$empty, [ref]$no)
} finally {
    if ($report) { $report.Close([ref]$dontSave) }
    if ($word -and $word.Documents.Count -eq 0) { $word.Quit([ref]$dontSave) }
}
'''
        encoded = b64encode(script.encode("utf-16-le")).decode("ascii")
        environment = dict(os.environ, RESEARCH_REPORT_SOURCE=str(source), RESEARCH_REPORT_TARGET=str(path))
        try:
            office_command([powershell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                           path.parent, environment)
        except (subprocess.SubprocessError, OSError) as exc:
            raise ValueError("Word 未能转换 DOC。请确认本机安装且可正常打开 Microsoft Word 或 LibreOffice。") from exc
    if not path.is_file():
        raise ValueError("Office 转换未生成 DOC 文件。")
    with path.open("rb") as stream:
        if stream.read(8) != DOC_MAGIC:
            raise ValueError("Office 未生成有效的 Word 97–2003 文档。")


def export_report(source, target):
    source, target = Path(source), Path(target).resolve()
    suffix = target.suffix.lower()
    if suffix not in REPORT_FORMATS:
        raise ValueError("不支持此报告格式。")
    if source.resolve() == target:
        return None
    with tempfile.TemporaryDirectory(prefix=".report-", dir=target.parent) as temporary:
        folder = Path(temporary)
        staged = folder / ("report" + suffix)
        if suffix == ".html":
            shutil.copy2(source, staged)
        else:
            report = ReportParser()
            report.feed(source.read_text(encoding="utf-8-sig"))
            report.close()
            if not report.blocks:
                raise ValueError("报告中没有可导出的内容。")
            if suffix == ".pdf":
                write_pdf(report.blocks, staged)
            elif suffix == ".docx":
                write_docx(report.blocks, staged)
            elif suffix == ".doc":
                modern = staged.with_suffix(".docx")
                write_docx(report.blocks, modern)
                convert_legacy_doc(modern, staged)
            else:
                if suffix == ".md" and any(isinstance(block, Figure) for block in report.blocks):
                    return publish_markdown(report.blocks, staged, target)
                write_text(report.blocks, staged)
        staged.replace(target)
    return None


def publish_markdown(blocks, staged, target):
    root = target.stem + "_图表"
    # Keep previously exported diagrams intact if the Markdown is overwritten.
    index = 1
    while True:
        assets = target.parent / (root if index == 1 else f"{root} ({index})")
        try:
            assets.mkdir()
        except FileExistsError:
            index += 1
        else:
            break
    try:
        write_text(blocks, staged, assets.name, assets)
        staged.replace(target)
    except Exception:
        for item in assets.glob("figure-*.png"):
            item.unlink()
        assets.rmdir()
        raise
    return assets
