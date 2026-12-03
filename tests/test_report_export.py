import base64
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote

import pytest
from docx import Document
from PIL import Image

from research_agent.report_export import REPORT_FORMATS, export_report, report_target


def test_paged_table_preserves_group_key_in_continuation():
    from research_agent.report_export import Table, paged_table

    parts = list(paged_table(Table([["变量", "分组", "n", "中位数", "Q1", "Q3"],
                                    ["面积", "nov", "1", "0", "0", "0"]]), width=4))
    assert len(parts) == 2
    assert all(part[0][:2] == ["变量", "分组"] and part[1][:2] == ["面积", "nov"] for part in parts)


@pytest.fixture
def report(tmp_path):
    picture = BytesIO()
    Image.new("RGB", (200, 100), "#448899").save(picture, format="PNG")
    chart = base64.b64encode(picture.getvalue()).decode("ascii")
    source = tmp_path / "report.html"
    source.write_text(
        '<!doctype html><title>测试样例</title><style>body{font-size:10pt}</style>'
        '<h1>中文分析报告</h1><section><h2>第一步</h2><p>实验组 &amp; 对照组</p>'
        '<table><thead><tr><th>指标</th><th>结果</th><th>样本数</th></tr></thead>'
        '<tr><td>得分|均值</td><td>3.14</td><td>29</td></tr></table>'
        f'<img alt="分布图" src="data:image/png;base64,{chart}"></section>'
        '<section><h2>第二步</h2><p>效应量 0.58</p></section>', encoding="utf-8")
    return source, picture.getvalue()


def test_format_filter_controls_extension():
    assert report_target("分析结果", REPORT_FORMATS[".docx"]) == Path("分析结果.docx")
    assert report_target("分析结果.html", REPORT_FORMATS[".pdf"]) == Path("分析结果.pdf")
    assert report_target("分析结果.PDF", "") == Path("分析结果.PDF")


def test_exports_preserve_all_sections_tables_and_images(report, tmp_path):
    source, png = report
    text = tmp_path / "输出.txt"
    markdown = tmp_path / "输出.md"
    pdf = tmp_path / "输出.pdf"
    docx = tmp_path / "输出.docx"
    html = tmp_path / "输出.html"
    for path in (text, pdf, docx, html):
        assert export_report(source, path) is None
    assert html.read_bytes() == source.read_bytes()
    plain = text.read_text(encoding="utf-8-sig")
    assert "效应量 0.58" in plain and "得分|均值\t3.14\t29" in plain and "<td>" not in plain

    assets = export_report(source, markdown)
    written = markdown.read_text(encoding="utf-8")
    assert "## 第一步" in written and "## 第二步" in written
    assert "| 得分\\|均值 | 3.14 | 29 |" in written
    image = unquote(written.split("![分布图](", 1)[1].split(")", 1)[0])
    assert (markdown.parent / image).read_bytes() == png
    assert assets.parent == markdown.parent

    document = Document(docx)
    words = [paragraph.text for paragraph in document.paragraphs]
    assert "第一步" in words and "第二步" in words
    assert document.tables[0].cell(1, 1).text == "3.14"
    assert len(document.inline_shapes) == 1
    binary = pdf.read_bytes()
    assert binary.startswith(b"%PDF-") and b"/Subtype /Image" in binary and b"/Type /Font" in binary


def test_legacy_doc_conversion_failure_preserves_previous_file(report, tmp_path, monkeypatch):
    source, _ = report
    target = tmp_path / "已有报告.doc"
    target.write_bytes(b"previous file")

    def unavailable(staged_source, staged_target):
        assert staged_source.read_bytes().startswith(b"PK")
        assert staged_target != target
        raise ValueError("模拟转换失败")

    monkeypatch.setattr("research_agent.report_export.convert_legacy_doc", unavailable)
    with pytest.raises(ValueError, match="模拟转换失败"):
        export_report(source, target)
    assert target.read_bytes() == b"previous file"
