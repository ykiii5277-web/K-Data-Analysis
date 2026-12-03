"""Local browser acceptance check; run after starting Streamlit."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT/"test-results"
ARTIFACTS.mkdir(exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1100}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://127.0.0.1:8501", wait_until="networkidle")
    page.get_by_role("heading", name="让数据回答你的研究问题").wait_for()
    page.locator('[data-testid="stDataFrame"]').first.wait_for()
    page.wait_for_timeout(1200)
    page.screenshot(path=str(ARTIFACTS/"workspace.png"), full_page=True)
    page.get_by_role("tab", name="02 · 提问与分析方案").click()
    page.get_by_role("button", name="生成本机起始方案").click()
    page.get_by_text("这是本机关键词规则给出的起始配置", exact=False).wait_for()
    # Select the independent design using the visible custom select dropdown.
    page.get_by_role("combobox", name="研究设计（需明确确认）", exact=True).click()
    page.get_by_role("option", name="独立样本 · 每个独立单位一条记录", exact=True).click()
    page.get_by_role("combobox", name="样本 / 受试者 ID（配对时必选）", exact=True).click()
    page.get_by_role("option", name="样本ID", exact=True).click()
    page.get_by_role("textbox", name="结果指标单位").fill("ng/mL")
    page.get_by_text("已核实研究设计、变量角色、单位与缺失规则，并处理方案中的待核实问题", exact=True).click()
    page.get_by_role("button", name="确认方案并运行分析").click()
    page.get_by_text("分析完成。打开", exact=False).wait_for(timeout=60000)
    page.get_by_role("tab", name="03 · 结果与导出").click()
    page.get_by_role("heading", name="协变量调整线性模型（HC3 稳健标准误）").wait_for()
    with page.expect_download() as download:
        page.get_by_role("button", name="下载完整复现包").click()
    download.value.save_as(str(ARTIFACTS/"downloaded_bundle.zip"))
    page.screenshot(path=str(ARTIFACTS/"results.png"), full_page=True)
    assert not page.locator('[data-testid="stException"]').count()
    # Real upload path, not just the built-in DataFrame.
    page.get_by_text("上传 Excel / CSV", exact=True).click()
    page.locator('input[type="file"]').set_input_files({"name": "smoke.csv", "mimeType": "text/csv", "buffer": "组别,数值\nA,1\nA,2\nB,3\nB,4\n".encode("utf-8-sig")})
    page.get_by_role("tab", name="01 · 数据与质检").click()
    page.get_by_text("smoke.csv", exact=False).first.wait_for()
    assert not page.locator('[data-testid="stException"]').count()
    # A different dataset must not show the previous dataset's results.
    page.get_by_role("tab", name="03 · 结果与导出").click()
    page.get_by_text("确认分析方案并运行后，这里会显示统计结果", exact=False).wait_for()
    assert not errors, errors
    print(json.dumps({"browser_errors": errors, "download_bytes": (ARTIFACTS/"downloaded_bundle.zip").stat().st_size,
                      "screenshots": ["workspace.png", "results.png"]}))
    browser.close()
