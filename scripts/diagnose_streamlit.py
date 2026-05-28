"""快速诊断Streamlit前端状态"""
from playwright.sync_api import sync_playwright
import time, os

URL = "http://localhost:8527"
USER = "test_user"
PASS = "test123456"

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=False)
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, locale="zh-CN")

    print("1. 导航到页面...")
    page.goto(URL, wait_until="networkidle", timeout=30000)
    time.sleep(6)

    print("\n=== 页面状态诊断 ===")

    # 检查是否登录
    if page.query_selector("text=影像分析") or page.query_selector("text=检测模型已就绪"):
        print("✅ 已登录")
    else:
        # 尝试登录
        print("需要登录...")
        page.evaluate("""() => {
            document.querySelectorAll('input').forEach(i => {
                i.removeAttribute('readonly'); i.disabled = false;
            });
        }""")
        time.sleep(0.5)
        inputs = page.query_selector_all("input")
        for inp in inputs:
            aria = inp.get_attribute("aria-label") or ""
            if "用户名" in aria and "确认" not in aria and "reg" not in aria.lower():
                inp.click()
                time.sleep(0.2)
                inp.evaluate("el => el.value = ''")
                page.keyboard.type(USER, delay=80)
                print("✓ 用户名已填")
            elif "密码" in aria and "确认" not in aria and "reg" not in aria.lower():
                inp.click()
                time.sleep(0.2)
                inp.evaluate("el => el.value = ''")
                page.keyboard.type(PASS, delay=80)
                print("✓ 密码已填")
        time.sleep(1)
        for btn in page.query_selector_all("button"):
            if btn.inner_text().strip() == "登录":
                btn.click()
                print("✓ 点击登录")
                break
        time.sleep(8)

    # 截图
    page.screenshot(path=r"E:\biyesheji\runs\llm_test_results\diagnose_before.png", full_page=True)
    print("📸 截图已保存")

    # 检查关键元素
    print("\n=== 页面元素检查 ===")
    checks = [
        "检测模型已就绪", "正在自动加载检测模型", "请先加载检测模型",
        "YOLO检测", "分析结果", "医学影像AI辅助分析报告",
        "开始批量AI分析", "Error", "error", "错误",
        "Exception", "Traceback", "模型加载失败", "加载模型"
    ]
    for check in checks:
        el = page.query_selector(f"text={check}")
        if el:
            print(f"  🔍 发现: '{check}'")
            text = el.inner_text()[:200]
            print(f"     内容: {text}")

    # 检查控制台错误
    print("\n=== 浏览器控制台错误 ===")
    page.on("console", lambda msg: None)  # ignore
    errors = page.evaluate("""() => {
        return (window.__streamlitErrors || []).slice(-5);
    }""")
    if errors:
        for e in errors:
            print(f"  ❌ {e}")

    # 检查页面HTML中的错误信息
    error_elements = page.query_selector_all("[data-testid='stException'], [data-testid='stAlert'], .stAlert")
    for el in error_elements:
        try:
            print(f"  ⚠️ 错误元素: {el.inner_text()[:300]}")
        except:
            pass

    # 检查stMarkdown和stText中的错误
    all_text = page.evaluate("""() => {
        const els = document.querySelectorAll('[data-testid="stMarkdownContainer"], .stMarkdown, [data-testid="stText"]');
        return Array.from(els).map(e => e.innerText).join('\\n---\\n');
    }""")
    if 'error' in all_text.lower() or 'traceback' in all_text.lower() or 'exception' in all_text.lower():
        print("\n=== 页面文本中发现错误关键词 ===")
        for line in all_text.split('\n'):
            if any(kw in line.lower() for kw in ['error', 'traceback', 'exception', 'fail', '失败']):
                print(f"  ⚠️ {line[:200]}")

    # 检查分析按钮是否可点击
    analyze_btns = page.query_selector_all("button")
    for btn in analyze_btns:
        try:
            text = btn.inner_text().strip()
            if "分析" in text or "analyze" in text.lower():
                disabled = btn.get_attribute("disabled")
                print(f"\n  按钮: '{text}' | disabled={disabled}")
        except:
            pass

    print("\n=== 诊断完成 ===")
    browser.close()