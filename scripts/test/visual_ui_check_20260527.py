# -*- coding: utf-8 -*-
from pathlib import Path
from playwright.sync_api import sync_playwright
import time
import sys
import os

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

OUT = Path(r"E:\biyesheji\test_screenshots")
OUT.mkdir(parents=True, exist_ok=True)
URL = os.environ.get("FRONTEND_URL", "http://127.0.0.1:8527")
USER = "test_user"
PASS = "test123456"

def login(page, goto_url=True):
    if goto_url:
        page.goto(URL, wait_until="domcontentloaded", timeout=30000)
    try:
        # Wait dynamically for the login interface to render
        page.wait_for_selector('input[placeholder="请输入用户名"]', timeout=20000)
    except Exception:
        pass
    body = page.inner_text("body")
    if "影像分析" in body and ("退出登录" in body or "收起菜单" in body or "展开" in body):
        return
    page.locator('input[placeholder="请输入用户名"]').fill(USER)
    page.locator('input[placeholder="请输入密码"]').fill(PASS)
    page.get_by_role("button", name="登录").click()
    # Wait for the post-login page or model preparation text to appear
    time.sleep(6)


def open_custom_nav(page):
    expand = page.get_by_role("button", name="展开")
    if expand.count():
        expand.first.click()
        time.sleep(1.2)


def go_history(page):
    open_custom_nav(page)
    hist_button = page.get_by_role("button", name="历史记录")
    if hist_button.count():
        hist_button.first.click()
        time.sleep(2)
        return True
    hist_text = page.get_by_text("历史记录", exact=False)
    if hist_text.count():
        hist_text.first.click()
        time.sleep(2)
        return True
    return False

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 980}, locale="zh-CN")
    page.set_default_timeout(25000)

    # 1. 打开首页并等待用户名输入框
    page.goto(URL, wait_until="domcontentloaded", timeout=30000)
    try:
        page.wait_for_selector('input[placeholder="请输入用户名"]', timeout=20000)
    except Exception:
        pass
    page.screenshot(path=str(OUT / "ui_login_desktop_20260527.png"), full_page=True)
    print("login_text", page.inner_text("body")[:300].replace("\n", " | "))

    # 2. 登录并等待主界面就绪
    login(page, goto_url=False)
    page.screenshot(path=str(OUT / "ui_analysis_desktop_20260527.png"), full_page=True)
    print("after_login", page.inner_text("body")[:500].replace("\n", " | "))

    # 3. 访问历史记录
    go_history(page)
    page.screenshot(path=str(OUT / "ui_history_list_20260527.png"), full_page=True)
    print("history_body", page.inner_text("body")[:800].replace("\n", " | "))

    # 4. 点击查看详情卡片
    buttons = page.get_by_role("button", name="查看")
    if buttons.count():
        buttons.first.click()
        time.sleep(3)
    page.screenshot(path=str(OUT / "ui_history_detail_card_20260527.png"), full_page=True)
    body = page.inner_text("body")
    print("has_detail", "记录详情" in body, "has_close", "关闭详情" in body)

    # 5. 手机端自适应测试
    mobile = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, locale="zh-CN")
    mobile.set_default_timeout(25000)
    login(mobile, goto_url=True)
    mobile.screenshot(path=str(OUT / "ui_mobile_analysis_20260527.png"), full_page=True)
    mbody = mobile.inner_text("body")
    print("mobile_body", mbody[:500].replace("\n", " | "))

    # 6. 侧边栏收起测试
    collapse = page.get_by_role("button", name="收起菜单")
    if collapse.count():
        collapse.first.click()
        time.sleep(1.5)
    page.screenshot(path=str(OUT / "ui_sidebar_collapsed_20260527.png"), full_page=True)
    print("custom_nav_collapse_checked", "展开" in page.inner_text("body"))

    browser.close()
