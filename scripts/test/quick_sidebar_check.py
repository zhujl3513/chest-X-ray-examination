"""Quick check: sidebar GPU + login + OOM fix"""
from playwright.sync_api import sync_playwright
import time, os

os.makedirs(r"E:\biyesheji\test_reports_v21_3", exist_ok=True)
R = r"E:\biyesheji\test_reports_v21_3"

with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1920, "height": 1080})
    pg.goto("http://localhost:8527", timeout=30000)
    pg.wait_for_selector('[data-testid="stApp"]', timeout=30000)
    time.sleep(3)

    body = pg.locator("body").inner_text()
    print(f"Page body (300): {body[:300]}")

    # Login
    pg.locator('input[placeholder="请输入用户名"]').fill("biyesheji_test")
    pg.locator('input[placeholder="请输入密码"]').fill("biyesheji_test_2026")
    pg.locator('button:has-text("登录")').click()
    print("Login clicked")

    # Wait for main app
    for i in range(120):
        time.sleep(2)
        body = pg.locator("body").inner_text()
        if "批量上传医学影像" in body:
            print(f"Main app loaded ({(i+1)*2}s)")
            break
        if i % 10 == 0:
            print(f"  t={(i+1)*2}s: {body[:60]}")

    # Check sidebar for GPU management
    body = pg.locator("body").inner_text()
    print()
    print("=== Sidebar/GPU checks ===")
    checks = ["显存管理", "保持LLM模型加载", "保持Reranker加载", "释放LLM", "释放Reranker", "释放全部显存", "退出登录", "功能导航"]
    for c in checks:
        found = "YES" if c in body else "NO"
        print(f"  {c}: {found}")

    if "GPU0" in body and "GPU1" in body:
        print("  显存显示: YES")

    pg.screenshot(path=os.path.join(R, "sidebar_check.png"), full_page=True)
    b.close()
    print("Done!")