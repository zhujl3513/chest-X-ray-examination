"""Quick diagnostic: test StreamLit login and page loading"""
from playwright.sync_api import sync_playwright
import time, os

REPORT_DIR = r"E:\biyesheji\test_reports_v21_3"
os.makedirs(REPORT_DIR, exist_ok=True)
TEST_USER = "biyesheji_test"
TEST_PASS = "biyesheji_test_2026"

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width": 1920, "height": 1080})

    print("Step 1: Open and wait for StreamLit render")
    page.goto("http://localhost:8527", timeout=30000)

    # Wait for StreamLit app to render
    st_app = page.locator('[data-testid="stApp"]')
    try:
        st_app.wait_for(state="attached", timeout=30000)
        print("  stApp container found")
    except Exception as e:
        print(f"  stApp timeout: {e}")

    # Wait for login page content
    for i in range(30):
        time.sleep(2)
        body = page.locator("body").inner_text()
        if "用户登录" in body:
            print(f"  Login page ready ({(i+1)*2}s)")
            break
        if i % 5 == 0:
            snippet = body[:80].replace("\n", "|")
            print(f"  t={(i+1)*2}s body: {snippet}")

    page.screenshot(path=os.path.join(REPORT_DIR, "s1_login_page.png"))
    body = page.locator("body").inner_text()
    print(f"Page body (300): {body[:300]}")

    # Find all inputs
    all_inputs = page.locator("input").all()
    print(f"\nTotal inputs: {len(all_inputs)}")
    for inp in all_inputs:
        info = inp.evaluate("el => ({type: el.type, placeholder: el.placeholder, name: el.name})")
        print(f"  type={info['type']}, placeholder={info['placeholder']}, name={info['name']}")

    # Login
    username_inp = page.locator('input[placeholder="请输入用户名"]')
    password_inp = page.locator('input[placeholder="请输入密码"]')
    if username_inp.count() > 0 and password_inp.count() > 0:
        username_inp.fill(TEST_USER)
        password_inp.fill(TEST_PASS)
        print("\nFilled login form")

        login_btn = page.locator('button:has-text("登录")')
        if login_btn.count() > 0:
            login_btn.click()
            print("Clicked login")
        else:
            print("Login button not found!")
            for btn in page.locator("button").all():
                print(f"  Button: {btn.inner_text()}")
    else:
        print(f"Could not find inputs: user={username_inp.count()}, pass={password_inp.count()}")

    page.screenshot(path=os.path.join(REPORT_DIR, "s2_login_clicked.png"))

    # Wait after login
    print("\nWaiting after login...")
    for i in range(120):
        time.sleep(2)
        try:
            body = page.locator("body").inner_text()
        except Exception:
            continue
        if "退出登录" in body:
            print(f"LOGGED IN! ({(i+1)*2}s)")
            break
        if "用户名或密码错误" in body:
            print(f"Login error ({(i+1)*2}s)")
            break
        if i % 10 == 0:
            snippet = body[:100].replace("\n", "|") if body else "EMPTY"
            print(f"  t={(i+1)*2}s: {snippet}")

    page.screenshot(path=os.path.join(REPORT_DIR, "s3_after_login.png"), full_page=True)
    body = page.locator("body").inner_text()
    print(f"\nAfter login body (500): {body[:500]}")

    browser.close()
    print("Done!")