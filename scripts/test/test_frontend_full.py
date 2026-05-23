import sys
sys.path.insert(0, 'E:/biyesheji')
from playwright.sync_api import sync_playwright
import time

TEST_USER = 'testuser'
TEST_PASS = 'test123456'

with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page(viewport={'width': 1920, 'height': 1080})
    page.set_default_timeout(20000)

    page.goto('http://localhost:8527')
    time.sleep(5)
    
    body = page.inner_text('body')
    
    if '用户登录' in body:
        inputs = page.locator('input')
        pwds = page.locator('input[type="password"]')
        inputs.nth(0).fill(TEST_USER)
        pwds.first.fill(TEST_PASS)
        btns = page.locator('button')
        for i in range(btns.count()):
            if '登录' in btns.nth(i).inner_text():
                btns.nth(i).click()
                break
        time.sleep(5)
        body2 = page.inner_text('body')
        if '用户名或密码错误' in body2:
            reg_links = page.locator('text=去注册')
            if reg_links.count() > 0:
                reg_links.first.click()
                time.sleep(2)
            all_inputs = page.locator('input')
            all_pwds = page.locator('input[type="password"]')
            all_inputs.nth(0).fill(TEST_USER)
            all_inputs.nth(1).fill('test@test.com')
            all_pwds.nth(0).fill(TEST_PASS)
            all_pwds.nth(1).fill(TEST_PASS)
            all_btns = page.locator('button')
            for i in range(all_btns.count()):
                if '注册' in all_btns.nth(i).inner_text():
                    all_btns.nth(i).click()
                    break
            time.sleep(4)
            login_inputs = page.locator('input')
            login_pwds = page.locator('input[type="password"]')
            login_inputs.nth(0).fill(TEST_USER)
            login_pwds.first.fill(TEST_PASS)
            login_btns = page.locator('button')
            for i in range(login_btns.count()):
                if '登录' in login_btns.nth(i).inner_text():
                    login_btns.nth(i).click()
                    break
            time.sleep(5)

    full_text = page.inner_text('body')
    
    sidebar_el = page.locator('[data-testid="stSidebar"]')
    if sidebar_el.count() > 0:
        sidebar_text = sidebar_el.first.inner_text()
        print('SIDEBAR:', sidebar_text[:500])
    else:
        sections = page.locator('section')
        print('SECTIONS count:', sections.count())
        for idx in range(sections.count()):
            txt = sections.nth(idx).inner_text()
            if txt.strip():
                print(f'SECTION[{idx}]:', txt[:200])
    
    checks = ['影像分析', 'AI咨询', '历史记录', '关于系统', '启用肺部分割过滤']
    for c in checks:
        found = c in full_text
        print(f'CHECK "{c}": {"FOUND" if found else "NOT_FOUND"}')
    
    browser.close()
    print('DONE')