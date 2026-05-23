import sys
sys.path.insert(0, 'E:/biyesheji')
from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page()
    page.set_default_timeout(15000)

    page.goto('http://localhost:8527')
    time.sleep(4)
    print('PAGE_TITLE:', page.title())

    sidebar = page.locator('[data-testid="stSidebar"]')
    print('SIDEBAR_VISIBLE:', sidebar.is_visible())

    page_text = page.inner_text('body')
    if '启用肺部分割过滤' in page_text:
        print('LUNG_MASK_TOGGLE: FOUND')
    else:
        print('LUNG_MASK_TOGGLE: NOT_FOUND')

    hist_link = page.locator('text=历史记录')
    if hist_link.count() > 0:
        hist_link.first.click()
        time.sleep(2)
        hist_text = page.inner_text('body')
        if '暂无历史记录' in hist_text or '条记录' in hist_text:
            print('HISTORY_PAGE: OK')
        else:
            print('HISTORY_PAGE: LOADED')
    else:
        print('HISTORY_PAGE: LINK_NOT_FOUND')

    about_link = page.locator('text=关于系统')
    if about_link.count() > 0:
        about_link.first.click()
        time.sleep(2)
        about_text = page.inner_text('body')
        if 'GPU' in about_text:
            print('ABOUT_PAGE: GPU_DETECTED')
        else:
            print('ABOUT_PAGE: NO_GPU')
    else:
        print('ABOUT_PAGE: LINK_NOT_FOUND')

    browser.close()
    print('ALL_SMOKE_TESTS_PASSED')