import sys
sys.path.insert(0, 'E:/biyesheji')
from playwright.sync_api import sync_playwright
import time

with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page(viewport={'width': 1920, 'height': 1080})
    page.set_default_timeout(15000)

    page.goto('http://localhost:8527')
    time.sleep(5)
    
    page.screenshot(path='E:/biyesheji/scripts/test/smoke_screenshot.png', full_page=True)
    print('SCREENSHOT_SAVED')
    
    body_text = page.inner_text('body')
    print('BODY_PREVIEW:', body_text[:500])
    
    browser.close()
    print('DONE')