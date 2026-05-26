"""Comprehensive Playwright test: history view with Edge browser, visual testing.
Creates test user, logs in, navigates to history, tests view/detail/close cycles."""
import asyncio, sqlite3, hashlib, sys
from pathlib import Path
from playwright.async_api import async_playwright

BASE_URL = "http://localhost:8527"
TEST_USER = "edge_test_002"
TEST_PASS = "test123456"
DB_PATH = "E:/biyesheji/sqlite/pneumonia_db.sqlite"
SCREEN_DIR = Path("E:/biyesheji/test_screenshots")
SCREEN_DIR.mkdir(exist_ok=True, parents=True)

def setup_test_user():
    """Create test user in DB with a dummy record so history page has content."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    # Remove old test user if exists
    cur.execute("SELECT id FROM users WHERE username=?", (TEST_USER,))
    old = cur.fetchone()
    if old:
        old_id = old[0]
        cur.execute("DELETE FROM analysis_records WHERE user_id=?", (old_id,))
        cur.execute("DELETE FROM users WHERE id=?", (old_id,))
        conn.commit()
        print(f"Deleted old test user id={old_id}")
    
    pw_hash = hashlib.sha256(TEST_PASS.encode()).hexdigest()
    cur.execute(
        "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
        (TEST_USER, f"{TEST_USER}@test.com", pw_hash)
    )
    user_id = cur.lastrowid
    
    # Insert a test record
    cur.execute(
        """INSERT INTO analysis_records 
           (user_id, patient_name, patient_age, patient_gender, symptoms, symptom_duration, medical_history, image_path, detection_results, report) 
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (user_id, "测试患者_张三", "45", "男", "咳嗽、发热三天", "3天", "无",
         "test_image.jpg",
         '[{"class_cn": "肺炎", "confidence": 0.85, "bbox": [100, 100, 200, 200]}, {"class_cn": "肺不张", "confidence": 0.72, "bbox": [300, 150, 400, 280]}]',
         "# 分析报告\n\n## 检测结果\n- 发现肺炎病灶 (置信度85%)\n- 发现肺不张 (置信度72%)\n\n## 建议\n请结合临床进行进一步检查。")
    )
    conn.commit()
    conn.close()
    print(f"Created test user '{TEST_USER}' (id={user_id}) with 1 record")

async def main():
    print("=" * 70)
    print("Edge浏览器可视化测试：Streamlit历史记录查看功能")
    print("=" * 70)
    
    setup_test_user()
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            channel="msedge",
            headless=False,
        )
        context = await browser.new_context(viewport={"width": 1400, "height": 900})
        page = await context.new_page()
        
        # Step 1: Load page
        print("\n[Step 1] 加载页面...")
        try:
            await page.goto(BASE_URL, timeout=30000)
            await page.wait_for_load_state("networkidle", timeout=30000)
            await page.wait_for_timeout(4000)
        except Exception as e:
            print(f"  FAIL: 无法加载页面: {e}")
            await browser.close()
            return
        
        title = await page.title()
        body_text = await page.inner_text("body")
        print(f"  标题: {title}")
        print(f"  页面内容({len(body_text)}字): {body_text[:200]}...")
        await page.screenshot(path=str(SCREEN_DIR / "step1_loaded.png"))
        
        # Step 2: Login
        print("\n[Step 2] 登录...")
        if "登录" in body_text:
            inputs = page.locator("input")
            input_count = await inputs.count()
            print(f"  找到 {input_count} 个输入框")
            
            # Fill username (first text input)
            await inputs.nth(0).click()
            await inputs.nth(0).fill(TEST_USER)
            await page.wait_for_timeout(300)
            
            # Fill password (first password input)  
            await inputs.nth(1).click()
            await inputs.nth(1).fill(TEST_PASS)
            await page.wait_for_timeout(300)
            
            # Click login button
            login_btn = page.locator("button:has-text('登录')").first
            await login_btn.click()
            await page.wait_for_timeout(5000)
            await page.wait_for_load_state("networkidle", timeout=10000)
            
            body_text = await page.inner_text("body")
            print(f"  登录后内容({len(body_text)}字): {body_text[:200]}...")
            
            if "退出" in body_text or "医学影像" in body_text:
                print("  ✅ 登录成功")
            else:
                print("  ❌ 登录可能失败")
                await page.screenshot(path=str(SCREEN_DIR / "step2_login_fail.png"))
                await browser.close()
                return
        else:
            print("  已登录状态，跳过")
        
        await page.screenshot(path=str(SCREEN_DIR / "step2_after_login.png"))
        
        # Step 3: Navigate to history page via sidebar radio
        print("\n[Step 3] 切换到「📋 历史记录」...")
        
        # First, ensure the sidebar is expanded
        try:
            expand_btn = page.locator("button:has-text('keyboard_double_arrow_right')")
            if await expand_btn.count() > 0 and await expand_btn.first.is_visible(timeout=2000):
                await expand_btn.first.click()
                await page.wait_for_timeout(1500)
                print("  点击侧边栏展开按钮")
        except:
            pass
        
        await page.wait_for_timeout(1000)
        
        # Try multiple methods to click the history radio
        clicked_history = False
        
        # Method A: Click the radio label inside sidebar
        try:
            sidebar_section = page.locator("[data-testid='stSidebar']")
            if await sidebar_section.count() > 0:
                # Find all labels inside sidebar
                all_labels = sidebar_section.locator("label")
                lbl_count = await all_labels.count()
                print(f"  侧边栏中有 {lbl_count} 个label元素")
                for i in range(lbl_count):
                    txt = await all_labels.nth(i).inner_text()
                    vis = await all_labels.nth(i).is_visible()
                    print(f"    label[{i}]: '{txt[:40]}' visible={vis}")
                    if "历史记录" in txt and vis:
                        await all_labels.nth(i).click(force=True)
                        await page.wait_for_timeout(3000)
                        print(f"  点击label[{i}]成功: '{txt}'")
                        clicked_history = True
                        break
        except Exception as e:
            print(f"  Method A失败: {e}")
        
        # Method B: JavaScript click
        if not clicked_history:
            try:
                result = await page.evaluate("""
                    const labels = document.querySelectorAll('[data-testid=\"stSidebar\"] label');
                    for (const label of labels) {
                        if (label.textContent.includes('历史记录')) {
                            label.click();
                            return 'clicked via JS';
                        }
                    }
                    return 'not found';
                """)
                print(f"  JS点击结果: {result}")
                if result == 'clicked via JS':
                    await page.wait_for_timeout(3000)
                    clicked_history = True
            except Exception as e:
                print(f"  Method B失败: {e}")
        
        # Method C: Direct input click
        if not clicked_history:
            try:
                result = await page.evaluate("""
                    const inputs = document.querySelectorAll('[data-testid=\"stSidebar\"] input[type=\"radio\"]');
                    for (const inp of inputs) {
                        const label = inp.closest('label');
                        if (label && label.textContent.includes('历史记录')) {
                            inp.click();
                            inp.checked = true;
                            inp.dispatchEvent(new Event('change', {bubbles: true}));
                            return 'radio clicked';
                        }
                    }
                    return 'not found';
                """)
                print(f"  直接radio点击: {result}")
                if result == 'radio clicked':
                    await page.wait_for_timeout(3000)
                    clicked_history = True
            except Exception as e:
                print(f"  Method C失败: {e}")
        
        await page.wait_for_timeout(2000)
        body_text = await page.inner_text("body")
        print(f"  历史页面内容({len(body_text)}字): {body_text[:400]}...")
        await page.screenshot(path=str(SCREEN_DIR / "step3_history_page.png"))
        
        # Check if we see history records
        if "暂无历史记录" in body_text:
            print("  ❌ 显示「暂无历史记录」，可能user_id不对")
            await browser.close()
            return
        
        if "测试患者" not in body_text and "患者" not in body_text:
            print("  ⚠️ 历史记录可能未加载")
        
        # Step 4: Find "查看" buttons
        print("\n[Step 4] 查找「查看」按钮...")
        await page.wait_for_timeout(1000)
        
        all_buttons = page.locator("button")
        btn_count = await all_buttons.count()
        print(f"  页面共有 {btn_count} 个按钮:")
        
        view_btn_indices = []
        for i in range(min(btn_count, 30)):
            try:
                txt = (await all_buttons.nth(i).inner_text()).strip()
                print(f"    [{i}] '{txt[:50]}'")
                if "查看" == txt:
                    view_btn_indices.append(i)
            except:
                pass
        
        print(f"  找到 {len(view_btn_indices)} 个「查看」按钮 (索引: {view_btn_indices})")
        
        if not view_btn_indices:
            print("  ❌ 没有「查看」按钮")
            await page.screenshot(path=str(SCREEN_DIR / "step4_no_buttons.png"))
            await browser.close()
            return
        
        # Step 5: Click first "查看" button
        print("\n[Step 5] 点击第一个「查看」按钮...")
        view_btn = page.locator("button:has-text('查看')").first
        
        is_visible = await view_btn.is_visible()
        is_enabled = await view_btn.is_enabled()
        print(f"  按钮可见: {is_visible}, 可用: {is_enabled}")
        
        await view_btn.click(timeout=5000)
        await page.wait_for_timeout(4000)
        
        await page.screenshot(path=str(SCREEN_DIR / "step5_after_view_click.png"))
        body_text = await page.inner_text("body")
        
        detail_indicators = ["关闭详情", "记录详情", "检测结果", "分析报告", "患者"]
        found = [d for d in detail_indicators if d in body_text]
        
        has_detail = '关闭详情' in body_text
        print(f"  详情显示: {'✅ 是' if has_detail else '❌ 否'}")
        print(f"  找到指标: {found}")
        print(f"  页面长度: {len(body_text)}字")
        
        if not has_detail:
            print(f"  当前页面尾部内容: ...{body_text[-400:]}")
        else:
            # Check if detail is in viewport
            in_viewport = await page.evaluate("""
                const el = document.querySelector('button');
                const buttons = document.querySelectorAll('button');
                let detailBtn = null;
                for (const btn of buttons) {
                    if (btn.textContent.includes('关闭详情')) {
                        detailBtn = btn;
                        break;
                    }
                }
                if (!detailBtn) return 'not found';
                const rect = detailBtn.getBoundingClientRect();
                const inView = rect.top >= 0 && rect.bottom <= window.innerHeight;
                return JSON.stringify({inView, top: rect.top, bottom: rect.bottom, windowHeight: window.innerHeight, scrollY: window.scrollY, bodyHeight: document.body.scrollHeight});
            """)
            print(f"  详情在视口内: {in_viewport}")
        
        # Step 6: Close detail
        print("\n[Step 6] 点击「关闭详情」...")
        close_btns = page.locator("button:has-text('关闭详情')")
        close_count = await close_btns.count()
        
        if close_count > 0:
            await close_btns.first.click(timeout=5000)
            await page.wait_for_timeout(3000)
            
            body_text = await page.inner_text("body")
            if "关闭详情" not in body_text:
                print("  ✅ 详情已关闭")
            else:
                print("  ❌ 详情未关闭")
        else:
            print("  ❌ 找不到关闭详情按钮")
        
        await page.screenshot(path=str(SCREEN_DIR / "step6_closed.png"))
        
        # Step 7: 3-cycle test
        print("\n[Step 7] 3轮打开/关闭循环测试...")
        all_ok = True
        for cycle in range(3):
            view_btns = page.locator("button:has-text('查看')")
            if await view_btns.count() == 0:
                print(f"  第{cycle+1}轮: ❌ 找不到「查看」按钮")
                all_ok = False
                break
            
            await view_btns.first.click(timeout=5000)
            await page.wait_for_timeout(2500)
            
            body = await page.inner_text("body")
            if "关闭详情" not in body:
                print(f"  第{cycle+1}轮打开: ❌ 详情未显示")
                all_ok = False
                break
            
            close_btns = page.locator("button:has-text('关闭详情')")
            if await close_btns.count() == 0:
                print(f"  第{cycle+1}轮关闭: ❌ 找不到关闭按钮")
                all_ok = False
                break
            
            await close_btns.first.click(timeout=5000)
            await page.wait_for_timeout(1500)
            
            body = await page.inner_text("body")
            if "关闭详情" in body:
                print(f"  第{cycle+1}轮关闭: ❌ 关闭失败")
                all_ok = False
                break
            
            print(f"  第{cycle+1}轮: ✅ OK")
        
        await page.screenshot(path=str(SCREEN_DIR / "step7_cycles_done.png"))
        
        # Final summary
        print("\n" + "=" * 70)
        if all_ok:
            print("✅ 全部测试通过！历史记录查看功能正常")
        else:
            print("❌ 测试发现问题，请查看截图目录")
        print("=" * 70)
        
        await page.wait_for_timeout(2000)
        await browser.close()

asyncio.run(main())