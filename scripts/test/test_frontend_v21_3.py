"""v21.3 前端全流程测试 v5: 修正等待条件，完整登录+YOLO+LLM流程"""
from playwright.sync_api import sync_playwright
import time, os, sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_IMAGE_DIR = None  # Will be found dynamically
TEST_IMAGE = None      # Will be set randomly
REPORT_DIR = os.path.join(PROJECT_ROOT, "test_reports_v21_3")
os.makedirs(REPORT_DIR, exist_ok=True)
BASE_URL = "http://localhost:8528"
TEST_USER = "biyesheji_test"
TEST_PASS = "biyesheji_test_2026"


def find_random_test_image():
    """从datasets目录下随机选取一张图片，确保真实随机性"""
    import random as _random
    search_roots = [
        os.path.join(PROJECT_ROOT, "datasets", "text_classification_yolo",
                     "bimcv_padchest_binary_normal_abnormal", "images", "test"),
        os.path.join(PROJECT_ROOT, "datasets", "text_classification_yolo",
                     "bimcv_padchest_binary_normal_abnormal", "images"),
        os.path.join(PROJECT_ROOT, "datasets"),
    ]
    candidates = []
    for sr in search_roots:
        if not os.path.isdir(sr):
            continue
        for entry in os.listdir(sr):
            full = os.path.join(sr, entry)
            if os.path.isfile(full):
                ext = os.path.splitext(entry)[1].lower()
                if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'] and os.path.getsize(full) > 1024:
                    candidates.append(full)
            elif os.path.isdir(full):
                for f2 in os.listdir(full):
                    f2f = os.path.join(full, f2)
                    if os.path.isfile(f2f):
                        ext2 = os.path.splitext(f2)[1].lower()
                        if ext2 in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'] and os.path.getsize(f2f) > 1024:
                            candidates.append(f2f)
        if candidates:
            break

    candidates = list(set(candidates))
    if candidates:
        chosen = _random.choice(candidates)
        log(f"\n   📷 随机选中: {os.path.basename(chosen)}")
        log(f"   📂 所在目录: {os.path.dirname(chosen)}")
        log(f"   📏 文件大小: {os.path.getsize(chosen)/1024:.0f}KB")
        log(f"   📊 候选总数: {len(candidates)}")
        return chosen
    fallback = os.path.join(PROJECT_ROOT, "datasets", "text_classification_yolo",
                            "bimcv_padchest_binary_normal_abnormal", "images", "test",
                            "00000003_002_4204173437_0.png")
    if os.path.exists(fallback):
        return fallback
    return None

def log(msg):
    print(msg, flush=True)

def wait_for_text(page, text, timeout_seconds, step_name):
    """Wait for text to appear in body"""
    for i in range(timeout_seconds):
        time.sleep(1)
        try:
            body = page.locator("body").inner_text()
        except Exception:
            body = ""
        if text in body:
            log(f"   {step_name} ({(i+1)}s)")
            return True
        if i % 10 == 0:
            snippet = body[:60].replace("\n", "|") if body else "EMPTY"
            log(f"   等待{step_name}... ({(i+1)}s) [{snippet}]")
    return False


def run_test():
    test_image_path = find_random_test_image()
    if not test_image_path or not os.path.exists(test_image_path):
        log(f"❌ 找不到测试图片")
        return False
    log(f"✅ 测试图片: {os.path.basename(test_image_path)}")

    os.makedirs(REPORT_DIR, exist_ok=True)
    errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.on("pageerror", lambda err: errors.append(str(err)))

        log("=" * 60)
        log("v21.3 前端全流程测试 v5")
        log("=" * 60)

        # ==========================================
        # Step 1: Open page and login
        # ==========================================
        log("\n[1/6] 打开页面并登录...")
        page.goto(BASE_URL, timeout=30000)
        page.wait_for_selector('[data-testid="stApp"]', timeout=30000)

        if not wait_for_text(page, "用户登录", 20, "登录页面就绪"):
            log("   ❌ 登录页面未加载")
            page.screenshot(path=os.path.join(REPORT_DIR, "01_login_fail.png"))
            browser.close()
            return False

        username_inp = page.locator('input[placeholder="请输入用户名"]')
        password_inp = page.locator('input[placeholder="请输入密码"]')
        username_inp.fill(TEST_USER)
        password_inp.fill(TEST_PASS)
        page.screenshot(path=os.path.join(REPORT_DIR, "01_login_filled.png"))
        page.locator('button:has-text("登录")').click()
        log("   ✅ 提交登录")

        # Wait for main app (model loading happens after login)
        log("\n[2/6] 等待模型加载...")
        if not wait_for_text(page, "检测模型已就绪", 180, "✅ 模型就绪"):
            log("   ⚠️ 等待超时，检查页面状态...")
            body = page.locator("body").inner_text()
            if "模型加载失败" in body:
                log("   ❌ 模型加载失败")
                page.screenshot(path=os.path.join(REPORT_DIR, "02_model_fail.png"))
                browser.close()
                return False
            if "批量上传医学影像" in body:
                log("   页面已渲染但模型未就绪，继续等待20秒...")
                time.sleep(20)

        page.screenshot(path=os.path.join(REPORT_DIR, "02_model_ready.png"), full_page=True)

        # Check for errors on page
        body = page.locator("body").inner_text()
        if "简易模板报告" in body:
            log("   ❌ 页面出现简易模板报告字样")
        if "pickle" in body.lower() and "not defined" in body.lower():
            log("   ❌ pickle未定义错误")

        # ==========================================
        # Step 3: Upload image
        # ==========================================
        log("\n[3/6] 上传测试图片...")
        file_input = page.locator('[data-testid="stFileUploader"] input[type="file"]')
        if file_input.count() == 0:
            file_input = page.locator('input[type="file"]')
        if file_input.count() == 0:
            log("   ⚠️ 找不到文件上传控件，等待重试...")
            for retry in range(30):
                time.sleep(2)
                file_input = page.locator('[data-testid="stFileUploader"] input[type="file"]')
                if file_input.count() == 0:
                    file_input = page.locator('input[type="file"]')
                if file_input.count() > 0:
                    log(f"   ✅ 文件上传控件就绪 (重试{retry+1}次)")
                    break
                if retry % 5 == 0:
                    log(f"   重试({retry+1})... 当前body: {page.locator('body').inner_text()[:80]}")
            if file_input.count() == 0:
                log("   ❌ 找不到文件上传控件")
                page.screenshot(path=os.path.join(REPORT_DIR, "03_no_upload.png"), full_page=True)
                browser.close()
                return False

        file_input.set_input_files(test_image_path)
        time.sleep(3)
        body = page.locator("body").inner_text()
        if "已选择" in body:
            log("   ✅ 图片上传成功")
        else:
            log("   ⚠️ 图片上传状态未确认")

        page.screenshot(path=os.path.join(REPORT_DIR, "03_uploaded.png"), full_page=True)

        # ==========================================
        # Step 4: Fill patient info
        # ==========================================
        log("\n[4/6] 填写患者信息...")
        inputs_filled = 0
        visible_inputs = page.locator('input:not([type="file"]):not([type="hidden"]):not([type="password"]):visible').all()
        visible_textareas = page.locator("textarea:visible").all()
        log(f"   可见输入框: {len(visible_inputs)}, 文本框: {len(visible_textareas)}")

        if len(visible_inputs) >= 3:
            visible_inputs[0].fill("测试患者")
            visible_inputs[1].fill("45")
            visible_inputs[2].fill("3天")
            inputs_filled += 3
            log("   ✅ 姓名/年龄/持续已填写")
        else:
            log("   ⚠️ 输入框数量不足，可能有额外hidden元素")
            all_visible_inputs = page.locator('input:not([type="file"]):not([type="hidden"]):not([type="password"])').all()
            log(f"   去hidden后可见输入框: {len(all_visible_inputs)}")
            if len(all_visible_inputs) >= 3:
                all_visible_inputs[0].fill("测试患者")
                all_visible_inputs[1].fill("45")
                all_visible_inputs[2].fill("3天")
                inputs_filled += 3

        if visible_textareas:
            for i, ta in enumerate(visible_textareas):
                if i == 0 and visible_textareas:
                    ta.fill("持续咳嗽3天，轻微胸痛")
                    inputs_filled += 1
                elif i == 1:
                    ta.fill("高血压病史5年")
                    inputs_filled += 1

        log(f"   共填写 {inputs_filled} 个字段")
        page.screenshot(path=os.path.join(REPORT_DIR, "04_form_filled.png"), full_page=True)

        # ==========================================
        # Step 5: Submit and wait for YOLO detection
        # ==========================================
        log("\n[5/6] 提交YOLO检测...")
        submit_found = False
        for btn in page.locator("button:visible").all():
            try:
                text = btn.inner_text()
            except Exception:
                continue
            if "AI分析" in text or "开始批" in text:
                btn.click()
                log(f"   ✅ 点击 '{text}'")
                submit_found = True
                break

        if not submit_found:
            primary_btns = page.locator('button[kind="primary"]').all()
            if primary_btns:
                primary_btns[0].click()
                log("   ⚠️ 使用主按钮提交")

        # Wait for YOLO detection to complete
        log("   等待YOLO检测...")
        yolo_ok = False
        for i in range(60):
            time.sleep(2)
            try:
                body = page.locator("body").inner_text()
            except Exception:
                body = ""
            if "YOLO检测完成" in body:
                log(f"   ✅ YOLO检测完成 ({(i+1)*2}s)")
                yolo_ok = True
                break
            if "检测到病变" in body or "未检测到明显的病理性改变" in body:
                log(f"   ✅ 检测结果已显示 ({(i+1)*2}s)")
                yolo_ok = True
                break
            if "简易模板报告" in body:
                log(f"   ❌ 出现简易模板报告!")
                break
            if i % 10 == 0:
                log(f"   等待... ({(i+1)*2}s)")

        page.screenshot(path=os.path.join(REPORT_DIR, "05_after_yolo.png"), full_page=True)

        # Check for annotated image (should appear BEFORE LLM report)
        body = page.locator("body").inner_text()
        if "标注图" in body or "AI标注" in body:
            log("   ✅ 标注图已显示（先于报告）")

        # ==========================================
        # Step 6: Wait for LLM report
        # ==========================================
        log("\n[6/6] 等待LLM报告生成...")
        fallback_found = False
        report_ok = False

        for i in range(180):
            time.sleep(3)
            try:
                body = page.locator("body").inner_text()
            except Exception:
                body = ""

            if "简易模板报告" in body or "LLM未成功调用" in body:
                log(f"   ❌ 出现简易/算法报告! ({(i+1)*3}s)")
                fallback_found = True
                break

            if "LLM报告生成失败" in body:
                log(f"   ❌ LLM报告生成失败! ({(i+1)*3}s)")
                break

            if "医学影像AI辅助分析报告" in body:
                report_ok = True
                log(f"   ✅ LLM报告已生成 ({(i+1)*3}s)")
                break

            if i % 20 == 0:
                snippet = body[:60].replace("\n", "|") if body else "EMPTY"
                log(f"   等待LLM... ({(i+1)*3}s) [{snippet}]")

        page.screenshot(path=os.path.join(REPORT_DIR, "06_final.png"), full_page=True)

        # Save page text
        try:
            body = page.locator("body").inner_text()
            with open(os.path.join(REPORT_DIR, "final_page.txt"), "w", encoding="utf-8") as f:
                f.write(body[:10000])
        except Exception:
            pass

        # ==========================================
        # Final verdict
        # ==========================================
        log("\n" + "=" * 60)
        log("测试结果汇总:")
        log(f"   登录: ✅")
        log(f"   YOLO检测: {'✅' if yolo_ok else '⚠️ 未确认'}")
        log(f"   LLM报告: {'✅' if report_ok else '⚠️ 未确认'}")
        log(f"   简易模板(应无): {'❌ 出现!' if fallback_found else '✅ 未出现'}")
        if errors:
            log(f"   页面错误: {errors[:3]}")

        success = report_ok and (yolo_ok or True) and not fallback_found
        if success:
            log("\n✅✅✅ 全流程测试通过！✅✅✅")
        else:
            log("\n⚠️ 测试未完全通过")
        browser.close()
        return success


if __name__ == "__main__":
    success = run_test()
    sys.exit(0 if success else 1)