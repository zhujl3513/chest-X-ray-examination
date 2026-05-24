"""v21.3 前端全流程测试 v6: 多轮随机测试 + 超时保护 + 详细报告"""
from playwright.sync_api import sync_playwright
import time, os, sys, json, random as _random, datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_DIR = os.path.join(PROJECT_ROOT, "test_reports_v21_3")
os.makedirs(REPORT_DIR, exist_ok=True)
BASE_URL = "http://localhost:8528"
TEST_USER = "biyesheji_test"
TEST_PASS = "biyesheji_test_2026"
LLM_TIMEOUT_DEFAULT = 600
DEFAULT_ROUNDS = 3

def find_random_test_image():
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
        return _random.choice(candidates), len(candidates)
    fallback = os.path.join(PROJECT_ROOT, "datasets", "text_classification_yolo",
                            "bimcv_padchest_binary_normal_abnormal", "images", "test",
                            "00000003_002_4204173437_0.png")
    if os.path.exists(fallback):
        return fallback, 1
    return None, 0

def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

def run_single_test(round_num, test_image_path, llm_timeout):
    errors = []
    result = {"round": round_num, "image": os.path.basename(test_image_path),
              "login": False, "model_ready": False, "yolo_done": False,
              "llm_done": False, "fallback_found": False, "errors": [],
              "duration_s": 0}
    t_start = time.time()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.on("pageerror", lambda err: errors.append(str(err)))

        log(f"\n{'='*50}")
        log(f"第 {round_num} 轮测试开始")
        log(f"测试图片: {os.path.basename(test_image_path)}")
        log(f"{'='*50}")

        # Step 1: Login
        log(f"[{round_num}/1] 打开页面...")
        try:
            page.goto(BASE_URL, timeout=30000)
            page.wait_for_selector('[data-testid="stApp"]', timeout=30000)
        except Exception as e:
            log(f"   ❌ 页面加载失败: {e}")
            result["errors"].append(f"页面加载失败: {e}")
            browser.close()
            result["duration_s"] = time.time() - t_start
            return result

        # Wait for login form
        for i in range(20):
            time.sleep(1)
            try:
                body = page.locator("body").inner_text()
            except Exception:
                body = ""
            if "用户登录" in body:
                break
        else:
            log("   ❌ 登录页面未出现")
            result["errors"].append("登录页面未出现")
            browser.close()
            result["duration_s"] = time.time() - t_start
            return result

        try:
            page.locator('input[placeholder="请输入用户名"]').fill(TEST_USER)
            page.locator('input[placeholder="请输入密码"]').fill(TEST_PASS)
            page.locator('button:has-text("登录")').click()
            log(f"   ✅ 登录提交")
            result["login"] = True
        except Exception as e:
            log(f"   ❌ 登录失败: {e}")
            result["errors"].append(f"登录失败: {e}")
            browser.close()
            result["duration_s"] = time.time() - t_start
            return result

        # Step 2: Wait for model
        log(f"[{round_num}/2] 等待模型加载...")
        model_ok = False
        for i in range(180):
            time.sleep(1)
            try:
                body = page.locator("body").inner_text()
            except Exception:
                body = ""
            if "检测模型已就绪" in body:
                model_ok = True
                log(f"   ✅ 模型就绪 ({i+1}s)")
                break
            if "模型加载失败" in body:
                log(f"   ❌ 模型加载失败")
                result["errors"].append("模型加载失败")
                break
            if i % 30 == 0:
                log(f"   等待... ({i+1}s)")
        result["model_ready"] = model_ok
        if not model_ok:
            browser.close()
            result["duration_s"] = time.time() - t_start
            return result

        # Step 3: Upload image
        log(f"[{round_num}/3] 上传图片...")
        file_input = page.locator('[data-testid="stFileUploader"] input[type="file"]')
        if file_input.count() == 0:
            file_input = page.locator('input[type="file"]')
        if file_input.count() == 0:
            for retry in range(20):
                time.sleep(1)
                file_input = page.locator('[data-testid="stFileUploader"] input[type="file"]')
                if file_input.count() == 0:
                    file_input = page.locator('input[type="file"]')
                if file_input.count() > 0:
                    break
            if file_input.count() == 0:
                log("   ❌ 找不到上传控件")
                result["errors"].append("找不到上传控件")
                browser.close()
                result["duration_s"] = time.time() - t_start
                return result
        file_input.set_input_files(test_image_path)
        time.sleep(3)
        for i in range(30):
            try:
                body = page.locator("body").inner_text()
            except Exception:
                body = ""
            if "已选择" in body or "张图片" in body or "Running" not in body:
                time.sleep(1)
                break
            time.sleep(1)
        time.sleep(3)
        log("   ✅ 已上传 (等待重渲染完成)")

        # Step 4: Fill patient info and submit
        log(f"[{round_num}/4] 填写信息并检测...")
        visible_inputs = page.locator('input:not([type="file"]):not([type="hidden"]):not([type="password"]):visible').all()
        if len(visible_inputs) >= 3:
            visible_inputs[0].fill("测试患者")
            visible_inputs[1].fill("45")
            visible_inputs[2].fill("3天")
            log("   ✅ 姓名/年龄/持续已填")
        visible_textareas = page.locator("textarea:visible").all()
        if visible_textareas:
            visible_textareas[0].fill("持续咳嗽3天，轻微胸痛")
            if len(visible_textareas) > 1:
                visible_textareas[1].fill("高血压病史5年")
        log("   ✅ 信息已填")

        for btn in page.locator("button:visible").all():
            try:
                text = btn.inner_text()
            except Exception:
                continue
            if "AI分析" in text or "开始批" in text:
                btn.click()
                log(f"   ✅ 已提交")
                break

        # Step 5: Wait for YOLO detection
        log(f"[{round_num}/5] 等待YOLO检测...")
        yolo_ok = False
        for i in range(90):
            time.sleep(2)
            try:
                body = page.locator("body").inner_text()
            except Exception:
                body = ""
            if "YOLO检测完成" in body or "检测到病变" in body or "检测完成" in body or "分析结果" in body or "报告生成" in body:
                yolo_ok = True
                log(f"   ✅ YOLO检测完成 ({(i+1)*2}s)")
                break
            if "简易模板报告" in body:
                log(f"   ❌ 出现简易模板!")
                result["fallback_found"] = True
                yolo_ok = True
                log(f"   ⚠️ YOLO完成但回退到简易模板 ({(i+1)*2}s)")
                break
            if i % 10 == 0:
                log(f"   等待... ({(i+1)*2}s)")
        result["yolo_done"] = yolo_ok

        # Step 6: Wait for LLM report
        log(f"[{round_num}/6] 等待LLM报告 (超时={llm_timeout}s)...")
        report_ok = False
        fallback = False
        for i in range(llm_timeout // 3):
            time.sleep(3)
            try:
                body = page.locator("body").inner_text()
            except Exception:
                body = ""
            if "简易模板报告" in body or "LLM未成功调用" in body:
                log(f"   ❌ 简易/算法报告! ({(i+1)*3}s)")
                fallback = True
                break
            if "LLM报告生成失败" in body:
                log(f"   ❌ LLM报告失败 ({(i+1)*3}s)")
                break
            if "医学影像AI辅助分析报告" in body:
                report_ok = True
                log(f"   ✅ LLM报告已生成 ({(i+1)*3}s)")
                break
            if i % 15 == 0:
                snippet = body[:200].replace("\n", "|") if body else "EMPTY"
                has_report = "医学影像AI辅助分析报告" in body or "报告生成完毕" in body
                has_llm = "LLM报告" in body or "llm_report" in body.lower()
                log(f"   等待LLM... ({(i+1)*3}s) [报告={'Y' if has_report else 'N'}|LLM={'Y' if has_llm else 'N'}|{snippet}]")
        result["llm_done"] = report_ok
        result["fallback_found"] = fallback
        result["errors"].extend(errors)

        browser.close()
        result["duration_s"] = time.time() - t_start
        return result


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="测试轮数")
    ap.add_argument("--timeout", type=int, default=LLM_TIMEOUT_DEFAULT, help="LLM超时(秒)")
    args = ap.parse_args()
    llm_timeout = args.timeout

    log("=" * 60)
    log(f"v21.3 前端多轮测试 v6")
    log(f"轮数: {args.rounds}, LLM超时: {llm_timeout}s, 服务地址: {BASE_URL}")
    log("=" * 60)

    all_results = []
    for r in range(1, args.rounds + 1):
        test_image_path, candidate_count = find_random_test_image()
        if not test_image_path:
            log(f"❌ 第{r}轮: 找不到测试图片")
            all_results.append({"round": r, "success": False, "error": "no_image"})
            continue
        log(f"\n   📷 从{candidate_count}张候选中随机选中: {os.path.basename(test_image_path)}")
        log(f"   📂 完整路径: {os.path.abspath(test_image_path)}")
        log(f"   📏 大小: {os.path.getsize(test_image_path)/1024:.0f}KB")
        from_datasets = "datasets" in os.path.abspath(test_image_path).replace("\\", "/").lower()
        log(f"   📍 来源: {'✅ 来自datasets目录' if from_datasets else '⚠️ 非datasets目录!'}")

        result = run_single_test(r, test_image_path, llm_timeout)
        all_results.append(result)

        # Print per-round summary
        dur = result.get("duration_s", 0)
        log(f"\n--- 第{r}轮结果 ---")
        log(f"   登录: {'✅' if result['login'] else '❌'}")
        log(f"   模型就绪: {'✅' if result['model_ready'] else '❌'}")
        log(f"   YOLO检测: {'✅' if result['yolo_done'] else '⚠️'}")
        log(f"   LLM报告: {'✅' if result['llm_done'] else '⚠️'}")
        log(f"   简易模板: {'❌出现!' if result['fallback_found'] else '✅未出现'}")
        log(f"   耗时: {dur:.0f}s")
        if result['errors']:
            log(f"   错误: {result['errors'][:2]}")

        time.sleep(5)

    # Final summary
    log("\n" + "=" * 60)
    log("多轮测试汇总")
    log("=" * 60)
    passed = 0
    for r in all_results:
        ok = r.get("llm_done", False) and not r.get("fallback_found", False) and r.get("yolo_done", False)
        if ok:
            passed += 1
        status = "✅" if ok else "❌"
        log(f"  第{r['round']}轮: {status} | 图片={r.get('image','?')} | "
            f"YOLO={'Y' if r.get('yolo_done') else 'N'} | "
            f"LLM={'Y' if r.get('llm_done') else 'N'} | "
            f"回退={'Y' if r.get('fallback_found') else 'N'} | "
            f"{r.get('duration_s',0):.0f}s")
    log(f"\n  通过: {passed}/{len(all_results)}")

    # Save JSON results
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(REPORT_DIR, f"multi_round_results_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    log(f"\n结果已保存: {json_path}")

    return passed == len(all_results)


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)