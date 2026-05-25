"""
自动化测试脚本v4：修复多轮测试页面导航冲突
- 先统一登录一次，然后在同一session中顺序测试
- 每轮测试完成后截图并用LLM评估报告质量
"""
import os, sys, json, random, time, glob, hashlib
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(r"E:\biyesheji")
STREAMLIT_URL = "http://localhost:8527"
TEST_USER = "test_user"
TEST_PASS = "test123456"
TEST_IMAGE_DIR = PROJECT_ROOT / "datasets/rf_detr_full14_recallclean_u7k_large2026_20260428/test"
OUTPUT_DIR = PROJECT_ROOT / "runs/llm_test_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_PATIENTS = [
    {"name":"张三","age":"58","gender":"男","symptoms":"持续咳嗽2周，偶有胸痛，无发热","duration":"2周","history":"吸烟30年，高血压5年"},
    {"name":"李四","age":"45","gender":"女","symptoms":"胸闷气短3天，活动后加重","duration":"3天","history":"无特殊病史"},
    {"name":"王五","age":"72","gender":"男","symptoms":"咳嗽咳痰1月，痰中带血丝2天","duration":"1月","history":"COPD 10年，糖尿病8年"},
    {"name":"赵六","age":"35","gender":"女","symptoms":"体检发现左肺阴影，无不适","duration":"未知","history":"无"},
    {"name":"孙七","age":"62","gender":"男","symptoms":"发热咳嗽5天，最高38.5℃","duration":"5天","history":"糖尿病5年"},
]


def setup_test_user():
    db_path = PROJECT_ROOT / "sqlite" / "pneumonia_db.sqlite"
    if not db_path.exists():
        print(f"⚠️ 数据库不存在: {db_path}")
        return False
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    try:
        cur.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE, email TEXT, password_hash TEXT, created_at TEXT)")
        conn.commit()
    except:
        pass
    pw_hash = hashlib.sha256(TEST_PASS.encode()).hexdigest()
    try:
        cur.execute("SELECT id FROM users WHERE username=?", (TEST_USER,))
        row = cur.fetchone()
        if not row:
            cur.execute(
                "INSERT INTO users (username, password_hash, email, created_at) VALUES (?, ?, ?, ?)",
                (TEST_USER, pw_hash, "test@test.com", datetime.now().isoformat())
            )
            conn.commit()
        print(f"✅ 测试用户: {TEST_USER}")
    except Exception as e:
        print(f"⚠️ 用户: {e}")
    conn.close()
    return True


def find_test_images(num=3):
    images = []
    if TEST_IMAGE_DIR.exists():
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            images.extend(glob.glob(str(TEST_IMAGE_DIR / ext)))
    return random.sample(sorted(set(images)), min(num, len(images)))


def do_login_once(page):
    """确保登录，只导航一次"""
    page.goto(STREAMLIT_URL, wait_until="networkidle", timeout=30000)
    time.sleep(6)

    if page.query_selector("text=影像分析") or page.query_selector("text=检测模型已就绪"):
        print("  已登录，跳过")
        return True

    login_btn = page.query_selector("button:has-text('登录')")
    if not login_btn:
        print("  无登录按钮，可能在加载...")
        time.sleep(5)
        login_btn = page.query_selector("button:has-text('登录')")

    if not login_btn:
        print("  无登录按钮(可能已登录)")
        return True

    print(f"  登录: {TEST_USER}/{'*'*len(TEST_PASS)}")
    page.evaluate("""() => {
        document.querySelectorAll('input').forEach(i => {
            i.removeAttribute('readonly'); i.disabled = false;
        });
    }""")
    time.sleep(0.5)

    all_inputs = page.query_selector_all("input")
    for inp in all_inputs:
        aria = inp.get_attribute("aria-label") or ""
        if "用户名" in aria and "确认" not in aria and "reg" not in aria.lower():
            inp.click()
            time.sleep(0.2)
            inp.evaluate("el => el.value = ''")
            page.keyboard.type(TEST_USER, delay=80)
        elif "密码" in aria and "确认" not in aria and "reg" not in aria.lower():
            inp.click()
            time.sleep(0.2)
            inp.evaluate("el => el.value = ''")
            page.keyboard.type(TEST_PASS, delay=80)

    time.sleep(1.5)
    for btn in page.query_selector_all("button"):
        if btn.inner_text().strip() == "登录":
            btn.click()
            print("  ✓ 点击登录")
            break

    time.sleep(10)
    if page.query_selector("text=影像分析"):
        print("  ✅ 登录成功")
        return True

    page.screenshot(path=str(OUTPUT_DIR / "login_failed.png"))
    print("  ❌ 登录失败")
    return False


def run_one_test(page, image_path, patient, test_id):
    """单个测试：上传+分析+等待报告（不导航离开）"""
    result = {"test_id": test_id, "image": image_path, "patient": patient,
              "status": "unknown", "time": {}, "errors": []}
    t_start = time.time()

    try:
        # 确保在分析页面
        for retry in range(3):
            if page.query_selector("text=影像分析") or page.query_selector("text=检测模型已就绪"):
                break
            print(f"  [{test_id}] 不在分析页，重新导航 (尝试{retry+1}/3)")
            page.goto(STREAMLIT_URL, wait_until="domcontentloaded", timeout=30000)
            time.sleep(3)

        print(f"  [{test_id}] 等待模型加载 (最长15分钟)...")
        t_wait = time.time()
        for wait_round in range(30):
            if page.query_selector("text=检测模型已就绪"):
                print(f"  [{test_id}] 模型就绪 (等待{time.time()-t_wait:.0f}s)")
                break
            if page.query_selector("text=影像分析"):
                print(f"  [{test_id}] 检测到影像分析 (等待{time.time()-t_wait:.0f}s)")
                break
            time.sleep(30)
        else:
            print(f"  [{test_id}] ⚠️ 等待模型超时(15分钟)，继续尝试")

        print(f"  [{test_id}] 上传: {os.path.basename(image_path)}")
        file_input = page.query_selector("input[type='file']")
        if not file_input:
            result["errors"].append("未找到上传组件")
            result["status"] = "upload_failed"
            return result
        file_input.set_input_files(image_path)
        time.sleep(4)

        print(f"  [{test_id}] 填写患者: {patient['name']}")
        all_fields = page.query_selector_all("input") + page.query_selector_all("textarea")
        for fld in all_fields:
            aria = (fld.get_attribute("aria-label") or "").lower()
            if "姓名" in aria:
                fld.evaluate("el => el.value = ''")
                fld.click()
                page.keyboard.type(patient["name"], delay=50)
            elif "年龄" in aria:
                fld.evaluate("el => el.value = ''")
                fld.click()
                page.keyboard.type(patient["age"], delay=50)
            elif "症状" in aria:
                fld.evaluate("el => el.value = ''")
                fld.click()
                page.keyboard.type(patient["symptoms"], delay=30)
            elif "持续" in aria:
                fld.evaluate("el => el.value = ''")
                fld.click()
                page.keyboard.type(patient["duration"], delay=50)
            elif "病史" in aria:
                fld.evaluate("el => el.value = ''")
                fld.click()
                page.keyboard.type(patient["history"], delay=30)
        if patient.get("gender") == "女":
            female = page.query_selector("label:has-text('女')")
            if female:
                female.click()
        time.sleep(1)

        print(f"  [{test_id}] 点击分析按钮...")
        btns = page.query_selector_all("button")
        analyze_btn = None
        for b in btns:
            try:
                if "分析" in b.inner_text():
                    analyze_btn = b
                    break
            except:
                continue
        if not analyze_btn:
            result["errors"].append("未找到分析按钮")
            result["status"] = "submit_failed"
            return result
        analyze_btn.click()

        t_detect = time.time()
        print(f"  [{test_id}] 等待YOLO检测与页面刷新...")
        try:
            page.wait_for_selector("text=分析结果", timeout=300000)
            result["time"]["yolo"] = time.time() - t_detect
            print(f"  [{test_id}] YOLO完成 ({result['time']['yolo']:.0f}s)")
        except:
            result["time"]["yolo"] = time.time() - t_detect
            print(f"  [{test_id}] ⚠️ YOLO等待超时")

        t_llm = time.time()
        print(f"  [{test_id}] 等待LLM报告 (Qwen3.6-35B-A3B-APEX)...")
        try:
            page.wait_for_selector("text=医学影像AI辅助分析报告", timeout=900000)
            result["time"]["llm"] = time.time() - t_llm
            result["status"] = "success"
            print(f"  [{test_id}] ✅ 报告生成 ({result['time']['llm']:.0f}s)")
        except:
            result["time"]["llm"] = time.time() - t_llm
            result["errors"].append("LLM超时/失败")
            print(f"  [{test_id}] ⚠️ LLM超时")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ss = str(OUTPUT_DIR / f"test_{test_id}_{ts}.png")
        page.screenshot(path=ss, full_page=True)
        result["screenshot"] = ss

        time.sleep(5)  # 等待报告完全渲染
        # 提取报告文本用于质量评估
        try:
            report_text = page.evaluate("""() => {
                const els = document.querySelectorAll('[data-testid="stMarkdownContainer"]');
                let txt = '';
                els.forEach(e => { txt += e.innerText + '\\n'; });
                if (txt.length < 200) {
                    // 回退：获取body全文
                    txt = document.body.innerText;
                }
                return txt;
            }""")
            if report_text and "医学影像AI辅助分析报告" in report_text:
                result["report_preview"] = report_text[:6000]
                result["report_length"] = len(report_text)
            else:
                result["report_preview"] = report_text[:3000] if report_text else ""
                result["report_length"] = len(report_text) if report_text else 0
        except Exception as e:
            result["errors"].append(f"提取报告失败: {e}")

        result["time"]["total"] = time.time() - t_start
        print(f"  [{test_id}] 总耗时: {result['time']['total']:.0f}s")

    except Exception as e:
        result["status"] = "error"
        result["errors"].append(str(e)[:300])
        result["time"]["total"] = time.time() - t_start

    return result


def analyze_report_quality(report_text, test_id):
    """用LLM评估报告质量"""
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:1234/v1", api_key="sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY", timeout=120)
    prompt = f"""你是一位资深放射科主任医师评审专家。请对以下AI生成的胸部X线医学报告进行质量评分(满分100)。

评分维度：
1. 结构完整性(0-25分)：是否包含基础信息、影像学表现、诊断结论、鉴别诊断等核心章节
2. 影像学描述准确性(0-25分)：解剖结构描述是否专业、准确，术语使用是否恰当
3. 诊断逻辑严谨性(0-25分)：诊断结论是否有充分依据，鉴别诊断是否合理
4. 临床实用性(0-25分)：是否对临床决策有实际参考价值，建议是否具体可操作
5. 语言规范性(额外+/-5分)：中文表达是否流畅、专业

请输出格式：
总分: XX/100
结构: X/25 | 准确性: X/25 | 逻辑: X/25 | 实用性: X/25 | 语言: X/5
优点：(3条以内)
缺点：(3条以内)
综合建议：(1-2条)

报告内容：
{report_text[:4000]}
"""
    try:
        resp = client.chat.completions.create(
            model="qwen3.6-35b-a3b-apex",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=800, temperature=0.3,
            extra_body={"expert_count": 8}
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"质量评估失败: {e}"


def run_tests(num=3):
    from playwright.sync_api import sync_playwright

    setup_test_user()
    images = find_test_images(num)
    patients = TEST_PATIENTS[:num]

    if len(images) < num:
        print(f"❌ 图片不足: 需要{num}张")
        return []

    print(f"\n{'='*60}")
    print(f"🧪 自动化测试 v5 ({num}轮独立会话)")
    print(f"📷 {[os.path.basename(i) for i in images]}")
    print(f"{'='*60}\n")

    results = []
    for i, (img, pt) in enumerate(zip(images, patients)):
        tid = f"R{i+1:02d}"
        print(f"\n--- 测试 {tid}/{num} (独立浏览器) ---")

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=False)
            context = browser.new_context(viewport={"width": 1920, "height": 1080}, locale="zh-CN")
            page = context.new_page()

            print(f"  [{tid}] 登录: {TEST_USER}")
            if not do_login_once(page):
                browser.close()
                results.append({"test_id": tid, "image": img, "patient": pt, "status": "login_failed"})
                continue

            r = run_one_test(page, img, pt, tid)
            results.append(r)

            if r.get("report_preview"):
                print(f"  [{tid}] 评估报告质量...")
                quality = analyze_report_quality(r["report_preview"], tid)
                r["quality_assessment"] = quality
                print(f"  [{tid}] 质量评估完成")

            print(f"  [{tid}] 关闭浏览器...\n")
            browser.close()
            time.sleep(2)

    sp = OUTPUT_DIR / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    sdata = {"test_time": datetime.now().isoformat(), "results": results}
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(sdata, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"📊 测试汇总")
    for r in results:
        em = "✅" if r["status"] == "success" else "❌"
        rpt_len = r.get("report_length", 0)
        print(f"  {em} [{r['test_id']}] {os.path.basename(r['image'])} | "
              f"{r['patient']['name']} | {r['status']} | "
              f"YOLO:{r['time'].get('yolo',0):.0f}s LLM:{r['time'].get('llm',0):.0f}s "
              f"| 报告{rpt_len}字")
    print(f"\n📁 结果: {sp}")
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=3)
    args = ap.parse_args()
    run_tests(num=args.num)