#!/usr/bin/env python3
"""
v19 并发性能测试 — 端口8527 — 代码级测试(不依赖浏览器)
测试: 健康检查、检测API并发、压力测试、延迟分布
"""
import sys, os, time, json, random, statistics, io, threading, urllib.request, urllib.error
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

_PORT = 8527
_BASE_URL = f"http://172.22.127.93:{_PORT}"
_VALID_DIR = Path("E:/biyesheji/datasets/rf_detr_full14_recallclean_u7k_large20260428_from_r12_r14_subset_t600_v200_te200_p0_75_s4285/valid")
_REPORT_DIR = _PROJECT_ROOT / "test_reports_v19"
_TEST_IMAGE = None

def find_test_image():
    global _TEST_IMAGE
    if _VALID_DIR.exists():
        files = [f for f in os.listdir(str(_VALID_DIR)) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        if files:
            _TEST_IMAGE = str(_VALID_DIR / random.choice(files))
            return _TEST_IMAGE
    return None

# ── HTTP请求工具 ──
def _http_req(endpoint, data=None, method="GET", timeout=120):
    url = f"{_BASE_URL}{endpoint}"
    req = urllib.request.Request(url, method=method)
    if data:
        req.data = data
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        return False, {"error": str(e)}
    except Exception as e:
        return False, {"error": str(e)}

def _upload_detect(img_path, timeout=300):
    url = f"{_BASE_URL}/detect"
    boundary = f"----FormBoundary{random.randint(1000000,9999999)}"
    with open(img_path, "rb") as f:
        img_data = f.read()
    fname = os.path.basename(img_path)
    body = f'--{boundary}\r\nContent-Disposition: form-data; name="images"; filename="{fname}"\r\nContent-Type: image/jpeg\r\n\r\n'
    body = body.encode() + img_data + f'\r\n--{boundary}--\r\n'.encode()
    req = urllib.request.Request(url, data=body)
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        return False, {"error": str(e)}
    except Exception as e:
        return False, {"error": str(e)}

# ── 测试用例 ──
def test_health():
    print("\n── 健康检查 ──")
    ok, d = _http_req("/health")
    print(f"  状态: {'PASS' if ok else 'FAIL'} | {json.dumps(d, ensure_ascii=False)[:200]}")
    return ok, d

def test_stats():
    print("\n── GPU统计 ──")
    ok, d = _http_req("/stats")
    print(f"  状态: {'PASS' if ok else 'FAIL'} | {json.dumps(d, ensure_ascii=False)[:200]}")
    return ok, d

def test_single_detect():
    print("\n── 单次检测测试 ──")
    if not _TEST_IMAGE:
        print("  SKIP: 无测试图片")
        return False, {}
    t0 = time.time()
    ok, d = _upload_detect(_TEST_IMAGE, timeout=300)
    elapsed = time.time() - t0
    det_cnt = d.get('detection_count', -1); chars = d.get('total_chars', 0)
    sc = d.get('score', 0); thinking = d.get('thinking_file', '')
    print(f"  状态: {'PASS' if ok else 'FAIL'} | 检出:{det_cnt}处 | 报告:{chars}字 | 耗时:{elapsed:.1f}s")
    print(f"  思考: {thinking} | max_tokens: {d.get('max_new_tokens','?')}")
    return ok, {"elapsed": elapsed, "detections": det_cnt, "chars": chars}

# ── 并发测试 ──
def test_concurrency(n_workers=5, n_rounds=3):
    print(f"\n── 并发测试 ({n_workers}并发 × {n_rounds}轮) ──")
    if not _TEST_IMAGE:
        print("  SKIP: 无测试图片")
        return []
    results = []

    def worker(rid):
        t0 = time.time()
        ok, d = _upload_detect(_TEST_IMAGE, timeout=300)
        elapsed = time.time() - t0
        return {"round": rid, "ok": ok, "elapsed": elapsed, "chars": d.get("total_chars", 0),
                "dets": d.get("detection_count", 0), "error": d.get("error", "")}

    for rnd in range(n_rounds):
        print(f"  第{rnd+1}轮 ({n_workers}并发)...")
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(worker, f"r{rnd+1}_w{i+1}") for i in range(n_workers)]
            for f in as_completed(futures):
                results.append(f.result())
    return results

# ── 压力测试(超时/异常) ──
def test_stress(n_requests=20, timeout_s=5):
    print(f"\n── 压力测试 ({n_requests}个快速请求, 超时{timeout_s}s) ──")
    if not _TEST_IMAGE:
        print("  SKIP: 无测试图片")
        return []

    results = []
    url = f"{_BASE_URL}/health"

    def quick_health(i):
        t0 = time.time()
        try:
            ok, d = _http_req("/health", timeout=timeout_s)
            elapsed = time.time() - t0
            return {"id": i, "ok": ok, "elapsed": elapsed}
        except:
            return {"id": i, "ok": False, "elapsed": time.time() - t0, "error": "timeout"}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=min(n_requests, 10)) as ex:
        futures = [ex.submit(quick_health, i) for i in range(n_requests)]
        for f in as_completed(futures):
            results.append(f.result())
    total_time = time.time() - t0

    ok_count = sum(1 for r in results if r.get("ok"))
    avg_lat = statistics.mean([r["elapsed"] for r in results])
    p95_lat = sorted([r["elapsed"] for r in results])[int(len(results) * 0.95)]
    throughput = len(results) / total_time if total_time > 0 else 0

    print(f"  成功: {ok_count}/{n_requests} | 均延迟:{avg_lat:.3f}s | P95延迟:{p95_lat:.3f}s | 吞吐:{throughput:.1f} req/s")
    return {"total": n_requests, "ok": ok_count, "avg_latency": avg_lat, "p95_latency": p95_lat,
            "throughput": throughput, "total_time": total_time}

# ── 连接各种URL测试 ──
def test_connectivity():
    print("\n── 网络连通性测试 ──")
    urls = [
        ("内网服务", f"http://172.22.127.93:{_PORT}/health"),
        ("本地", f"http://127.0.0.1:{_PORT}/health"),
    ]
    results = {}
    for name, url in urls:
        try:
            t0 = time.time()
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = resp.read().decode()
                elapsed = time.time() - t0
                results[name] = {"reachable": True, "latency": round(elapsed, 3), "status": resp.status}
                print(f"  {name}: ✓ 可连接 (延迟{elapsed:.3f}s)")
        except Exception as e:
            results[name] = {"reachable": False, "error": str(e)[:100]}
            print(f"  {name}: ✗ 不可连接 ({str(e)[:80]})")
    return results

# ── 主测试流程 ──
def run_all_tests():
    global _TEST_IMAGE
    _TEST_IMAGE = find_test_image()
    print(f"测试图片: {_TEST_IMAGE or '无'}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    test_summary = {
        "test_time": timestamp, "base_url": _BASE_URL, "port": _PORT,
        "test_image": _TEST_IMAGE, "tests": {}
    }

    # 1. 连通性
    test_summary["tests"]["connectivity"] = test_connectivity()

    # 2. 健康检查
    ok, d = test_health()
    test_summary["tests"]["health"] = {"ok": ok, "data": d}

    # 3. GPU统计
    ok2, d2 = test_stats()
    test_summary["tests"]["stats"] = {"ok": ok2, "data": d2}

    # 4. 单次检测
    if _TEST_IMAGE:
        ok3, d3 = test_single_detect()
        test_summary["tests"]["single_detect"] = {"ok": ok3, **d3}

    # 5. 并发测试
    if _TEST_IMAGE:
        conc_results = test_concurrency(n_workers=3, n_rounds=2)
        if conc_results:
            ok_c = sum(1 for r in conc_results if r["ok"])
            avg_e = statistics.mean([r["elapsed"] for r in conc_results])
            test_summary["tests"]["concurrency"] = {
                "total": len(conc_results), "ok": ok_c, "avg_elapsed": avg_e,
                "details": conc_results[:5]
            }
            print(f"  并发总结: {ok_c}/{len(conc_results)}成功 | 均耗时:{avg_e:.1f}s")

    # 6. 压力测试
    stress = test_stress(n_requests=15, timeout_s=5)
    test_summary["tests"]["stress"] = stress

    # 保存报告
    _REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_file = _REPORT_DIR / f"concurrency_test_{timestamp}.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(test_summary, f, ensure_ascii=False, indent=2)

    md_file = _REPORT_DIR / f"concurrency_test_{timestamp}.md"
    lines = [
        f"# v19 并发性能测试报告",
        f"**测试时间:** {timestamp}",
        f"**测试地址:** {_BASE_URL}",
        f"**测试图片:** {_TEST_IMAGE or '(无)'}",
        "",
        "## 1. 网络连通性",
    ]
    for name, r in test_summary["tests"].get("connectivity", {}).items():
        status = "✓" if r.get("reachable") else "✗"
        lines.append(f"- {status} {name}: {r.get('latency','N/A')}s" if r.get("reachable") else f"- {status} {name}: {r.get('error','')}")

    lines.extend([
        "", "## 2. 健康检查",
        f"- 结果: {'PASS' if test_summary['tests'].get('health',{}).get('ok') else 'FAIL'}",
        f"- 详情: {json.dumps(test_summary['tests'].get('health',{}).get('data',{}), ensure_ascii=False)}",
        "", "## 3. GPU统计",
        f"- 详情: {json.dumps(test_summary['tests'].get('stats',{}).get('data',{}), ensure_ascii=False)}",
        "", "## 4. 单次检测",
    ])

    sd = test_summary["tests"].get("single_detect", {})
    lines.append(f"- {'PASS' if sd.get('ok') else 'FAIL'} | 检出:{sd.get('detections','?')}处 | 报告:{sd.get('chars','?')}字 | 耗时:{sd.get('elapsed','?')}s")

    lines.extend(["", "## 5. 并发性能"])
    cc = test_summary["tests"].get("concurrency", {})
    lines.append(f"- 请求总数: {cc.get('total',0)} | 成功: {cc.get('ok',0)} | 均耗时: {cc.get('avg_elapsed','?')}s")

    lines.extend(["", "## 6. 压力测试"])
    st = test_summary["tests"].get("stress", {})
    lines.append(f"- 请求数: {st.get('total',0)} | 成功: {st.get('ok',0)}")
    lines.append(f"- 均延迟: {st.get('avg_latency','?'):.3f}s | P95延迟: {st.get('p95_latency','?'):.3f}s")
    lines.append(f"- 吞吐量: {st.get('throughput','?'):.1f} req/s | 总时间: {st.get('total_time','?'):.1f}s")

    lines.extend([
        "", "## 7. 技术规格",
        f"- LLM: Qwen3.5-4B | enable_thinking: ON",
        f"- max_new_tokens: 16384",
        f"- 架构: 纯提示词控制输出",
        f"- 端口: {_PORT}",
    ])

    with open(md_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n{'='*60}")
    print(f"  测试报告已保存:")
    print(f"  JSON: {report_file}")
    print(f"  MD:   {md_file}")
    print(f"{'='*60}")

    return test_summary, report_file, md_file

if __name__ == "__main__":
    run_all_tests()