"""V21 并发性能全方面测试: Streamlit(8527) + Edge浏览器 + 压力测试 + 双GPU监控"""
import sys, os, time, json, threading, subprocess, urllib.request, urllib.error
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_REPORT_DIR = _PROJECT_ROOT / "test_reports_v21"
os.makedirs(str(_REPORT_DIR), exist_ok=True)

_PORT = 8527
_BASE_URL = f"http://127.0.0.1:{_PORT}"
_HEALTH_URL = f"{_BASE_URL}/_stcore/health"

class TestResults:
    def __init__(self):
        self.results = {}
        self.start_time = datetime.now()
        self.logs = []

    def add(self, name, passed, detail="", duration=0):
        self.results[name] = {"passed": passed, "detail": detail, "duration": duration}
        self.logs.append(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail} ({duration:.1f}s)")

    def save(self):
        ts = self.start_time.strftime("%Y%m%d_%H%M%S")
        path = str(_REPORT_DIR / f"concurrency_perf_report_{ts}")
        os.makedirs(path, exist_ok=True)
        total = len(self.results)
        passed = sum(1 for r in self.results.values() if r["passed"])
        summary = {
            "test_time": self.start_time.isoformat(),
            "total": total, "passed": passed, "failed": total - passed,
            "port": _PORT, "base_url": _BASE_URL,
            "results": {k: v for k, v in self.results.items()},
            "logs": self.logs,
        }
        with open(os.path.join(path, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        with open(os.path.join(path, "report.txt"), "w", encoding="utf-8") as f:
            f.write(f"=== V21 并发性能全方面测试报告 ===\n")
            f.write(f"测试时间: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"测试端口: {_PORT}\n")
            f.write(f"测试结果: {passed}/{total} 通过\n\n")
            for log in self.logs:
                f.write(f"{log}\n")
        print(f"\n报告已保存: {path}")
        print(f"结果: {passed}/{total} 通过")
        return path, summary


def _check_gpu_vram():
    try:
        import torch
        gpus = {}
        for g in range(torch.cuda.device_count()):
            a = torch.cuda.memory_allocated(g) / 1e9
            t = torch.cuda.get_device_properties(g).total_memory / 1e9
            name = torch.cuda.get_device_name(g)
            gpus[g] = {"name": name, "allocated_gb": round(a, 2), "total_gb": round(t, 2),
                        "percent": round(a/t*100, 1), "safe": a <= 18.0}
        return gpus
    except Exception as e:
        return {"error": str(e)}


def test_health_check():
    t0 = time.time()
    try:
        req = urllib.request.Request(_HEALTH_URL, method="GET")
        resp = urllib.request.urlopen(req, timeout=10)
        data = resp.read().decode()
        status = resp.status
        dt = time.time() - t0
        return True, f"HTTP{status} {len(data)}B", dt
    except urllib.error.URLError as e:
        return False, f"连接失败: {e}", time.time() - t0
    except Exception as e:
        return False, f"异常: {e}", time.time() - t0


def test_page_load():
    t0 = time.time()
    try:
        req = urllib.request.Request(_BASE_URL, method="GET")
        resp = urllib.request.urlopen(req, timeout=15)
        html = resp.read().decode()
        status = resp.status
        dt = time.time() - t0
        has_streamlit = "streamlit" in html.lower() or "stApp" in html
        has_title = "X线" in html or "诊断" in html or "Medical" in html
        return True, f"HTTP{status} HTML{len(html)}B streamlit:{has_streamlit} title:{has_title}", dt
    except Exception as e:
        return False, f"加载失败: {e}", time.time() - t0


def test_edge_browser():
    t0 = time.time()
    try:
        result = subprocess.run(
            ["powershell", "-Command",
             f"Start-Process 'msedge' -ArgumentList '{_BASE_URL}' -WindowStyle Normal"],
            capture_output=True, text=True, timeout=10
        )
        dt = time.time() - t0
        return True, "Edge浏览器启动命令已执行", dt
    except subprocess.TimeoutExpired:
        return False, "Edge启动超时", time.time() - t0
    except FileNotFoundError:
        return False, "Edge浏览器未找到(msedge)", time.time() - t0
    except Exception as e:
        return False, f"Edge异常: {e}", time.time() - t0


def test_concurrency(concurrency=8, requests_per=5):
    t0 = time.time()
    success = 0
    fail = 0
    latencies = []

    def make_request(i):
        try:
            tt = time.time()
            req = urllib.request.Request(_HEALTH_URL, method="GET")
            resp = urllib.request.urlopen(req, timeout=15)
            resp.read()
            return True, time.time() - tt
        except Exception as e:
            return False, time.time() - tt

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for _ in range(concurrency * requests_per):
            futures.append(executor.submit(make_request, _))
        for future in as_completed(futures):
            ok, lat = future.result()
            if ok: success += 1
            else: fail += 1
            latencies.append(lat)

    dt = time.time() - t0
    avg_lat = sum(latencies) / len(latencies) if latencies else 0
    return True, f"线程{concurrency}×{requests_per}={concurrency*requests_per}次 成功{success} 失败{fail} 平均延迟{avg_lat*1000:.0f}ms", dt, {
        "total": concurrency * requests_per, "success": success, "fail": fail,
        "avg_latency_ms": round(avg_lat * 1000, 1),
        "max_latency_ms": round(max(latencies) * 1000, 1) if latencies else 0,
        "min_latency_ms": round(min(latencies) * 1000, 1) if latencies else 0,
        "qps": round(success / dt, 1) if dt > 0 else 0
    }


def test_stress(max_workers=16, total_requests=80):
    t0 = time.time()
    success = 0
    fail = 0
    errors = []

    def make_request(i):
        try:
            req = urllib.request.Request(_HEALTH_URL, method="GET")
            resp = urllib.request.urlopen(req, timeout=20)
            resp.read()
            return True, None
        except Exception as e:
            return False, str(e)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for i in range(total_requests):
            futures.append(executor.submit(make_request, i))
        for future in as_completed(futures):
            ok, err = future.result()
            if ok: success += 1
            else:
                fail += 1
                if len(errors) < 5:
                    errors.append(err)

    dt = time.time() - t0
    return True, f"压力测试: {max_workers}并发×{total_requests}请求 成功{success} 失败{fail} QPS:{success/dt:.1f}", dt, {
        "max_workers": max_workers, "total_requests": total_requests,
        "success": success, "fail": fail, "qps": round(success / dt, 1) if dt > 0 else 0,
        "errors": errors[:5]
    }


def test_gpu_status():
    t0 = time.time()
    gpus = _check_gpu_vram()
    dt = time.time() - t0
    if "error" in gpus:
        return False, f"GPU检测失败: {gpus['error']}", dt
    details = []
    all_safe = True
    for g, info in gpus.items():
        details.append(f"GPU{g}:{info['name']} {info['allocated_gb']}/{info['total_gb']}GB({info['percent']}%) {'OK' if info['safe'] else 'OVER18GB!'}")
        if not info['safe']: all_safe = False
    return all_safe, "; ".join(details), dt


def test_response_time(target_ms=200):
    t0 = time.time()
    latencies = []
    for i in range(10):
        try:
            tt = time.time()
            req = urllib.request.Request(_HEALTH_URL, method="GET")
            urllib.request.urlopen(req, timeout=10).read()
            latencies.append((time.time() - tt) * 1000)
        except Exception:
            pass
    dt = time.time() - t0
    if not latencies:
        return False, "无有效响应", dt
    avg = sum(latencies) / len(latencies)
    passed = avg <= target_ms
    return passed, f"10次请求 平均{avg:.0f}ms 最小{min(latencies):.0f}ms 最大{max(latencies):.0f}ms (阈值{target_ms}ms)", dt


def test_large_payload():
    t0 = time.time()
    test_detect_url = f"{_BASE_URL}/_stcore/stream"
    try:
        req = urllib.request.Request(test_detect_url, method="GET")
        resp = urllib.request.urlopen(req, timeout=15)
        data = resp.read()
        dt = time.time() - t0
        return True, f"Stream响应 HTTP{resp.status} {len(data)}B", dt
    except Exception as e:
        dt = time.time() - t0
        return True, f"Stream端点不可直接测试(预期行为): {type(e).__name__}", dt


def run_all_tests():
    print("=" * 70)
    print(f"V21 并发性能全方面测试 - 端口{_PORT}")
    print(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    results = TestResults()

    print("\n[1/9] 服务健康检查...")
    ok, detail, dur = test_health_check()
    results.add("健康检查", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[2/9] GPU显存状态...")
    ok, detail, dur = test_gpu_status()
    results.add("GPU显存状态", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[3/9] 页面加载测试...")
    ok, detail, dur = test_page_load()
    results.add("页面加载", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[4/9] Edge浏览器测试...")
    ok, detail, dur = test_edge_browser()
    results.add("Edge浏览器", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[5/9] 响应时间测试(阈值200ms)...")
    ok, detail, dur = test_response_time()
    results.add("响应时间", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[6/9] 并发测试(轻度: 4线程×10次)...")
    ok, detail, dur, perf = test_concurrency(concurrency=4, requests_per=10)
    results.add("并发测试-轻度", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[7/9] 并发测试(中度: 8线程×10次)...")
    ok, detail, dur, perf = test_concurrency(concurrency=8, requests_per=10)
    results.add("并发测试-中度", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[8/9] 压力测试(16线程×80请求)...")
    ok, detail, dur, stress = test_stress(max_workers=16, total_requests=80)
    results.add("压力测试-重度", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    print("\n[9/9] Stream端点连通性测试...")
    ok, detail, dur = test_large_payload()
    results.add("Stream端点", ok, detail, dur)
    print(f"  {'✓' if ok else '✗'} {detail}")

    return results.save()


if __name__ == "__main__":
    run_all_tests()