"""
Frontend Performance Test Script
Tests Streamlit app performance: page load, concurrent access, Web Vitals estimation
"""
import requests
import time
import json
import os
import psutil
import statistics
import concurrent.futures
from datetime import datetime

BASE_URL = "http://localhost:8501"
OUTPUT_DIR = r"E:\biyesheji\并发测试\前端测试"
os.makedirs(OUTPUT_DIR, exist_ok=True)

results = {
    "test_name": "前端综合性能测试",
    "timestamp": datetime.now().isoformat(),
    "base_url": BASE_URL,
    "single_page_tests": [],
    "concurrent_tests": [],
    "web_vitals": {},
    "system_metrics": {},
}

def measure_page_load(url, label, warmup=False):
    """Measure full page load time including Streamlit rendering"""
    if warmup:
        try:
            requests.get(url, timeout=60)
        except:
            pass

    latencies = []
    sizes = []
    status_codes = []

    for i in range(5):
        try:
            start = time.time()
            resp = requests.get(url, timeout=60)
            elapsed = time.time() - start
            latencies.append(elapsed * 1000)
            sizes.append(len(resp.content))
            status_codes.append(resp.status_code)
        except Exception as e:
            latencies.append(-1)
            sizes.append(0)
            status_codes.append(0)

    valid = [l for l in latencies if l > 0]
    if not valid:
        return {"label": label, "error": "全部请求失败"}

    return {
        "label": label,
        "url": url,
        "status_codes": status_codes,
        "avg_ms": round(statistics.mean(valid), 1),
        "min_ms": round(min(valid), 1),
        "max_ms": round(max(valid), 1),
        "p50_ms": round(sorted(valid)[len(valid)//2], 1),
        "p95_ms": round(sorted(valid)[int(len(valid)*0.95)] if len(valid) >= 20 else max(valid), 1),
        "avg_size_kb": round(statistics.mean(sizes) / 1024, 1),
    }

def measure_concurrent_access(label, url, concurrency_levels, requests_per_user=3):
    """Simulate multiple browser tabs accessing the page simultaneously"""
    results_list = []

    for n_users in concurrency_levels:
        print(f"  并发 {n_users} 用户测试 {label}...")

        def single_user():
            latencies = []
            for _ in range(requests_per_user):
                try:
                    start = time.time()
                    resp = requests.get(url, timeout=60)
                    latencies.append((time.time() - start) * 1000)
                except Exception as e:
                    latencies.append(-1)
            return latencies

        start_time = time.time()
        all_latencies = []
        failures = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_users) as executor:
            futures = [executor.submit(single_user) for _ in range(n_users)]
            for f in concurrent.futures.as_completed(futures):
                try:
                    user_lats = f.result()
                    for l in user_lats:
                        if l > 0:
                            all_latencies.append(l)
                        else:
                            failures += 1
                except Exception:
                    failures += requests_per_user

        total_time = time.time() - start_time
        total_req = len(all_latencies) + failures

        if all_latencies:
            sorted_lats = sorted(all_latencies)
            result = {
                "label": label,
                "concurrent_users": n_users,
                "total_requests": total_req,
                "failures": failures,
                "fail_pct": round(failures / total_req * 100, 2) if total_req > 0 else 0,
                "avg_ms": round(statistics.mean(all_latencies), 1),
                "p50_ms": round(sorted_lats[len(sorted_lats)//2], 1),
                "p95_ms": round(sorted_lats[int(len(sorted_lats)*0.95)], 1),
                "p99_ms": round(sorted_lats[int(len(sorted_lats)*0.99)], 1),
                "total_time_s": round(total_time, 2),
                "rps": round(total_req / total_time, 2) if total_time > 0 else 0,
            }
            results_list.append(result)
            avg = result["avg_ms"]
            p50 = result["p50_ms"]
            p95 = result["p95_ms"]
            p99 = result["p99_ms"]
            fr = result["fail_pct"]
            rps = result["rps"]
            print(f"    {n_users}u: avg={avg:.0f}ms p50={p50:.0f}ms p95={p95:.0f}ms p99={p99:.0f}ms fail={fr:.1f}% rps={rps:.1f}")
        else:
            results_list.append({
                "label": label, "concurrent_users": n_users,
                "total_requests": total_req, "failures": failures,
                "fail_pct": 100.0, "avg_ms": 0, "p50_ms": 0,
                "p95_ms": 0, "p99_ms": 0, "total_time_s": total_time, "rps": 0,
            })
            print(f"    {n_users}u: ALL FAILED")

    return results_list

def measure_system_metrics(duration_seconds=5):
    """Capture system CPU and memory during test"""
    cpu_samples = []
    mem_samples = []

    for _ in range(duration_seconds):
        cpu_samples.append(psutil.cpu_percent(interval=0.5))
        mem = psutil.virtual_memory()
        mem_samples.append(mem.percent)
        time.sleep(0.5)

    return {
        "cpu_avg_pct": round(statistics.mean(cpu_samples), 1),
        "cpu_max_pct": round(max(cpu_samples), 1),
        "cpu_min_pct": round(min(cpu_samples), 1),
        "mem_avg_pct": round(statistics.mean(mem_samples), 1),
        "mem_max_pct": round(max(mem_samples), 1),
        "mem_min_pct": round(min(mem_samples), 1),
        "total_memory_gb": round(psutil.virtual_memory().total / (1024**3), 1),
    }

def estimate_web_vitals(home_url):
    """Estimate Web Vitals via network timing"""
    try:
        start = time.time()
        resp = requests.get(home_url, timeout=60, stream=True)
        ttfb = time.time() - start

        content = resp.content
        total_time = time.time() - start

        content_size_kb = len(content) / 1024

        try:
            resp_head = requests.head(home_url, timeout=30)
            server_header = resp_head.headers.get("Server", "unknown")
        except:
            server_header = "unknown"

        return {
            "TTFB_ms (首字节时间)": round(ttfb * 1000, 1),
            "total_load_ms (总加载时间)": round(total_time * 1000, 1),
            "content_size_kb": round(content_size_kb, 1),
            "server": server_header,
            "estimated_FCP_ms": round(ttfb * 1000 * 1.5, 1),
            "estimated_LCP_ms": round(total_time * 1000 * 0.9, 1),
            "note": "Web Vitals 为基于网络时序的估算值，精确值需在真实浏览器中使用 Performance API 测量"
        }
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# TEST 1: Single page load tests
# ============================================================
print("=" * 70)
print("TEST 1: 单页面加载性能测试")
print("=" * 70)

pages = [
    ("主页", f"{BASE_URL}/"),
]
for label, url in pages:
    print(f"\n> 测试 {label}: {url}")
    result = measure_page_load(url, label)
    if "error" not in result:
        print(f"  avg={result['avg_ms']:.0f}ms min={result['min_ms']:.0f}ms max={result['max_ms']:.0f}ms size={result['avg_size_kb']:.1f}KB")
    else:
        print(f"  ERROR: {result['error']}")
    results["single_page_tests"].append(result)

print("\n" + "=" * 70)
print("TEST 2: 前端并发访问测试 (模拟多标签页)")
print("=" * 70)

concurrency_levels = [1, 3, 5, 8, 10, 15, 20]
for label, url in pages:
    print(f"\n> {label}: {url}")
    concurrent_results = measure_concurrent_access(label, url, concurrency_levels)
    results["concurrent_tests"].extend(concurrent_results)

print("\n" + "=" * 70)
print("TEST 3: 系统资源监控")
print("=" * 70)

sys_baseline = measure_system_metrics(5)
print(f"  基线 CPU: avg={sys_baseline['cpu_avg_pct']}% max={sys_baseline['cpu_max_pct']}%")
print(f"  基线 MEM: avg={sys_baseline['mem_avg_pct']}% max={sys_baseline['mem_max_pct']}%")

print("  模拟10并发用户负载中...")
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
    def load_page():
        try:
            requests.get(f"{BASE_URL}/", timeout=30)
        except:
            pass
    futures = [executor.submit(load_page) for _ in range(10)]
    sys_under_load = measure_system_metrics(5)
    for f in futures:
        try: f.result()
        except: pass

results["system_metrics"] = {
    "baseline": sys_baseline,
    "under_10_concurrent_load": sys_under_load,
    "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 1),
}

print(f"  负载下 CPU: avg={sys_under_load['cpu_avg_pct']}% max={sys_under_load['cpu_max_pct']}%")


print("\n" + "=" * 70)
print("TEST 4: Web Vitals 估算")
print("=" * 70)

vitals = estimate_web_vitals(f"{BASE_URL}/")
results["web_vitals"] = vitals
for k, v in vitals.items():
    if k != "note":
        print(f"  {k}: {v}")
print(f"  Note: {vitals.get('note', '')}")

summary_file = os.path.join(OUTPUT_DIR, "frontend_test_summary.json")
with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n{'=' * 70}")
print(f"前端测试完成! 结果已保存至: {summary_file}")
print("=" * 70)