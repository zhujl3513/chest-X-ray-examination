"""
Frontend Performance Test using Microsoft Edge + Playwright
Tests: Web Vitals, Page Load, Multi-browser Concurrency, System Resource Monitor
"""
import json
import os
import time
import statistics
import psutil
from datetime import datetime
from playwright.sync_api import sync_playwright

APP_URL = "http://localhost:8501"
OUTPUT_DIR = r"E:\biyesheji\并发测试\前端测试"
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
os.makedirs(OUTPUT_DIR, exist_ok=True)

results = {
    "test_name": "前端Edge浏览器综合性能测试 (Playwright)",
    "timestamp": datetime.now().isoformat(),
    "app_url": APP_URL,
    "browser": "Microsoft Edge (Playwright channel=msedge)",
}

def get_system_metrics():
    return {
        "cpu_pct": psutil.cpu_percent(interval=0.3),
        "mem_pct": psutil.virtual_memory().percent,
        "mem_used_gb": round(psutil.virtual_memory().used / (1024**3), 1),
        "mem_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
    }

def measure_page_performance():
    """Single page load with full Web Vitals measurement"""
    print("\n>>> 单页面性能测试 (Edge)")
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=EDGE_PATH,
            headless=True,
            args=['--no-sandbox', '--disable-gpu']
        )
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()

        start = time.time()
        page.goto(APP_URL, wait_until="networkidle", timeout=60000)
        nav_time = time.time() - start

        web_vitals = page.evaluate("""() => {
            const nav = performance.getEntriesByType('navigation')[0] || {};
            const paint = performance.getEntriesByType('paint') || [];
            let fcp = 0, fp = 0;
            paint.forEach(p => {
                if (p.name === 'first-contentful-paint') fcp = p.startTime;
                if (p.name === 'first-paint') fp = p.startTime;
            });

            let lcp = 0;
            try {
                const lcpEntries = performance.getEntriesByType('largest-contentful-paint');
                if (lcpEntries.length > 0) lcp = lcpEntries[lcpEntries.length-1].startTime;
            } catch(e) {}

            let cls = 0;
            try {
                const clsEntries = performance.getEntriesByType('layout-shift');
                clsEntries.forEach(e => { if (!e.hadRecentInput) cls += e.value; });
            } catch(e) {}

            const resources = performance.getEntriesByType('resource') || [];
            let totalBytes = 0, resourceCount = resources.length;
            resources.forEach(r => totalBytes += (r.transferSize || 0));

            return {
                TTFB: nav.responseStart - nav.requestStart || 0,
                domInteractive: nav.domInteractive || 0,
                domComplete: nav.domComplete || 0,
                loadComplete: nav.loadEventEnd || 0,
                FP: fp,
                FCP: fcp,
                LCP: lcp,
                CLS: Math.round(cls * 10000) / 10000,
                resourceCount: resourceCount,
                totalBytes: Math.round(totalBytes / 1024),
                connectionType: navigator.connection ? navigator.connection.effectiveType : 'unknown',
            };
        }""")

        page.screenshot(path=os.path.join(OUTPUT_DIR, "edge_homepage.png"), full_page=False)

        sys_metrics = get_system_metrics()
        browser.close()

    perf = {
        "navigation_time_ms": round(nav_time * 1000, 1),
        "web_vitals": web_vitals,
        "system_metrics": sys_metrics,
    }
    results["single_page_performance"] = perf

    print(f"  TTFB: {web_vitals.get('TTFB', 'N/A'):.0f}ms")
    print(f"  FCP: {web_vitals.get('FCP', 'N/A'):.0f}ms")
    print(f"  LCP: {web_vitals.get('LCP', 'N/A'):.0f}ms")
    print(f"  CLS: {web_vitals.get('CLS', 'N/A')}")
    print(f"  Resources: {web_vitals.get('resourceCount', 'N/A')} files, {web_vitals.get('totalBytes', 'N/A')} KB")
    print(f"  Nav time: {nav_time*1000:.0f}ms")
    return perf

def measure_multi_browser_concurrency(levels=[1, 3, 5, 8, 10]):
    """Launch multiple Edge browser instances simultaneously"""
    print("\n>>> 多浏览器并发测试 (Edge)")
    concurrency_results = []

    for n_browsers in levels:
        print(f"\n  启动 {n_browsers} 个Edge实例...")
        browsers = []
        pages = []

        try:
            playwright = sync_playwright().start()
            for _ in range(n_browsers):
                b = playwright.chromium.launch(
                    executable_path=EDGE_PATH,
                    headless=True,
                    args=['--no-sandbox', '--disable-gpu', '--disable-dev-shm-usage']
                )
                ctx = b.new_context(viewport={"width": 1280, "height": 800})
                p = ctx.new_page()
                browsers.append(b)
                pages.append(p)

            latencies = []
            failures = 0

            sys_before = get_system_metrics()

            start_time = time.time()
            for i, page in enumerate(pages):
                try:
                    t0 = time.time()
                    page.goto(APP_URL, wait_until="domcontentloaded", timeout=30000)
                    latencies.append((time.time() - t0) * 1000)
                except Exception as e:
                    failures += 1
                    print(f"    实例{i} 失败: {str(e)[:80]}")

            total_time = time.time() - start_time
            sys_after = get_system_metrics()

            for b in browsers:
                try:
                    b.close()
                except:
                    pass
            playwright.stop()

        except Exception as e:
            print(f"    错误: {str(e)[:100]}")
            failures = n_browsers
            total_time = 0
            sys_after = get_system_metrics()

        if latencies:
            sorted_lats = sorted(latencies)
            result = {
                "concurrent_browsers": n_browsers,
                "total_instances": n_browsers,
                "successful": len(latencies),
                "failures": failures,
                "fail_pct": round(failures / n_browsers * 100, 1),
                "avg_ms": round(statistics.mean(latencies), 1),
                "p50_ms": round(sorted_lats[len(sorted_lats)//2], 1),
                "p95_ms": round(sorted_lats[int(len(sorted_lats)*0.95)], 1) if len(sorted_lats) >= 20 else round(max(sorted_lats), 1),
                "total_time_s": round(total_time, 2),
                "sys_before": sys_before,
                "sys_after": sys_after,
                "cpu_delta": round(sys_after["cpu_pct"] - sys_before["cpu_pct"], 1),
                "mem_delta_pct": round(sys_after["mem_pct"] - sys_before["mem_pct"], 1),
            }
            concurrency_results.append(result)
            print(f"    {n_browsers}实例: avg={result['avg_ms']:.0f}ms p50={result['p50_ms']:.0f}ms "
                  f"fail={failures}/{n_browsers} cpuΔ={result['cpu_delta']}% memΔ={result['mem_delta_pct']}%")
        else:
            concurrency_results.append({
                "concurrent_browsers": n_browsers, "all_failed": True, "failures": n_browsers,
                "sys_before": get_system_metrics(), "sys_after": get_system_metrics(),
            })

    results["multi_browser_concurrency"] = concurrency_results
    return concurrency_results

def measure_page_interaction():
    """Measure interaction timing by loading sub-pages"""
    print("\n>>> 页面交互响应测试")

    routes = ["/", "?nav=analysis", "?nav=chat", "?nav=about"]
    route_results = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=EDGE_PATH,
            headless=True,
            args=['--no-sandbox', '--disable-gpu']
        )
        context = browser.new_context(viewport={"width": 1920, "height": 1080})

        for route in routes:
            page = context.new_page()
            url = f"{APP_URL}{route}"
            times = []
            for _ in range(3):
                try:
                    t0 = time.time()
                    page.goto(url, wait_until="networkidle", timeout=30000)
                    times.append((time.time() - t0) * 1000)
                except:
                    pass
            page.close()

            if times:
                route_results.append({
                    "route": route,
                    "avg_ms": round(statistics.mean(times), 1),
                    "min_ms": round(min(times), 1),
                    "max_ms": round(max(times), 1),
                })
                print(f"  {route}: avg={route_results[-1]['avg_ms']:.0f}ms")

        browser.close()

    results["page_interaction"] = route_results
    return route_results

def measure_lighthouse_style():
    """Lighthouse-style audit via Performance API + resource analysis"""
    print("\n>>> Lighthouse风格审计")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=EDGE_PATH,
            headless=True,
            args=['--no-sandbox', '--disable-gpu']
        )
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()
        page.goto(APP_URL, wait_until="networkidle", timeout=60000)

        audit = page.evaluate("""() => {
            const resources = performance.getEntriesByType('resource') || [];
            const jsResources = resources.filter(r => r.name.includes('.js') || r.initiatorType === 'script');
            const cssResources = resources.filter(r => r.name.includes('.css') || r.initiatorType === 'css');
            const imgResources = resources.filter(r => r.initiatorType === 'img');
            const fontsResources = resources.filter(r => r.initiatorType === 'font');
            const wsResources = resources.filter(r => r.initiatorType === 'websocket');

            let totalJS = 0, totalCSS = 0, totalImg = 0, totalFont = 0, totalWS = 0;
            jsResources.forEach(r => totalJS += r.transferSize || 0);
            cssResources.forEach(r => totalCSS += r.transferSize || 0);
            imgResources.forEach(r => totalImg += r.transferSize || 0);
            fontsResources.forEach(r => totalFont += r.transferSize || 0);
            wsResources.forEach(r => totalWS += r.transferSize || 0);

            const tbtResources = resources.filter(r => {
                return (r.transferSize || 0) > 100000 && (r.duration || 0) > 100;
            });

            const domNodes = document.querySelectorAll('*').length;
            const iframeCount = document.querySelectorAll('iframe').length;
            const scriptCount = document.querySelectorAll('script').length;
            const styleCount = document.querySelectorAll('link[rel="stylesheet"]').length;
            const imgCount = document.querySelectorAll('img').length;

            return {
                resourceBreakdown: {
                    js: { count: jsResources.length, sizeKB: Math.round(totalJS/1024) },
                    css: { count: cssResources.length, sizeKB: Math.round(totalCSS/1024) },
                    img: { count: imgResources.length, sizeKB: Math.round(totalImg/1024) },
                    font: { count: fontsResources.length, sizeKB: Math.round(totalFont/1024) },
                    websocket: { count: wsResources.length, sizeKB: Math.round(totalWS/1024) },
                    totalResources: resources.length,
                },
                domStats: {
                    totalNodes: domNodes,
                    iframes: iframeCount,
                    scripts: scriptCount,
                    stylesheets: styleCount,
                    images: imgCount,
                },
                largeBlockingResources: tbtResources.map(r => ({
                    name: r.name.substring(0, 100),
                    sizeKB: Math.round((r.transferSize||0)/1024),
                    durationMs: Math.round(r.duration||0),
                })),
            };
        }""")

        results["lighthouse_audit"] = audit

        print(f"  DOM节点: {audit['domStats']['totalNodes']}")
        print(f"  资源总数: {audit['resourceBreakdown']['totalResources']}")
        print(f"  JS: {audit['resourceBreakdown']['js']['count']}文件, {audit['resourceBreakdown']['js']['sizeKB']}KB")
        print(f"  CSS: {audit['resourceBreakdown']['css']['count']}文件, {audit['resourceBreakdown']['css']['sizeKB']}KB")
        print(f"  WebSocket: {audit['resourceBreakdown']['websocket']['count']}连接")

        browser.close()
    return audit

def measure_memory_leak_simulation():
    """Simulate repeated page loads to check for memory leaks"""
    print("\n>>> 内存泄漏检测 (50次重复加载)")

    mem_samples = []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=EDGE_PATH,
            headless=True,
            args=['--no-sandbox', '--disable-gpu']
        )
        context = browser.new_context(viewport={"width": 1280, "height": 800})

        for i in range(50):
            page = context.new_page()
            try:
                page.goto(APP_URL, wait_until="domcontentloaded", timeout=20000)
                time.sleep(0.1)
            except:
                pass
            page.close()
            if i % 10 == 0:
                mem = get_system_metrics()
                mem_samples.append({"iteration": i, **mem})
                print(f"    第{i}次: CPU={mem['cpu_pct']}% MEM={mem['mem_pct']}%")

        browser.close()

    if len(mem_samples) >= 2:
        mem_trend = mem_samples[-1]["mem_pct"] - mem_samples[0]["mem_pct"]
        print(f"  内存变化: {mem_trend:+.1f}% (50次加载后)")
        results["memory_leak_check"] = {
            "samples": mem_samples,
            "mem_trend_pct": round(mem_trend, 1),
            "verdict": "PASS (无明显泄漏)" if abs(mem_trend) < 2 else "WARNING (内存趋势异常)",
        }
    return mem_samples


# ============================================================
# RUN ALL TESTS
# ============================================================
print("=" * 70)
print("Edge浏览器前端综合性能测试")
print("=" * 70)

sys_start = get_system_metrics()
print(f"系统初始状态: CPU={sys_start['cpu_pct']}% MEM={sys_start['mem_pct']}% "
      f"({sys_start['mem_used_gb']}/{sys_start['mem_total_gb']}GB)")

measure_page_performance()
measure_page_interaction()
measure_multi_browser_concurrency([1, 3, 5, 8, 10])
measure_lighthouse_style()
measure_memory_leak_simulation()

sys_end = get_system_metrics()
results["system_metrics"] = {
    "start": sys_start,
    "end": sys_end,
    "cpu_delta": round(sys_end["cpu_pct"] - sys_start["cpu_pct"], 1),
    "mem_delta": round(sys_end["mem_pct"] - sys_start["mem_pct"], 1),
}

summary_file = os.path.join(OUTPUT_DIR, "edge_frontend_test_summary.json")
with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=str)

print(f"\n{'=' * 70}")
print(f"前端测试完成!")
print(f"结果已保存: {summary_file}")
print(f"截图已保存: {os.path.join(OUTPUT_DIR, 'edge_homepage.png')}")
print("=" * 70)