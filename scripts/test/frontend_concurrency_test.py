"""前端性能测试：Playwright多浏览器并发 + Web Vitals测量"""
import asyncio
import json
import time
import os
import sys
import psutil
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = PROJECT_ROOT / "并发测试" / "前端测试"
STREAMLIT_URL = "http://localhost:8501"
IMAGE_DIR = Path("E:/biyesheji/runs/detect_rf_detr/gpu0_rfdetr_m2detr_polish_960_20260517_r1/saved_train_images/source")

async def get_image_paths():
    if IMAGE_DIR.exists():
        return sorted(IMAGE_DIR.glob("*.jpg"))[:20]
    return []


async def run_lighthouse_test(url, output_name):
    """Run Lighthouse performance audit"""
    import subprocess
    output_path = REPORT_DIR / f"{output_name}.json"
    cmd = [
        "npx", "lighthouse", url,
        "--output=json", "--output=html",
        f"--output-path={REPORT_DIR}\\{output_name}",
        "--chrome-flags=--headless --no-sandbox --disable-gpu",
        "--only-categories=performance",
        "--throttling.cpuSlowdownMultiplier=1",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=str(PROJECT_ROOT))
        if Path(f"{REPORT_DIR}\\{output_name}.report.json").exists():
            with open(f"{REPORT_DIR}\\{output_name}.report.json", encoding='utf-8') as f:
                data = json.load(f)
            categories = data.get("categories", {})
            audits = data.get("audits", {})
            return {
                "performance_score": categories.get("performance", {}).get("score", 0) * 100,
                "lcp_ms": audits.get("largest-contentful-paint", {}).get("numericValue", 0),
                "cls": audits.get("cumulative-layout-shift", {}).get("numericValue", 0),
                "tbt_ms": audits.get("total-blocking-time", {}).get("numericValue", 0),
                "si_ms": audits.get("speed-index", {}).get("numericValue", 0),
                "fcp_ms": audits.get("first-contentful-paint", {}).get("numericValue", 0),
            }
    except Exception as e:
        return {"error": str(e)}


async def measure_page_load_metrics(page, label):
    """Measure page load Web Vitals using Performance API"""
    metrics = await page.evaluate("""() => {
        const nav = performance.getEntriesByType('navigation')[0];
        const paint = performance.getEntriesByType('paint');
        const lcpEntry = performance.getEntriesByType('largest-contentful-paint').pop();
        const clsValue = performance.getEntriesByType('layout-shift').reduce((sum, e) => sum + e.value, 0);
        const resources = performance.getEntriesByType('resource');
        const totalResourceSize = resources.reduce((sum, r) => sum + (r.transferSize || 0), 0);
        return {
            domContentLoaded: nav ? nav.domContentLoadedEventEnd - nav.startTime : 0,
            loadComplete: nav ? nav.loadEventEnd - nav.startTime : 0,
            fcp: paint.find(p => p.name === 'first-contentful-paint')?.startTime || 0,
            fcp2: paint.find(p => p.name === 'first-paint')?.startTime || 0,
            lcp: lcpEntry ? lcpEntry.startTime : 0,
            cls: clsValue,
            resourceCount: resources.length,
            totalResourceKB: totalResourceSize / 1024,
        }
    }""")
    return metrics


async def measure_memory():
    process = psutil.Process()
    mem = process.memory_info()
    cpu = process.cpu_percent(interval=0.1)
    return {
        "rss_mb": mem.rss / (1024 * 1024),
        "vms_mb": mem.vms / (1024 * 1024),
        "cpu_pct": cpu,
    }


async def single_browser_test(browser, page_index, results_list):
    """Single browser instance test"""
    from playwright.async_api import async_playwright
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": 1920, "height": 1080})
        page = await context.new_page()
        
        try:
            start = time.time()
            await page.goto(STREAMLIT_URL, wait_until="networkidle", timeout=60000)
            load_time = time.time() - start
            
            metrics = await measure_page_load_metrics(page, f"instance_{page_index}")
            mem_before = await measure_memory()
            
            await asyncio.sleep(2)
            
            mem_after = await measure_memory()
            
            has_sidebar = await page.query_selector('[data-testid="stSidebar"]')
            has_file_uploader = await page.query_selector('input[type="file"]')
            title = await page.title()
            
            result = {
                "instance": page_index,
                "load_time_s": round(load_time, 2),
                "metrics": metrics,
                "memory_before_mb": round(mem_before["rss_mb"], 1),
                "memory_after_mb": round(mem_after["rss_mb"], 1),
                "memory_delta_mb": round(mem_after["rss_mb"] - mem_before["rss_mb"], 1),
                "has_sidebar": has_sidebar is not None,
                "has_file_uploader": has_file_uploader is not None,
                "page_title": title,
                "timestamp": datetime.now().isoformat(),
            }
        except Exception as e:
            result = {"instance": page_index, "error": str(e), "timestamp": datetime.now().isoformat()}
        finally:
            await browser.close()
        
        results_list.append(result)
        return result


async def multi_browser_concurrency_test(num_instances=10):
    results = []
    print(f"\n[MULTI-BROWSER] Starting {num_instances} concurrent browser instances...")
    
    tasks = []
    for i in range(num_instances):
        tasks.append(single_browser_test(None, i, results))
        await asyncio.sleep(0.5)
    
    await asyncio.gather(*tasks)
    
    successful = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    
    if successful:
        avg_load = sum(r["load_time_s"] for r in successful) / len(successful)
        avg_mem = sum(r["memory_after_mb"] for r in successful) / len(successful)
        avg_lcp = sum(r["metrics"].get("lcp", 0) for r in successful) / len(successful) if successful else 0
        avg_fcp = sum(r["metrics"].get("fcp", 0) for r in successful) / len(successful) if successful else 0
        
        lcp_values = sorted([r["metrics"].get("lcp", 0) or 0 for r in successful])
        p50 = lcp_values[len(lcp_values)//2] if lcp_values else 0
        p95 = lcp_values[int(len(lcp_values)*0.95)] if lcp_values else 0
        
        summary = {
            "test_type": "multi_browser_concurrency",
            "total_instances": num_instances,
            "successful": len(successful),
            "failed": len(failed),
            "avg_load_time_s": round(avg_load, 2),
            "avg_memory_mb": round(avg_mem, 1),
            "avg_lcp_ms": round(avg_lcp, 0),
            "avg_fcp_ms": round(avg_fcp, 0),
            "lcp_p50_ms": round(p50, 0),
            "lcp_p95_ms": round(p95, 0),
            "errors": [r["error"] for r in failed],
        }
    else:
        summary = {"test_type": "multi_browser_concurrency", "total_instances": num_instances, "all_failed": True}
    
    return summary, results


async def run_frontend_tests():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    report = {
        "test_time": timestamp,
        "streamlit_url": STREAMLIT_URL,
        "phases": {}
    }
    
    print("=" * 60)
    print("PHASE 1: Multi-Browser Concurrency Test")
    print("=" * 60)
    
    for num in [1, 5, 10, 20]:
        print(f"\n  Testing {num} concurrent browsers...")
        summary, details = await multi_browser_concurrency_test(num)
        report["phases"][f"concurrency_{num}"] = {
            "summary": summary,
            "details": details[:5]
        }
        print(f"    Successful: {summary.get('successful',0)}/{num}")
        print(f"    Avg Load Time: {summary.get('avg_load_time_s',0)}s")
        print(f"    Avg Memory: {summary.get('avg_memory_mb',0)}MB")
        print(f"    Avg LCP: {summary.get('avg_lcp_ms',0)}ms")
        await asyncio.sleep(3)
    
    report_path = REPORT_DIR / f"frontend_test_report_{timestamp}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[DONE] Frontend report saved: {report_path}")
    return report


if __name__ == "__main__":
    asyncio.run(run_frontend_tests())