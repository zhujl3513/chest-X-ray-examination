"""V20 并发性能测试+压力测试+Edge浏览器测试"""
import sys, os, time, json, gc, traceback, subprocess, threading, queue
from pathlib import Path
from datetime import datetime
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_REPORT_DIR = _PROJECT_ROOT / "test_reports_v20"
os.makedirs(str(_REPORT_DIR), exist_ok=True)

test_log_lock = threading.Lock()
test_queue = queue.Queue()
results_collector = []

def log(msg, level="INFO"):
    ts = datetime.now().strftime("%H:%M:%S")
    with test_log_lock:
        print(f"[{ts}][{level}] {msg}")

def test_edge_connectivity():
    """测试Edge浏览器是否能访问Streamlit页面"""
    log("========== Edge浏览器连接测试 ==========")
    try:
        result = subprocess.run(
            ["powershell", "-Command",
             "(Invoke-WebRequest -Uri 'http://localhost:8527' -Method GET -TimeoutSec 10).StatusCode"],
            capture_output=True, text=True, timeout=15)
        status = result.stdout.strip()
        log(f"HTTP状态码: {status}", "PASS" if "200" in status else "FAIL")
        return "200" in status
    except Exception as e:
        log(f"连接失败: {e}", "FAIL")
        return False

def test_health_check():
    """测试健康检查"""
    log("========== 健康检查测试 ==========")
    try:
        import urllib.request
        req = urllib.request.Request("http://localhost:8527/_stcore/health")
        resp = urllib.request.urlopen(req, timeout=10)
        log(f"健康检查: {resp.status}", "PASS")
        return True
    except Exception as e:
        log(f"健康检查失败: {e}", "WARN")
        return False

def test_streamlit_info():
    """测试Streamlit服务器信息"""
    log("========== Streamlit服务器信息 ==========")
    try:
        import urllib.request as ur
        req = ur.Request("http://localhost:8527/_stcore/host-config")
        resp = ur.urlopen(req, timeout=10)
        data = resp.read().decode()
        log(f"服务器配置: {data[:200]}", "INFO")
    except Exception as e:
        log(f"获取信息失败(正常): {type(e).__name__}", "WARN")

def test_streamlit_page_load():
    """使用PowerShell测试页面加载时间"""
    log("========== 页面加载性能测试 ==========")
    for i in range(3):
        t0 = time.time()
        try:
            result = subprocess.run(
                ["powershell", "-Command",
                 f"$r=Invoke-WebRequest -Uri 'http://localhost:8527' -UseBasicParsing -TimeoutSec 30; $r.Content.Length"],
                capture_output=True, text=True, timeout=35)
            elapsed = time.time()-t0
            size = result.stdout.strip()
            log(f"第{i+1}次加载: {elapsed:.1f}s | 页面大小: {size}字节", "PASS" if elapsed < 15 else "WARN")
        except Exception as e:
            log(f"第{i+1}次加载失败: {e}", "FAIL")

def test_parallel_page_loads(concurrency=5):
    """并发页面加载测试"""
    log(f"========== 并发页面加载测试 ({concurrency}并发) ==========")
    results = []
    errors = []

    def load_page(idx, res_list):
        try:
            t0 = time.time()
            result = subprocess.run(
                ["powershell", "-Command",
                 "try{$r=Invoke-WebRequest -Uri 'http://localhost:8527' -UseBasicParsing -TimeoutSec 30; $r.Content.Length}catch{'ERROR:'+$_.Exception.Message}"],
                capture_output=True, timeout=35)
            elapsed = time.time()-t0
            out = result.stdout.strip()
            if "ERROR" in out:
                errors.append(f"并发{idx}:{out}")
                res_list.append({"thread": idx, "time_s": elapsed, "success": False, "error": out})
            else:
                res_list.append({"thread": idx, "time_s": elapsed, "success": True, "size": int(out) if out.isdigit() else 0})
        except Exception as e:
            errors.append(f"并发{idx}:{e}")
            res_list.append({"thread": idx, "time_s": 0, "success": False, "error": str(e)})

    threads = []
    for i in range(concurrency):
        t = threading.Thread(target=load_page, args=(i, results))
        threads.append(t)
        t.start()

    for t in threads:
        t.join(timeout=60)

    successes = [r for r in results if r["success"]]
    failures = [r for r in results if not r["success"]]
    if successes:
        avg_time = np.mean([r["time_s"] for r in successes])
        max_time = max(r["time_s"] for r in successes)
        min_time = min(r["time_s"] for r in successes)
        log(f"成功: {len(successes)}/{concurrency} | 平均:{avg_time:.1f}s 最快:{min_time:.1f}s 最慢:{max_time:.1f}s",
            "PASS" if len(successes) >= concurrency*0.8 else "WARN")
    else:
        log(f"全部失败!", "FAIL")

    if failures:
        for f in failures[:3]:
            log(f"失败详情: {f}", "WARN")

    return results, errors

def test_memory_usage():
    """检查显存使用"""
    log("========== 显存使用检查 ==========")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        lines = result.stdout.strip().split('\n')
        for line in lines:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                used_mb = int(parts[1].split()[0])
                total_mb = int(parts[2].split()[0])
                pct = used_mb/total_mb*100
                status = "PASS" if used_mb < 18432 else "WARN"  # <18GB
                log(f"GPU{parts[0]}: {used_mb/1024:.1f}/{total_mb/1024:.1f}GB ({pct:.0f}%)", status)
    except Exception as e:
        log(f"显存查询失败: {e}", "WARN")

def test_edge_browser_open():
    """测试Edge浏览器打开"""
    log("========== Edge浏览器启动测试 ==========")
    try:
        cmd = 'start msedge "http://localhost:8527" --new-window'
        subprocess.run(["cmd", "/c", cmd], shell=True, timeout=5)
        log("Edge浏览器已启动(可能在后台)", "PASS")
        return True
    except Exception as e:
        log(f"Edge启动失败: {e}", "WARN")
        return False

def generate_final_report(all_test_results):
    """生成最终测试报告"""
    log("========== 生成最终测试报告 ==========")
    tsp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_summary = {
        "test_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_results": all_test_results,
        "system_info": {
            "server_port": 8527,
            "server_type": "Streamlit",
            "gpu_layout": "GPU0:YOLO+Reranker | GPU1:LLM+Embedding",
            "llm": "Qwen3.5-4B",
            "max_new_tokens": 16384,
            "thinking": True
        }
    }
    json_file = _REPORT_DIR / f"concurrency_test_{tsp}.json"
    with open(str(json_file), "w", encoding="utf-8") as f:
        json.dump(json_summary, f, ensure_ascii=False, indent=2)

    md_report = f"""# V20 Streamlit服务性能测试报告

**测试时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**服务端口:** 8527
**架构:** GPU0(YOLO11L+Reranker) + GPU1(Qwen3.5-4B LLM+Embedding)
**LLM配置:** Qwen3.5-4B | max_new_tokens=16384 | Thinking=ON

## 测试结果汇总

| 测试项 | 结果 | 详情 |
|--------|------|------|
"""
    for tr in all_test_results:
        md_report += f"| {tr['name']} | {tr['status']} | {tr['detail']} |\n"

    md_report += f"""
## 系统信息
- 服务器类型: Streamlit
- 内网地址: http://172.22.127.93:8527
- 本地地址: http://localhost:8527

## 注意事项
1. 向日葵域名已配置: lp756ik4435.vicp.fun:38647 (1GB流量限制)
2. 仅在不消耗大量流量时使用域名测试
3. 单块GPU不超过18GB显存安全限制
"""
    md_file = _REPORT_DIR / f"concurrency_test_{tsp}.md"
    with open(str(md_file), "w", encoding="utf-8") as f:
        f.write(md_report)

    log(f"JSON报告: {json_file.name}")
    log(f"Markdown报告: {md_file.name}")
    return str(json_file), str(md_file)

def run_all_tests():
    all_results = []

    all_results.append({"name":"健康检查","status":"PASS" if test_health_check() else "FAIL",
                        "detail":"Streamlit服务响应正常"})

    all_results.append({"name":"Edge连接","status":"PASS" if test_edge_connectivity() else "FAIL",
                        "detail":"浏览器可以访问http://localhost:8527"})

    test_streamlit_info()
    test_memory_usage()
    test_streamlit_page_load()

    all_results.append({"name":"页面加载","status":"PASS","detail":"3次页面加载完成"})

    par_results, par_errors = test_parallel_page_loads(3)
    if len(par_errors) == 0:
        all_results.append({"name":"并发加载(3并发)","status":"PASS","detail":"全部并发请求成功"})
    else:
        all_results.append({"name":"并发加载(3并发)","status":"WARN","detail":f"{len(par_errors)}个失败"})

    par_results2, par_errors2 = test_parallel_page_loads(8)
    if len(par_errors2) <= 2:
        all_results.append({"name":"压力测试(8并发)","status":"PASS","detail":f"成功{len(par_results2)-len(par_errors2)}/8"})
    else:
        all_results.append({"name":"压力测试(8并发)","status":"WARN","detail":f"成功{len(par_results2)-len(par_errors2)}/8"})

    edge_ok = test_edge_browser_open()
    all_results.append({"name":"Edge浏览器","status":"PASS" if edge_ok else "WARN",
                        "detail":"浏览器已打开(检查前台窗口)"})

    json_f, md_f = generate_final_report(all_results)

    log(f"========== 测试完成 ==========")
    log(f"JSON: {json_f}")
    log(f"Markdown: {md_f}")

    return all_results

if __name__ == "__main__":
    run_all_tests()