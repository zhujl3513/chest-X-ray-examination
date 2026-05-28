"""YOLO检测服务综合性能测试编排器 - CPU & GPU"""
import subprocess
import json
import os
import sys
import time
import psutil
import csv
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = PROJECT_ROOT / "并发测试"
IMAGE_DIR = Path("E:/biyesheji/runs/detect_rf_detr/gpu0_rfdetr_m2detr_polish_960_20260517_r1/saved_train_images/source")
PYTHON_EXE = str(PROJECT_ROOT / "venv" / "Scripts" / "python.exe")
LOCUSTFILE = str(Path(__file__).resolve().parent / "locustfile_yolo.py")
SERVER_SCRIPT = str(Path(__file__).resolve().parent / "yolo_detection_server.py")


def run_server(device="cpu", port=8502):
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{PROJECT_ROOT}\\ultralytics;{PROJECT_ROOT}"
    env["PORT"] = str(port)
    env["YOLO_DEVICE"] = device
    proc = subprocess.Popen(
        [PYTHON_EXE, "-u", SERVER_SCRIPT],
        env=env, cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    for _ in range(30):
        try:
            import urllib.request
            resp = urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            if resp.status == 200:
                data = json.loads(resp.read())
                print(f"  Server ready on {data['device']} :{port}")
                return proc
        except Exception:
            time.sleep(2)
    proc.kill()
    raise RuntimeError(f"Server failed to start on port {port}")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def run_locust(users, spawn_rate, duration, host, csv_prefix, label=""):

    cmd = [
        PYTHON_EXE, "-m", "locust", "-f", LOCUSTFILE,
        "--headless",
        "-u", str(users), "-r", str(spawn_rate),
        "-t", f"{duration}s",
        "--host", host,
        "--csv", csv_prefix
    ]
    print(f"  [{label}] Locust: {users} users, {spawn_rate}/s, {duration}s")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=duration + 60)
    return result.stdout, result.stderr


def parse_locust_csv(csv_prefix):

    stats_path = f"{csv_prefix}_stats.csv"
    failures_path = f"{csv_prefix}_failures.csv"
    if not os.path.exists(stats_path):
        return None, None
    stats = {}
    with open(stats_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Type") == "Aggregated" or row.get("Name") == "Aggregated":
                continue
            name = row.get("Name", row.get("Type", "unknown"))
            stats[name] = row
    failures = []
    if os.path.exists(failures_path):
        with open(failures_path, newline='') as f:
            reader = csv.DictReader(f)
            failures = list(reader)
    agg = {}
    if os.path.exists(stats_path):
        with open(stats_path, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("Type") == "Aggregated" or row.get("Name") == "Aggregated":
                    agg = row
                    break
    return agg, failures


def benchmark_test(host, output_dir):

    print("\n" + "="*60)
    print("PHASE 1: Benchmark Test (1 user, 60s)")
    print("="*60)
    prefix = str(output_dir / "benchmark")
    out, err = run_locust(1, 1, 60, host, prefix, "BENCHMARK")
    agg, failures = parse_locust_csv(prefix)
    if agg:
        return {
            "total_requests": int(float(agg.get("Request Count", 0))),
            "failures": int(float(agg.get("Failure Count", 0))),
            "avg_ms": float(agg.get("Average Response Time", 0)),
            "min_ms": float(agg.get("Min Response Time", 0)),
            "max_ms": float(agg.get("Max Response Time", 0)),
            "p50_ms": float(agg.get("50%", 0)),
            "p95_ms": float(agg.get("95%", 0)),
            "p99_ms": float(agg.get("99%", 0)),
            "rps": float(agg.get("Requests/s", 0)),
        }
    return {"error": "No benchmark data"}


def stress_test(host, output_dir):

    print("\n" + "="*60)
    print("PHASE 2: Stress Test (step load to find breaking point)")
    print("="*60)
    results = []
    user_levels = [10, 50, 100, 200, 500, 1000]
    for users in user_levels:
        print(f"\n  --- Stress: {users} users ---")
        prefix = str(output_dir / f"stress_{users}u")
        out, err = run_locust(users, max(5, users//10), 60, host, prefix, f"STRESS-{users}")
        agg, failures = parse_locust_csv(prefix)
        if agg:
            r = {
                "users": users,
                "total_requests": int(float(agg.get("Request Count", 0))),
                "failures": int(float(agg.get("Failure Count", 0))),
                "failure_rate_pct": round(float(agg.get("Failure Count", 0)) / max(1, float(agg.get("Request Count", 1))) * 100, 2),
                "avg_ms": float(agg.get("Average Response Time", 0)),
                "p50_ms": float(agg.get("50%", 0)),
                "p95_ms": float(agg.get("95%", 0)),
                "p99_ms": float(agg.get("99%", 0)),
                "rps": float(agg.get("Requests/s", 0)),
            }
        else:
            r = {"users": users, "error": "No data (server crashed?)"}
        if failures:
            r["failure_reasons"] = list(set(f.get("Occurrences", "") for f in failures))
        results.append(r)
        print(f"    RPS={r.get('rps',0):.1f}, P50={r.get('p50_ms',0):.0f}ms, P99={r.get('p99_ms',0):.0f}ms, Fail={r.get('failure_rate_pct',0)}%")
        if agg and int(float(agg.get("Failure Count", 0))) > int(float(agg.get("Request Count", 0))) * 0.5:
            print(f"    *** FAILURE RATE TOO HIGH, stopping stress test ***")
            break
        time.sleep(3)
    return results


def capacity_test(host, output_dir):

    print("\n" + "="*60)
    print("PHASE 3: Capacity Test (fine-grained stepped load)")
    print("="*60)
    results = []
    step_levels = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    prev_rps = 0
    plateau_count = 0
    for users in step_levels:
        print(f"\n  --- Capacity: {users} users ---")
        prefix = str(output_dir / f"capacity_{users}u")
        out, err = run_locust(users, max(2, users//5), 30, host, prefix, f"CAP-{users}")
        agg, failures = parse_locust_csv(prefix)
        if agg:
            rps = float(agg.get("Requests/s", 0))
            r = {
                "users": users,
                "total_requests": int(float(agg.get("Request Count", 0))),
                "failures": int(float(agg.get("Failure Count", 0))),
                "avg_ms": float(agg.get("Average Response Time", 0)),
                "p50_ms": float(agg.get("50%", 0)),
                "p95_ms": float(agg.get("95%", 0)),
                "p99_ms": float(agg.get("99%", 0)),
                "rps": rps,
            }
        else:
            r = {"users": users, "error": "No data"}
            rps = 0
        results.append(r)
        print(f"    RPS={rps:.1f}, P50={r.get('p50_ms',0):.0f}ms")
        if rps <= prev_rps * 1.02:
            plateau_count += 1
        else:
            plateau_count = 0
        prev_rps = rps
        if plateau_count >= 3:
            print(f"    *** Throughput plateau detected, capacity limit reached ***")
            break
        time.sleep(2)
    return results


def soak_test(host, output_dir, duration=600):

    print("\n" + "="*60)
    print(f"PHASE 4: Soak/Endurance Test ({duration}s, 20 users)")
    print("="*60)
    prefix = str(output_dir / "soak")
    out, err = run_locust(20, 5, duration, host, prefix, f"SOAK-{duration}s")
    agg, failures = parse_locust_csv(prefix)
    if agg:
        return {
            "duration_s": duration,
            "total_requests": int(float(agg.get("Request Count", 0))),
            "failures": int(float(agg.get("Failure Count", 0))),
            "failure_rate_pct": round(float(agg.get("Failure Count", 0)) / max(1, float(agg.get("Request Count", 1))) * 100, 2),
            "avg_ms": float(agg.get("Average Response Time", 0)),
            "p50_ms": float(agg.get("50%", 0)),
            "p95_ms": float(agg.get("95%", 0)),
            "p99_ms": float(agg.get("99%", 0)),
            "rps": float(agg.get("Requests/s", 0)),
        }
    return {"error": "No soak data"}


def check_gpu_status():
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip()
    except Exception:
        return "nvidia-smi not available"


def run_full_test_suite(device="cpu", port=8502):

    output_dir = TEST_DIR / (f"后端{'GPU' if device != 'cpu' else 'CPU'}")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {
        "test_time": timestamp,
        "device": device,
        "python_exe": PYTHON_EXE,
        "image_dir": str(IMAGE_DIR),
        "image_count": len(list(IMAGE_DIR.glob("*"))) if IMAGE_DIR.exists() else 0,
        "gpu_status": check_gpu_status(),
        "phases": {}
    }

    print(f"\n{'#'*60}")
    print(f"# YOLO Detection Backend Performance Test Suite")
    print(f"# Device: {device}")
    print(f"# Time: {timestamp}")
    print(f"{'#'*60}")

    server_proc = None
    try:
        print("\n[START] Launching YOLO detection server...")
        server_proc = run_server(device, port)
        host = f"http://localhost:{port}"
        time.sleep(3)

        report["phases"]["benchmark"] = benchmark_test(host, output_dir)
        time.sleep(5)

        report["phases"]["stress"] = stress_test(host, output_dir)
        time.sleep(5)

        report["phases"]["capacity"] = capacity_test(host, output_dir)
        time.sleep(5)

        report["phases"]["soak"] = soak_test(host, output_dir, duration=600)
        time.sleep(3)

    except Exception as e:
        report["error"] = str(e)
        print(f"\n[ERROR] {e}")
    finally:
        if server_proc:
            print("\n[STOP] Shutting down server...")
            stop_server(server_proc)

    report_path = output_dir / f"full_report_{timestamp}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Report saved: {report_path}")

    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu0", "gpu1", "cuda:0", "cuda:1"])
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()

    run_full_test_suite(args.device, args.port)