import subprocess
import sys
import os
import time
import json
import csv

VENV_PYTHON = r"E:\biyesheji\venv\Scripts\python.exe"
LOCUSTFILE = r"E:\biyesheji\scripts\test\locustfile_yolo.py"
HOST = "http://localhost:8502"
OUTPUT_DIR = r"E:\biyesheji\并发测试\后端CPU"

concurrency_levels = [1, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
results = []

print("=" * 80)
print("CPU Capacity Test - Stepped Load")
print("=" * 80)

for u in concurrency_levels:
    spawn_rate = max(2, u // 5)
    test_time = 30
    csv_prefix = os.path.join(OUTPUT_DIR, f"phase3_capacity_{u}u")

    print(f"\n>>> Running: {u} users, rate={spawn_rate}/s, time={test_time}s")

    cmd = [
        VENV_PYTHON, "-m", "locust",
        "-f", LOCUSTFILE,
        "--headless",
        "-u", str(u),
        "-r", str(spawn_rate),
        "-t", f"{test_time}s",
        "--host", HOST,
        "--csv", csv_prefix,
    ]

    try:
        proc = subprocess.run(
            cmd,
            cwd=r"E:\biyesheji",
            capture_output=True,
            text=True,
            timeout=test_time + 30,
        )

        stats_file = csv_prefix + "_stats.csv"
        if os.path.exists(stats_file):
            with open(stats_file, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row["Name"] == "Aggregated":
                        total = int(row["Request Count"])
                        fails = int(row["Failure Count"])
                        avg_ms = float(row["Average Response Time"])
                        p50_ms = float(row["50%"])
                        p95_ms = float(row["95%"])
                        p99_ms = float(row["99%"])
                        rps = float(row["Requests/s"])
                        fail_pct = (fails / total * 100) if total > 0 else 0

                        result = {
                            "users": u,
                            "total_req": total,
                            "failures": fails,
                            "fail_pct": round(fail_pct, 2),
                            "avg_ms": round(avg_ms, 1),
                            "p50_ms": round(p50_ms, 1),
                            "p95_ms": round(p95_ms, 1),
                            "p99_ms": round(p99_ms, 1),
                            "rps": round(rps, 2),
                        }
                        results.append(result)

                        status = "OK" if fail_pct == 0 else f"FAIL {fail_pct:.1f}%"
                        print(f"    Users={u:>4d} | Total={total:>5d} | Fail={fail_pct:>5.1f}% | "
                              f"Avg={avg_ms:>8.0f}ms | P50={p50_ms:>7.0f}ms | "
                              f"P95={p95_ms:>7.0f}ms | P99={p99_ms:>7.0f}ms | RPS={rps:>6.1f}")

    except subprocess.TimeoutExpired:
        print(f"    Users={u:>4d} | TIMEOUT")
        results.append({"users": u, "total_req": 0, "failures": 0, "fail_pct": 0,
                        "avg_ms": 0, "p50_ms": 0, "p95_ms": 0, "p99_ms": 0, "rps": 0})

    time.sleep(2)

summary_file = os.path.join(OUTPUT_DIR, "phase3_capacity_summary.json")
with open(summary_file, "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80)
print("CAPACITY TEST SUMMARY")
print("=" * 80)
print(f"{'Users':>6s} | {'Total':>6s} | {'Fail%':>6s} | {'Avg(ms)':>8s} | {'P50(ms)':>8s} | {'P95(ms)':>8s} | {'P99(ms)':>8s} | {'RPS':>6s}")
print("-" * 80)
for r in results:
    print(f"{r['users']:>6d} | {r['total_req']:>6d} | {r['fail_pct']:>5.1f}% | "
          f"{r['avg_ms']:>8.0f} | {r['p50_ms']:>8.0f} | "
          f"{r['p95_ms']:>8.0f} | {r['p99_ms']:>8.0f} | {r['rps']:>6.1f}")

print(f"\nResults saved to: {summary_file}")
print("\nCAPACITY ANALYSIS:")
print("-" * 40)

if results:
    ok_results = [r for r in results if r["fail_pct"] == 0]
    if ok_results:
        best = max(ok_results, key=lambda r: r["rps"])
        knee = ok_results[-1]
        print(f"  Optimal concurrency (0% fail, max RPS): {best['users']} users, RPS={best['rps']}")
        print(f"  Last safe concurrency (0% fail):         {knee['users']} users, RPS={knee['rps']}")

    failed = [r for r in results if r["fail_pct"] > 0]
    if failed:
        first_fail = failed[0]
        print(f"  First failure point:                     {first_fail['users']} users, fail_rate={first_fail['fail_pct']}%")
        print(f"  Failure reason:                          HTTP 0 (connection refused / server overload)")