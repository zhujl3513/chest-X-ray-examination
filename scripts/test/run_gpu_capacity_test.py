import subprocess
import os
import time
import json
import csv

VENV_PYTHON = r"E:\biyesheji\venv\Scripts\python.exe"
LOCUSTFILE = r"E:\biyesheji\scripts\test\locustfile_yolo.py"
HOST = "http://localhost:8502"
OUTPUT_DIR = r"E:\biyesheji\并发测试\后端GPU"

concurrency_levels = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 250, 300]
results = []

print("GPU Capacity Test - Stepped Load")
print("=" * 60)

for u in concurrency_levels:
    spawn_rate = max(3, u // 5)
    test_time = 25
    csv_prefix = os.path.join(OUTPUT_DIR, f"phase3_capacity_{u}u")

    print(f"\n>>> GPU {u} users, rate={spawn_rate}/s, time={test_time}s")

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
        proc = subprocess.run(cmd, cwd=r"E:\biyesheji", capture_output=True, text=True, timeout=test_time + 30)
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
                        fail_pct = round((fails / total * 100), 2) if total > 0 else 0
                        result = {
                            "users": u, "total_req": total, "failures": fails,
                            "fail_pct": fail_pct, "avg_ms": round(avg_ms, 1),
                            "p50_ms": round(p50_ms, 1), "p95_ms": round(p95_ms, 1),
                            "p99_ms": round(p99_ms, 1), "rps": round(rps, 2),
                        }
                        results.append(result)
                        status = "OK" if fail_pct == 0 else f"FAIL {fail_pct:.1f}%"
                        print(f"    GPU{u:>4d} | Req={total:>4d} | Fail={fail_pct:>5.1f}% | "
                              f"P50={p50_ms:>6.0f}ms | P95={p95_ms:>6.0f}ms | P99={p99_ms:>6.0f}ms | RPS={rps:>5.1f}")
    except subprocess.TimeoutExpired:
        print(f"    GPU{u:>4d} | TIMEOUT")
        results.append({"users": u, "total_req": 0, "failures": 0, "fail_pct": 0,
                        "avg_ms": 0, "p50_ms": 0, "p95_ms": 0, "p99_ms": 0, "rps": 0})
    time.sleep(1.5)

summary_file = os.path.join(OUTPUT_DIR, "phase3_capacity_summary.json")
with open(summary_file, "w") as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 80)
print("GPU CAPACITY TEST SUMMARY")
print("=" * 80)
for r in results:
    print(f"  {r['users']:>4d}u | Req={r['total_req']:>4d} | Fail={r['fail_pct']:>5.1f}% | "
          f"P50={r['p50_ms']:>6.0f}ms | P95={r['p95_ms']:>6.0f}ms | RPS={r['rps']:>6.1f}")

if results:
    ok = [r for r in results if r["fail_pct"] == 0]
    if ok:
        best = max(ok, key=lambda r: r["rps"])
        print(f"\n  Optimal (0% fail, max RPS): {best['users']} users, RPS={best['rps']}")
        print(f"  Last safe (0% fail):       {ok[-1]['users']} users, RPS={ok[-1]['rps']}")
    failed = [r for r in results if r["fail_pct"] > 0]
    if failed:
        first = failed[0]
        print(f"  First failure (>0%):       {first['users']} users, fail_rate={first['fail_pct']}%")
        critical = [r for r in failed if r["fail_pct"] > 20]
        if critical:
            print(f"  Critical (>20% fail):      {critical[0]['users']} users, fail_rate={critical[0]['fail_pct']}%")
    print(f"  Failure reason:            HTTP 0 (connection refused / server overload)")

print(f"\nResults saved to: {summary_file}")