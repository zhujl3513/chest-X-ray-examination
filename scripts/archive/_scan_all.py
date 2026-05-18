import csv, json, os, re
from pathlib import Path
from datetime import datetime

# Scan all RF-DETR runs
rf_dir = Path(r'E:\biyesheji\runs\detect_rf_detr')
all_runs = sorted(rf_dir.iterdir(), key=lambda x: x.stat().st_mtime if x.is_dir() else 0, reverse=True)

print('=== RF-DETR Runs (按修改时间排序) ===')
for run in all_runs:
    if not run.is_dir():
        continue
    if run.name.startswith('prepared'):
        continue
    mtime = datetime.fromtimestamp(run.stat().st_mtime).strftime('%m-%d %H:%M')
    
    exp = run / 'experiment_summary.json'
    metrics = run / 'metrics.csv'
    status = '???'
    metric_val = '???'
    map50_val = '???'
    
    if exp.exists():
        d = json.loads(exp.read_text())
        status = d.get('status', d.get('stage', 'completed'))
        metric_val = d.get('metric', '')
        # Try to get MAP values
        for k in ['best_mAP50', 'best_mAP50_95', 'best_map50', 'best_map50_95']:
            if k in d and d[k]:
                map50_val = d[k]
                break
        if not map50_val:
            for k in d.keys():
                if 'map' in k.lower() and '50' in k:
                    map50_val = d[k]
                    break
    elif metrics.exists():
        status = 'training'
    
    ckpt_count = len(list(run.glob('*.pth')))
    
    print(f'  [{mtime}] {run.name}')
    print(f'    status={status}  metric={metric_val}  MAP={map50_val}  ckpts={ckpt_count}')
    print()

# Check YOLO detect runs - latest
detect_dir = Path(r'E:\biyesheji\runs\detect')
print('=== Latest YOLO Detect Runs ===')
yolo_runs = sorted([d for d in detect_dir.iterdir() if d.is_dir() and (d / 'results.csv').exists()], 
                    key=lambda x: x.stat().st_mtime, reverse=True)[:10]
for run in yolo_runs:
    mtime = datetime.fromtimestamp(run.stat().st_mtime).strftime('%m-%d %H:%M')
    
    # Read last line of results.csv for latest metrics
    with open(run / 'results.csv') as f:
        rows = list(csv.DictReader(f))
    if rows:
        last = rows[-1]
        m5095 = last.get('metrics/mAP50-95(B)', 'N/A')
        m50 = last.get('metrics/mAP50(B)', 'N/A')
        epoch = last.get('epoch', '')
        
        # Find best
        best_row = max(rows, key=lambda r: float(r.get('metrics/mAP50-95(B)', 0) or 0))
        best_m5095 = best_row.get('metrics/mAP50-95(B)', 'N/A')
        best_epoch = best_row.get('epoch', '')
        
        print(f'  [{mtime}] {run.name}')
        print(f'    epochs={len(rows)}  best_epoch={best_epoch}  best_mAP50-95={best_m5095}')
        print(f'    last_epoch={epoch}  last_mAP50-95={m5095}')

# Also check if any training is currently running
print('\n=== Python Processes ===')
try:
    import subprocess
    result = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV'], 
                          capture_output=True, text=True, shell=True)
    lines = result.stdout.strip().split('\n')
    print(f'  {len(lines)-1} python processes running')
    for line in lines[1:6]:
        parts = line.replace('"','').split(',')
        if len(parts) >= 2:
            print(f'    PID={parts[1]}')
except:
    print('  Could not check processes')

# Check disk
print('\n=== Disk Space ===')
try:
    import shutil
    usage = shutil.disk_usage('E:')
    free_gb = usage.free / 1024**3
    total_gb = usage.total / 1024**3
    print(f'  E: {free_gb:.1f}GB free / {total_gb:.1f}GB total')
except:
    pass