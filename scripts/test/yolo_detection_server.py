import sys
import os
import time
import io
import random
import threading
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

_ULTRALYTICS_SRC = str(_PROJECT_ROOT / "ultralytics")
if _ULTRALYTICS_SRC not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_SRC)

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from prometheus_client import start_http_server as start_prometheus_server
from PIL import Image
import numpy as np
import cv2
import psutil
import torch

app = FastAPI(title="YOLO Detection Server", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

request_count = Counter("yolo_requests_total", "Total detection requests", ["status"])
request_latency = Histogram("yolo_request_latency_seconds", "Detection latency", buckets=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0])
inference_latency = Histogram("yolo_inference_latency_seconds", "Pure inference latency", buckets=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
active_requests = Gauge("yolo_active_requests", "Currently active requests")
gpu_usage = Gauge("yolo_gpu_usage_percent", "GPU utilization percentage")
gpu_memory = Gauge("yolo_gpu_memory_used_mb", "GPU memory used MB")
cpu_usage = Gauge("yolo_cpu_usage_percent", "CPU utilization percentage")
memory_usage = Gauge("yolo_memory_used_mb", "System memory used MB")

_model = None
_device = "cpu"
_model_path = None
_image_dir = None


def _select_best_device():
    global _device
    forced = os.environ.get("YOLO_DEVICE", "")
    if forced:
        if forced in ("cpu", "cuda:0", "cuda:1"):
            _device = forced
            return _device
        print(f"[SERVER] Unknown YOLO_DEVICE={forced}, auto-selecting")
    if not torch.cuda.is_available():
        _device = "cpu"
        return _device
    best = "cpu"
    min_used = float('inf')
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        used = total - free
        if used < min_used:
            min_used = used
            best = f"cuda:{i}"
    _device = best
    return _device


def _load_model():
    global _model, _model_path
    _model_path = os.environ.get("YOLO_MODEL_PATH", str(_PROJECT_ROOT / "best_yolo11l.pt"))
    if not os.path.exists(_model_path):
        candidates = sorted(_PROJECT_ROOT.glob("runs/detect/*/weights/best.pt"),
                            key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
        if candidates:
            _model_path = str(candidates[0])
        else:
            raise FileNotFoundError(f"No model found at {_model_path}")
    from utils.app_streamlit import _patch_ultralytics_custom_modules
    _patch_ultralytics_custom_modules(enable_custom_arch=False)
    from ultralytics import YOLO
    device = _select_best_device()
    _model = YOLO(str(_model_path))
    _model.to(device)
    print(f"[SERVER] Model loaded: {_model_path} on {device}")


def _update_resource_metrics():
    cpu_usage.set(psutil.cpu_percent(interval=0.5))
    mem = psutil.virtual_memory()
    memory_usage.set(mem.used / (1024 * 1024))
    if torch.cuda.is_available() and _device != "cpu":
        dev_idx = int(_device.split(":")[-1]) if ":" in _device else 0
        try:
            free, total = torch.cuda.mem_get_info(dev_idx)
            used = total - free
            gpu_memory.set(used / (1024 * 1024))
        except Exception:
            gpu_memory.set(0)


@app.on_event("startup")
async def startup():
    _load_model()
    threading.Thread(target=_metrics_collector, daemon=True).start()


def _metrics_collector():
    while True:
        try:
            _update_resource_metrics()
        except Exception:
            pass
        time.sleep(2)


@app.get("/health")
async def health():
    return {"status": "ok", "device": _device, "model": str(_model_path)}


@app.get("/metrics")
async def metrics():
    _update_resource_metrics()
    return JSONResponse(content=generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    if not file.filename or not file.content_type:
        raise HTTPException(400, "No file provided")
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(400, f"Unsupported content type: {file.content_type}")
    start_time = time.time()
    active_requests.inc()
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        img_rgb = image.convert("RGB")
        img_np = np.array(img_rgb)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        infer_start = time.time()
        results = _model(img_bgr, conf=0.55, iou=0.8, verbose=False)
        infer_time = time.time() - infer_start
        detections = []
        if results and len(results) > 0:
            r = results[0]
            boxes = r.boxes
            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    cls_id = int(boxes.cls[i].item())
                    conf = float(boxes.conf[i].item())
                    xyxy = boxes.xyxy[i].tolist()
                    cls_name = r.names.get(cls_id, f"class_{cls_id}")
                    detections.append({"class_id": cls_id, "class_name": cls_name, "confidence": round(conf, 4), "bbox": [round(x, 1) for x in xyxy]})
        total_time = time.time() - start_time
        request_latency.observe(total_time)
        inference_latency.observe(infer_time)
        request_count.labels(status="success").inc()
        return JSONResponse({
            "status": "success",
            "total_time_ms": round(total_time * 1000, 1),
            "inference_time_ms": round(infer_time * 1000, 1),
            "num_detections": len(detections),
            "detections": detections,
            "image_size": list(img_bgr.shape),
            "device": _device,
        })
    except Exception as e:
        request_count.labels(status="error").inc()
        raise HTTPException(500, str(e))
    finally:
        active_requests.dec()


@app.get("/benchmark")
async def benchmark():
    results = []
    device = _device
    img_size = (640, 640)
    for batch in [1, 2, 4, 8]:
        dummy = torch.randn(batch, 3, *img_size, device="cpu")
        if device != "cpu":
            dummy = dummy.to(device)
        latencies = []
        for _ in range(20):
            start = time.time()
            _model(dummy, conf=0.55, iou=0.8, verbose=False)
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()
            latencies.append((time.time() - start) * 1000)
        avg = sum(latencies[5:]) / len(latencies[5:])
        p99 = sorted(latencies[5:])[int(len(latencies[5:]) * 0.99)]
        results.append({"batch_size": batch, "avg_latency_ms": round(avg, 2), "p99_latency_ms": round(p99, 2), "throughput_img_s": round(batch / (avg / 1000), 1)})
    return {"device": device, "results": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8502)), log_level="info")