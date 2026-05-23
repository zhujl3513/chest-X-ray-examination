import sys
import os
import time
import json
import io
import gc
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

_NUM_GPUS = torch.cuda.device_count()
_MAIN_GPU = 1 if _NUM_GPUS >= 2 else 0
YOLO_BEST = _PROJECT_ROOT / "runs/detect/yolo11l_7class_weakboost_refine4_896_20260520_r12/weights/best.pt"
IMGSZ = 896
CONF = 0.12
IOU = 0.45

CLASS_MAP = {
    0: ("气胸", "Pneumothorax", ""),
    1: ("肺不张", "Atelectasis", ""),
    2: ("结节/肿块", "Nodule/Mass", ""),
    3: ("心影增大", "Cardiomegaly", ""),
    4: ("肺实变", "Consolidation", ""),
    5: ("胸腔积液", "Pleural effusion", ""),
    6: ("胸膜增厚", "Pleural thickening", ""),
}

app = FastAPI(title="Chest X-ray Detection API", version="v17.6")
_model = None
_startup_time = None
_request_count = 0
_total_inference_ms = 0.0


@app.on_event("startup")
async def load_model():
    global _model, _startup_time
    from ultralytics import YOLO
    torch.cuda.set_device(_MAIN_GPU)
    torch.cuda.empty_cache()
    print(f"[Server] Loading YOLO from {YOLO_BEST} on GPU{_MAIN_GPU}")
    _model = YOLO(str(YOLO_BEST))
    _startup_time = time.time()
    print(f"[Server] Ready. GPU: {torch.cuda.get_device_name(_MAIN_GPU)}")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "gpu": torch.cuda.get_device_name(_MAIN_GPU) if torch.cuda.is_available() else "N/A",
        "uptime_s": round(time.time() - _startup_time, 1) if _startup_time else 0,
        "requests_served": _request_count,
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    global _request_count, _total_inference_ms
    _request_count += 1
    t0 = time.time()

    if file.content_type and file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(400, f"Unsupported content type: {file.content_type}")

    contents = await file.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 20MB)")

    try:
        img = Image.open(io.BytesIO(contents))
        img = img.convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image file")

    torch.cuda.set_device(_MAIN_GPU)
    torch.cuda.empty_cache()
    results = _model.predict(source=img, imgsz=IMGSZ, conf=CONF, iou=IOU, device=f"cuda:{_MAIN_GPU}", verbose=False)

    dets = []
    img_w, img_h = 1, 1
    if results and results[0].orig_shape:
        img_h, img_w = results[0].orig_shape[:2]

    if results and results[0].boxes is not None and len(results[0].boxes) > 0:
        for b in results[0].boxes:
            cid, cf = int(b.cls[0].item()), float(b.conf[0].item())
            xy = b.xyxy[0].cpu().numpy().tolist()
            cn, en, _ = CLASS_MAP.get(cid, (f"cls_{cid}", f"cls_{cid}", ""))
            bw, bh = xy[2] - xy[0], xy[3] - xy[1]
            pixel_area = bw * bh
            img_ratio = pixel_area / (img_w * img_h) if (img_w * img_h) > 0 else 0
            est_area_cm2 = img_ratio * 1500
            dets.append({
                "class_cn": cn, "class_en": en, "confidence": round(cf, 4),
                "bbox": [round(v, 1) for v in xy],
                "pixel_area": int(pixel_area),
                "img_ratio": round(img_ratio, 6),
                "est_area_cm2": round(est_area_cm2, 1),
            })

    elapsed_ms = (time.time() - t0) * 1000
    _total_inference_ms += elapsed_ms

    del results
    torch.cuda.empty_cache()
    gc.collect()

    return {
        "detections": dets,
        "count": len(dets),
        "image_size": [img_w, img_h],
        "inference_ms": round(elapsed_ms, 1),
        "model": "yolo11l_7class_weakboost",
    }


@app.get("/stats")
async def stats():
    avg_latency = _total_inference_ms / max(_request_count, 1)
    return {
        "requests_total": _request_count,
        "avg_latency_ms": round(avg_latency, 1),
        "uptime_s": round(time.time() - _startup_time, 1) if _startup_time else 0,
        "gpu": torch.cuda.get_device_name(_MAIN_GPU) if torch.cuda.is_available() else "N/A",
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"[Server] Starting on port {port}, GPU{_MAIN_GPU}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")