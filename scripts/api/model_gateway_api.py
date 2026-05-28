from __future__ import annotations

import gc
import io
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ULTRALYTICS_ROOT = PROJECT_ROOT / "ultralytics"
if str(ULTRALYTICS_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRALYTICS_ROOT))

DEFAULT_MODEL = PROJECT_ROOT / "runs/detect/pipeline_s3_14class_transfer_896_20260522_r12/weights/best.pt"
MODEL_PATH = Path(os.environ.get("BIYESHEJI_API_YOLO_MODEL", str(DEFAULT_MODEL)))
API_DEVICE = os.environ.get("BIYESHEJI_API_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
API_IMGSZ = int(os.environ.get("BIYESHEJI_API_IMGSZ", "896"))
API_CONF = float(os.environ.get("BIYESHEJI_API_CONF", "0.45"))
API_IOU = float(os.environ.get("BIYESHEJI_API_IOU", "0.60"))
LM_STUDIO_BASE_URL = os.environ.get("BIYESHEJI_API_LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_API_KEY = os.environ.get("LM_STUDIO_API_KEY", "sk-lm-studio")
LM_STUDIO_MODEL = os.environ.get("BIYESHEJI_API_CHAT_MODEL", "qwen3.6-35b-a3b-apex")
LM_STUDIO_CHAT_TIMEOUT = float(os.environ.get("BIYESHEJI_API_CHAT_TIMEOUT", "120"))
LM_STUDIO_CHAT_MAX_TOKENS = int(os.environ.get("BIYESHEJI_API_CHAT_MAX_TOKENS", "1536"))
ENABLE_LM_STUDIO_CHAT = os.environ.get("BIYESHEJI_API_ENABLE_LM_STUDIO_CHAT", "1").lower() in {"1", "true", "yes"}

DISEASE_CLASSES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity",
    "Nodule/Mass", "Other lesion", "Pleural effusion", "Pleural thickening",
    "Pneumothorax", "Pulmonary fibrosis",
]

DISEASE_CN = {
    "Aortic enlargement": "主动脉增宽",
    "Atelectasis": "肺不张",
    "Calcification": "钙化",
    "Cardiomegaly": "心脏增大",
    "Consolidation": "肺实变",
    "ILD": "间质性肺病",
    "Infiltration": "浸润",
    "Lung Opacity": "肺阴影",
    "Nodule/Mass": "结节/肿块",
    "Other lesion": "其他病变",
    "Pleural effusion": "胸腔积液",
    "Pleural thickening": "胸膜增厚",
    "Pneumothorax": "气胸",
    "Pulmonary fibrosis": "肺纤维化",
}

MEDICAL_KNOWLEDGE = {
    "气胸": "气胸常见影像表现为胸膜线外肺纹理消失，需结合压缩程度判断是否需要穿刺或胸腔闭式引流。",
    "肺不张": "肺不张常见肺容积减小、密度增高和邻近结构牵拉，建议进一步排查气道阻塞、痰栓或压迫因素。",
    "胸腔积液": "胸腔积液常表现为肋膈角变钝或弧形液体影，需结合心衰、感染、肿瘤等病因综合评估。",
    "肺实变": "肺实变常提示肺泡腔被渗出物填充，可见片状高密度影和含气支气管征，感染是常见原因。",
    "结节": "肺结节或肿块需要结合大小、边界、钙化、增长速度和高危因素判断良恶性风险。",
    "心影增大": "心影增大提示心脏扩大或心包积液可能，建议结合心脏超声、心电图和临床症状进一步判断。",
    "钙化": "钙化多与陈旧炎症、肉芽肿或血管壁钙化有关，但不典型钙化结节仍需结合CT随访。",
    "胸膜增厚": "胸膜增厚可见于陈旧性胸膜炎、结核或外伤后改变，若新发或进展需进一步检查。",
    "肺纤维化": "肺纤维化常表现为网格影、蜂窝影或牵拉性支气管扩张，建议结合HRCT和肺功能评估。",
}

app = FastAPI(
    title="CXR AI Model Gateway",
    version="2026.05.27",
    description="Chest X-ray detection and report API for the Streamlit frontend and WeChat mini program.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_started_at = time.time()
_request_count = 0


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO

        if not MODEL_PATH.exists():
            raise RuntimeError(f"YOLO model not found: {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
    return _model


def _read_image(content: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file") from exc


def _detections_from_results(results, image_size: tuple[int, int]) -> list[dict[str, Any]]:
    image_w, image_h = image_size
    detections: list[dict[str, Any]] = []
    if not results or results[0].boxes is None:
        return detections
    for idx, box in enumerate(results[0].boxes):
        conf = float(box.conf[0].item()) if hasattr(box, "conf") else 0.0
        cls_id = int(box.cls[0].item()) if hasattr(box, "cls") else 0
        class_en = DISEASE_CLASSES[cls_id] if cls_id < len(DISEASE_CLASSES) else f"cls_{cls_id}"
        class_cn = DISEASE_CN.get(class_en, class_en)
        xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
        x1, y1, x2, y2 = [round(float(v), 1) for v in xyxy]
        area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
        image_area = max(float(image_w * image_h), 1.0)
        detections.append(
            {
                "id": idx + 1,
                "class_id": cls_id,
                "class_en": class_en,
                "class_cn": class_cn,
                "confidence": round(conf, 5),
                "confidence_pct": f"{conf * 100:.1f}%",
                "bbox": [x1, y1, x2, y2],
                "pixel_area": int(area),
                "image_ratio": round(area / image_area, 6),
            }
        )
    return detections


def _run_detection(image: Image.Image, conf: float, iou: float, imgsz: int) -> tuple[list[dict[str, Any]], float]:
    global _request_count
    t0 = time.time()
    model = _get_model()
    device = API_DEVICE
    if torch.cuda.is_available() and device.startswith("cuda"):
        try:
            torch.cuda.set_device(int(device.split(":")[-1]))
        except Exception:
            pass
    results = model.predict(source=image, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
    detections = _detections_from_results(results, image.size)
    elapsed_ms = (time.time() - t0) * 1000
    _request_count += 1
    try:
        del results
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    except Exception:
        pass
    return detections, elapsed_ms


def _make_summary(detections: list[dict[str, Any]], patient_name: str) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not detections:
        finding = "未检出达到当前阈值的可靠病灶框。"
    else:
        items = "、".join(f"{d['class_cn']}({d['confidence_pct']})" for d in detections[:8])
        finding = f"检出 {len(detections)} 处候选病灶：{items}。"
    return (
        f"# 胸部X线AI辅助分析摘要\n\n"
        f"- 生成时间：{now}\n"
        f"- 患者：{patient_name or '未填写'}\n"
        f"- 模型：{MODEL_PATH.name}\n"
        f"- 结论摘要：{finding}\n\n"
        f"本结果仅供教学、科研和辅助参考，不能替代临床医生诊断。"
    )


def _fallback_chat_response(question: str, detections: list[dict[str, Any]] | None = None) -> str:
    question = question.strip()
    matched = [key for key in MEDICAL_KNOWLEDGE if key in question]
    parts = []
    for item in matched[:4]:
        parts.append(f"{item}：{MEDICAL_KNOWLEDGE[item]}")
    if detections:
        names = []
        for det in detections:
            name = det.get("class_cn") or det.get("class") or det.get("class_en")
            if name and name not in names:
                names.append(name)
        if names:
            parts.append(f"结合当前检测结果，系统关注的异常包括：{'、'.join(names[:8])}。")
    if not parts:
        parts.append("请结合胸部X线影像表现、症状、体征、实验室检查和必要时CT检查综合判断。")
    parts.append("以上内容仅供教学、科研和辅助参考，不能替代临床医生诊断。")
    return "\n\n".join(parts)


def _chat_with_lm_studio(question: str, history: list[dict[str, Any]], detections: list[dict[str, Any]]) -> str:
    from openai import OpenAI

    det_text = "无近期检测结果"
    if detections:
        det_items = []
        for det in detections[:10]:
            name = det.get("class_cn") or det.get("class_en") or det.get("class") or "未知异常"
            conf = det.get("confidence_pct") or det.get("confidence") or ""
            det_items.append(f"{name}({conf})")
        det_text = "、".join(det_items)

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "你是胸部X线辅助诊断系统的医学问答助手。回答必须使用中文，"
                "围绕影像学表现、可能病因、下一步检查和就医建议展开。"
                "不得给出替代临床医生的最终诊断，必须包含辅助参考免责声明。"
            ),
        },
        {"role": "user", "content": f"近期检测结果：{det_text}\n用户问题：{question}"},
    ]
    for msg in history[-6:]:
        role = msg.get("role", "user")
        content = str(msg.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:1200]})

    client = OpenAI(base_url=LM_STUDIO_BASE_URL, api_key=LM_STUDIO_API_KEY, timeout=LM_STUDIO_CHAT_TIMEOUT)
    resp = client.chat.completions.create(
        model=LM_STUDIO_MODEL,
        messages=messages,
        max_tokens=LM_STUDIO_CHAT_MAX_TOKENS,
        temperature=0.35,
        top_p=0.9,
    )
    answer = (resp.choices[0].message.content or "").strip()
    if not answer:
        raise RuntimeError("LM Studio returned empty answer")
    if "免责声明" not in answer and "不能替代" not in answer:
        answer += "\n\n免责声明：以上内容仅供教学、科研和辅助参考，不能替代临床医生诊断。"
    return answer


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_path": str(MODEL_PATH),
        "device": API_DEVICE,
        "imgsz": API_IMGSZ,
        "conf": API_CONF,
        "iou": API_IOU,
        "chat_model": LM_STUDIO_MODEL,
        "lm_studio_chat_enabled": ENABLE_LM_STUDIO_CHAT,
        "uptime_s": round(time.time() - _started_at, 1),
        "requests": _request_count,
        "cuda_available": torch.cuda.is_available(),
    }


@app.post("/detect")
async def detect(
    image: UploadFile = File(...),
    conf: float = Form(API_CONF),
    iou: float = Form(API_IOU),
    imgsz: int = Form(API_IMGSZ),
):
    if image.content_type and image.content_type not in {"image/jpeg", "image/png", "image/jpg", "image/webp"}:
        raise HTTPException(status_code=400, detail=f"Unsupported image type: {image.content_type}")
    content = await image.read()
    if len(content) > 30 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image is larger than 30MB")
    pil_image = _read_image(content)
    detections, elapsed_ms = _run_detection(pil_image, conf=conf, iou=iou, imgsz=imgsz)
    return {
        "ok": True,
        "image": {"name": image.filename, "width": pil_image.width, "height": pil_image.height},
        "thresholds": {"conf": conf, "iou": iou, "imgsz": imgsz},
        "detections": detections,
        "detection_count": len(detections),
        "elapsed_ms": round(elapsed_ms, 1),
    }


@app.post("/analyze")
async def analyze(
    image: UploadFile = File(...),
    patient_name: str = Form(""),
    patient_age: str = Form(""),
    patient_gender: str = Form(""),
    symptoms: str = Form(""),
    medical_history: str = Form(""),
    conf: float = Form(API_CONF),
    iou: float = Form(API_IOU),
    imgsz: int = Form(API_IMGSZ),
):
    content = await image.read()
    if len(content) > 30 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image is larger than 30MB")
    pil_image = _read_image(content)
    detections, elapsed_ms = _run_detection(pil_image, conf=conf, iou=iou, imgsz=imgsz)
    return {
        "ok": True,
        "patient": {
            "name": patient_name,
            "age": patient_age,
            "gender": patient_gender,
            "symptoms": symptoms,
            "medical_history": medical_history,
        },
        "image": {"name": image.filename, "width": pil_image.width, "height": pil_image.height},
        "detections": detections,
        "detection_count": len(detections),
        "report_markdown": _make_summary(detections, patient_name),
        "elapsed_ms": round(elapsed_ms, 1),
    }


@app.post("/chat")
def chat(payload: dict[str, Any] = Body(...)):
    question = str(payload.get("question", "")).strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required")
    history = payload.get("history") or []
    detections = payload.get("detections") or []
    if not isinstance(history, list):
        history = []
    if not isinstance(detections, list):
        detections = []

    fallback = False
    error = ""
    try:
        if not ENABLE_LM_STUDIO_CHAT:
            raise RuntimeError("LM Studio chat disabled by BIYESHEJI_API_ENABLE_LM_STUDIO_CHAT")
        answer = _chat_with_lm_studio(question, history, detections)
    except Exception as exc:
        fallback = True
        error = str(exc)
        answer = _fallback_chat_response(question, detections)

    return {
        "ok": True,
        "answer": answer,
        "fallback": fallback,
        "error": error,
        "model": LM_STUDIO_MODEL if not fallback else "local_medical_knowledge",
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("BIYESHEJI_API_PORT", "8530"))
    uvicorn.run(app, host="0.0.0.0", port=port)
