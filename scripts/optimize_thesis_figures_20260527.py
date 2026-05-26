from __future__ import annotations

import json
import math
import re
import shutil
import zipfile
from pathlib import Path

from docx import Document
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance


ROOT = Path(__file__).resolve().parents[1]
SRC_DOCX = ROOT / "毕业设计论文.docx"
OUT_DIR = ROOT / "runs" / "thesis_figures_optimized_20260527"
OUT_DOCX = ROOT / "毕业设计论文_图表优化版_20260527.docx"
TMP_DOCX = OUT_DIR / "_text_updated.docx"

FONT_REG = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT_BOLD = Path(r"C:\Windows\Fonts\msyhbd.ttc")
FONT_MONO = Path(r"C:\Windows\Fonts\consola.ttf")

COLORS = {
    "ink": "#203047",
    "muted": "#5A6B83",
    "line": "#C9D4E3",
    "panel": "#F6F9FC",
    "panel2": "#EEF5FB",
    "blue": "#2F80ED",
    "cyan": "#00A8C8",
    "teal": "#1FA98B",
    "green": "#27AE60",
    "orange": "#F2994A",
    "red": "#EB5757",
    "purple": "#7B61FF",
    "slate": "#34495E",
    "white": "#FFFFFF",
}


def font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    fp = FONT_MONO if mono and FONT_MONO.exists() else (FONT_BOLD if bold and FONT_BOLD.exists() else FONT_REG)
    return ImageFont.truetype(str(fp), size=size)


def hex_to_rgb(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[i : i + 2], 16) for i in (0, 2, 4))


def new_canvas(w: int, h: int, title: str | None = None, subtitle: str | None = None) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w, h), "#FFFFFF")
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(h - 1, 1)
        r = int(250 * (1 - t) + 245 * t)
        g = int(253 * (1 - t) + 248 * t)
        b = int(255 * (1 - t) + 252 * t)
        d.line([(0, y), (w, y)], fill=(r, g, b))
    margin = max(28, int(min(w, h) * 0.035))
    d.rounded_rectangle((margin, margin, w - margin, h - margin), radius=max(18, margin // 2), fill="#FFFFFF", outline="#D9E4EF", width=max(2, w // 1200))
    if title:
        fs = max(28, int(h * 0.045))
        d.text((margin * 1.7, margin * 1.35), title, font=font(fs, True), fill=COLORS["ink"])
        if subtitle:
            d.text((margin * 1.7, margin * 1.35 + fs + 8), subtitle, font=font(max(18, int(fs * 0.48))), fill=COLORS["muted"])
        d.line((margin * 1.7, margin * 1.35 + fs + (34 if subtitle else 18), w - margin * 1.7, margin * 1.35 + fs + (34 if subtitle else 18)), fill="#DCE7F2", width=max(2, w // 1100))
    return img, d


def wrap_text(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont, max_width: int, max_lines: int = 8) -> list[str]:
    lines: list[str] = []
    for raw in re.split(r"\n", text):
        cur = ""
        for ch in raw:
            test = cur + ch
            if draw.textbbox((0, 0), test, font=fnt)[2] <= max_width or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = ch
                if len(lines) >= max_lines:
                    break
        if cur and len(lines) < max_lines:
            lines.append(cur)
        if len(lines) >= max_lines:
            break
    if len(lines) == max_lines and len("".join(lines)) < len(text):
        lines[-1] = lines[-1].rstrip("，。；、") + "..."
    return lines


def card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, body: str = "", color: str = "#2F80ED", icon: str = "", fill: str = "#FFFFFF", lw: int = 3) -> None:
    x1, y1, x2, y2 = box
    r = max(12, int((y2 - y1) * 0.12))
    draw.rounded_rectangle(box, radius=r, fill=fill, outline="#D5E1EF", width=lw)
    draw.rounded_rectangle((x1, y1, x1 + max(10, int((x2 - x1) * 0.035)), y2), radius=r, fill=color)
    if icon:
        draw.text((x1 + 22, y1 + 18), icon, font=font(max(24, int((y2 - y1) * 0.18)), True), fill=color)
        tx = x1 + 74
    else:
        tx = x1 + 28
    title_font = font(max(22, int((y2 - y1) * 0.15)), True)
    body_font = font(max(16, int((y2 - y1) * 0.095)))
    draw.text((tx, y1 + 16), title, font=title_font, fill=COLORS["ink"])
    if body:
        yy = y1 + 24 + max(28, int((y2 - y1) * 0.17))
        for line in wrap_text(draw, body, body_font, x2 - tx - 22, max_lines=4):
            draw.text((tx, yy), line, font=body_font, fill=COLORS["muted"])
            yy += int(body_font.size * 1.28)


def arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = "#7C8FA7", width: int = 4) -> None:
    draw.line((start, end), fill=color, width=width)
    sx, sy = start
    ex, ey = end
    ang = math.atan2(ey - sy, ex - sx)
    size = max(12, width * 4)
    pts = [
        (ex, ey),
        (ex - size * math.cos(ang - math.pi / 6), ey - size * math.sin(ang - math.pi / 6)),
        (ex - size * math.cos(ang + math.pi / 6), ey - size * math.sin(ang + math.pi / 6)),
    ]
    draw.polygon(pts, fill=color)


def save(img: Image.Image, name: str, ext: str = ".png") -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{name}{ext}"
    if ext.lower() in (".jpg", ".jpeg"):
        img.save(p, quality=94, subsampling=0)
    else:
        img.save(p)
    return p


def fig1_problem_chain(size=(1343, 701)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "胸部X线异常检测研究问题链路", "从影像挑战到模型训练、知识增强与系统闭环")
    y = int(h * 0.28)
    ch = int(h * 0.22)
    gap = int(w * 0.026)
    x = int(w * 0.065)
    cw = int((w - 2 * x - 4 * gap) / 5)
    items = [
        ("多源胸片输入", "RSNA / VinDr-CXR / ChestX-ray14 / 自有YOLO标注", COLORS["blue"], "1"),
        ("医学影像难点", "弱边界、小病灶、长尾类别、跨数据集域偏移", COLORS["orange"], "2"),
        ("模型侧改进", "YOLO11-L + MedicalDetect + MedicalSimAM/CBAM", COLORS["teal"], "3"),
        ("训练侧优化", "逐类增量、正样本回放、ARN-IoU、综合早停", COLORS["green"], "4"),
        ("系统化输出", "检测框 + RAG知识库 + LLM结构化报告 + 历史回溯", COLORS["purple"], "5"),
    ]
    centers = []
    for i, (t, b, c, num) in enumerate(items):
        box = (x + i * (cw + gap), y, x + i * (cw + gap) + cw, y + ch)
        card(d, box, t, b, c, num)
        centers.append(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2))
    for i in range(4):
        arrow(d, (x + (i + 1) * cw + i * gap + 6, y + ch // 2), (x + (i + 1) * (cw + gap) - 12, y + ch // 2), "#9AAEC4", max(3, w // 420))
    note_y = int(h * 0.63)
    d.rounded_rectangle((int(w * 0.07), note_y, int(w * 0.93), int(h * 0.84)), radius=18, fill="#F4F8FC", outline="#D6E2EF", width=2)
    note = "核心思想：不把胸部X线检测视为单一模型训练问题，而是构建“数据治理—模型改进—训练调度—知识约束—交互系统”的完整工程闭环。"
    for line in wrap_text(d, note, font(int(h * 0.034), True), int(w * 0.78), 3):
        d.text((int(w * 0.11), note_y + 26), line, font=font(int(h * 0.034), True), fill=COLORS["ink"])
        note_y += int(h * 0.052)
    return img


def fig2_training_flow(size=(2779, 1779)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "医学影像检测算法与训练总体流程", "跨数据集整合、YOLO医学改进、逐类增量学习与系统部署")
    left = int(w * 0.06)
    top = int(h * 0.16)
    row_h = int(h * 0.18)
    col_gap = int(w * 0.035)
    col_w = int((w - 2 * left - 3 * col_gap) / 4)
    rows = [
        ("数据准备层", [("DICOM/PNG统一", "窗宽窗位映射、灰度归一"), ("类别映射", "14类胸部异常统一标签"), ("患者级划分", "避免同患者泄漏")], COLORS["blue"]),
        ("医学增强层", [("Lung ROI", "肺野裁剪、黑边抑制"), ("Patch/小目标", "局部放大、弱类重采样"), ("灰度域增强", "CLAHE、Gamma、噪声")], COLORS["teal"]),
        ("模型架构层", [("YOLO11-L Backbone", "C3k2/SPPF多尺度特征"), ("Neck融合", "FPN+PAN高低层融合"), ("MedicalDetect", "分类/回归分路精修")], COLORS["purple"]),
        ("训练策略层", [("逐类增量", "7类核心→14类扩展"), ("损失调控", "ARN-IoU、EQL、CFNWA"), ("选择机制", "验证+测试+早停综合判断")], COLORS["orange"]),
        ("系统输出层", [("检测可视化", "类别、置信度、坐标框"), ("RAG/LLM报告", "知识增强结构化报告"), ("SQLite回溯", "历史记录与多格式导出")], COLORS["green"]),
    ]
    for r, (row_title, cells, color) in enumerate(rows):
        y1 = top + r * row_h
        d.rounded_rectangle((left, y1, left + int(col_w * 0.86), y1 + int(row_h * 0.62)), radius=22, fill=color, outline=color)
        d.text((left + 34, y1 + 36), row_title, font=font(46, True), fill="white")
        arrow(d, (left + int(col_w * 0.90), y1 + int(row_h * 0.31)), (left + col_w + int(col_gap * 0.4), y1 + int(row_h * 0.31)), "#A7B8CB", 8)
        for c, (t, b) in enumerate(cells):
            x1 = left + col_w + c * (col_w + col_gap)
            y2 = y1 + int(row_h * 0.62)
            card(d, (x1, y1, x1 + col_w, y2), t, b, color, "", fill="#FFFFFF", lw=3)
            if c < len(cells) - 1:
                arrow(d, (x1 + col_w + 8, y1 + int(row_h * 0.31)), (x1 + col_w + col_gap - 12, y1 + int(row_h * 0.31)), "#B3C2D3", 5)
        if r < len(rows) - 1:
            arrow(d, (left + int(w * 0.84), y1 + int(row_h * 0.68)), (left + int(w * 0.84), y1 + row_h - 18), "#B3C2D3", 5)
    return img


def fig3_yolo_model(size=(2379, 1580)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "改进版YOLO11-L胸部X线检测模型架构", "Backbone + Neck + MedicalDetect：面向小病灶、弱边界和长尾类别的检测主线")
    y = int(h * 0.20)
    left = int(w * 0.06)
    block_h = int(h * 0.18)
    gap = int(w * 0.028)
    bw = int((w - 2 * left - 4 * gap) / 5)
    stages = [
        ("输入影像", "JPG/PNG胸部X线\n896/960/1280多尺度", COLORS["blue"]),
        ("Backbone", "C3k2 + SPPF\n提取低/中/高层纹理", COLORS["teal"]),
        ("医学注意力", "MedicalSimAM/CBAM\n抑制骨性背景干扰", COLORS["purple"]),
        ("Neck融合", "FPN + PAN\n融合P3/P4/P5多尺度特征", COLORS["orange"]),
        ("MedicalDetect", "分类/回归双路精修\n输出14类病灶框", COLORS["green"]),
    ]
    for i, (t, b, c) in enumerate(stages):
        x1 = left + i * (bw + gap)
        card(d, (x1, y, x1 + bw, y + block_h), t, b, c, str(i + 1), fill="#FFFFFF")
        if i < len(stages) - 1:
            arrow(d, (x1 + bw + 8, y + block_h // 2), (x1 + bw + gap - 14, y + block_h // 2), "#9CAFC5", 6)
    py = int(h * 0.50)
    p_gap = int(w * 0.028)
    p_w = int((w - 2 * left - 2 * p_gap) / 3)
    pyramid = [
        ("P3 小目标分支", "结节/肿块、胸膜增厚等局部弱纹理目标", COLORS["red"]),
        ("P4 中尺度分支", "肺不张、实变、浸润等区域性异常", COLORS["orange"]),
        ("P5 大范围分支", "心影增大、肺阴影、胸腔积液等大病灶", COLORS["blue"]),
    ]
    for i, (t, b, c) in enumerate(pyramid):
        x1 = left + i * (p_w + p_gap)
        card(d, (x1, py, x1 + p_w, py + int(h * 0.17)), t, b, c, "", fill="#F9FBFD")
        arrow(d, (left + 4 * (bw + gap) + bw // 2, y + block_h + 10), (x1 + p_w // 2, py - 8), "#AAB8C7", 4)
    d.rounded_rectangle((left, int(h * 0.76), w - left, int(h * 0.90)), radius=24, fill="#F1F7FD", outline="#D7E5F2", width=3)
    txt = "创新点落地：在保留YOLO实时推理优势的同时，引入医学注意力、非对称解耦检测头与长尾损失调控，使模型更适合胸片弱边界、小目标和多源数据分布。"
    yy = int(h * 0.785)
    for line in wrap_text(d, txt, font(36, True), int(w * 0.80), 3):
        d.text((left + 42, yy), line, font=font(36, True), fill=COLORS["ink"])
        yy += 50
    return img


def fig4_literature(size=(1302, 975)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "胸部X线智能检测相关研究综述框架", "算法、数据、医学增强与可解释报告的融合趋势")
    cx, cy = w // 2, int(h * 0.52)
    d.ellipse((cx - 140, cy - 80, cx + 140, cy + 80), fill="#203047", outline="#203047")
    d.text((cx - 96, cy - 28), "本文路线", font=font(34, True), fill="white")
    d.text((cx - 104, cy + 12), "检测 + RAG + LLM", font=font(20, True), fill="#DCEBFF")
    items = [
        ("目标检测算法", "YOLO / DETR / RT-DETR\n单阶段实时与全局建模", COLORS["blue"], (90, 170)),
        ("胸片数据体系", "多源数据、患者级划分\n长尾类别与标注噪声", COLORS["teal"], (w - 430, 170)),
        ("医学增强策略", "肺野ROI、灰度域增强\n小目标Patch与重采样", COLORS["orange"], (90, h - 330)),
        ("报告生成与解释", "检测证据锚定\nFAISS知识检索与LLM报告", COLORS["purple"], (w - 430, h - 330)),
    ]
    for t, b, c, (x, y) in items:
        card(d, (x, y, x + 340, y + 170), t, b, c, "", fill="#FFFFFF")
        arrow(d, (x + 170, y + 170 if y < cy else y), (cx - 130 if x < cx else cx + 130, cy - 40 if y < cy else cy + 40), "#9BAEC3", 4)
    return img


def fig5_dataset(size=(3572, 1178)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "跨数据集整合与14类长尾分布统计", "训练集从13,325张扩充至24,243张；总标注框66,495个")
    left = int(w * 0.055)
    top = int(h * 0.20)
    panel_gap = int(w * 0.035)
    panel_w = int((w - 2 * left - 2 * panel_gap) / 3)
    panel_h = int(h * 0.62)
    panels = [(left + i * (panel_w + panel_gap), top, left + i * (panel_w + panel_gap) + panel_w, top + panel_h) for i in range(3)]
    for box, title in zip(panels, ["数据规模扩充", "训练/验证/测试划分", "14类标注框分布"]):
        d.rounded_rectangle(box, radius=26, fill="#FFFFFF", outline="#D7E3F0", width=3)
        d.text((box[0] + 34, box[1] + 28), title, font=font(38, True), fill=COLORS["ink"])
    # Panel 1 bars
    p = panels[0]
    vals = [13325, 24243]
    labels = ["整合前训练集", "整合后训练集"]
    maxv = max(vals)
    bx = p[0] + 90
    by = p[1] + 190
    bw = 150
    for i, v in enumerate(vals):
        bar_h = int((p[3] - by - 90) * v / maxv)
        x = bx + i * 260
        d.rounded_rectangle((x, p[3] - 70 - bar_h, x + bw, p[3] - 70), radius=18, fill=[COLORS["blue"], COLORS["green"]][i])
        d.text((x - 30, p[3] - 52), labels[i], font=font(24), fill=COLORS["muted"])
        d.text((x - 8, p[3] - 98 - bar_h), f"{v:,}", font=font(32, True), fill=COLORS["ink"])
    d.text((p[0] + 620, p[1] + 290), "+81.9%", font=font(58, True), fill=COLORS["green"])
    d.text((p[0] + 590, p[1] + 365), "仅扩充训练集\n保持评估公平", font=font(28, True), fill=COLORS["muted"])
    # Panel 2 donut
    p = panels[1]
    total = 27543
    parts = [24243, 1674, 1626]
    names = ["Train", "Val", "Test"]
    cols = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    bbox = (p[0] + 110, p[1] + 160, p[0] + 500, p[1] + 550)
    start = -90
    for v, c in zip(parts, cols):
        end = start + 360 * v / total
        d.pieslice(bbox, start, end, fill=c)
        start = end
    d.ellipse((bbox[0] + 90, bbox[1] + 90, bbox[2] - 90, bbox[3] - 90), fill="white")
    d.text((bbox[0] + 128, bbox[1] + 150), f"{total:,}", font=font(38, True), fill=COLORS["ink"])
    d.text((bbox[0] + 134, bbox[1] + 198), "images", font=font(24), fill=COLORS["muted"])
    for i, (n, v, c) in enumerate(zip(names, parts, cols)):
        y = p[1] + 190 + i * 82
        d.rounded_rectangle((p[0] + 590, y, p[0] + 630, y + 40), radius=8, fill=c)
        d.text((p[0] + 650, y + 2), f"{n}: {v:,}", font=font(30, True), fill=COLORS["ink"])
    # Panel 3 class bars
    p = panels[2]
    classes = [
        ("Lung Opacity", 13800),
        ("Aortic enlargement", 10074),
        ("Cardiomegaly", 7609),
        ("Nodule/Mass", 4294),
        ("Pleural effusion", 4132),
        ("Other lesion", 3709),
        ("Infiltration", 2127),
        ("ILD", 1605),
        ("Calcification", 1562),
        ("Consolidation", 901),
        ("Atelectasis", 652),
        ("Pleural thickening", 571),
    ]
    maxc = max(v for _, v in classes)
    x0 = p[0] + 50
    y0 = p[1] + 118
    row = 42
    for i, (name, v) in enumerate(classes):
        y = y0 + i * row
        bar = int((p[2] - x0 - 310) * v / maxc)
        c = COLORS["red"] if v < 1000 else (COLORS["orange"] if v < 2500 else COLORS["blue"])
        d.text((x0, y), name, font=font(20), fill=COLORS["muted"])
        d.rounded_rectangle((x0 + 260, y + 3, x0 + 260 + bar, y + 26), radius=8, fill=c)
        d.text((x0 + 270 + bar, y - 1), f"{v:,}", font=font(20, True), fill=COLORS["ink"])
    return img


def fig6_generalization(size=(1280, 657)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "验证峰值与独立测试集泛化对比", "模型选择以测试集稳定性为核心，而非单次验证峰值")
    left, right = 120, w - 80
    top, bottom = 150, h - 105
    d.line((left, bottom, right, bottom), fill="#AAB8C7", width=3)
    d.line((left, top, left, bottom), fill="#AAB8C7", width=3)
    for t in [0.10, 0.15, 0.20, 0.25, 0.30]:
        y = bottom - int((t - 0.08) / (0.31 - 0.08) * (bottom - top))
        d.line((left, y, right, y), fill="#E6EDF5", width=2)
        d.text((50, y - 12), f"{t:.2f}", font=font(18), fill=COLORS["muted"])
    groups = [
        ("7类S1", 0.314, 0.256),
        ("7类S2", 0.286, 0.235),
        ("14类S3", 0.211, 0.200),
        ("14类S4", 0.210, 0.202),
        ("960续训", 0.205, 0.205),
    ]
    bar_w = 48
    gap = (right - left) // len(groups)
    for i, (name, val, test) in enumerate(groups):
        cx = left + gap * i + gap // 2
        for j, (v, c, lab) in enumerate([(val, COLORS["blue"], "验证"), (test, COLORS["green"], "测试")]):
            x = cx + (j - 0.5) * (bar_w + 8)
            y = bottom - int((v - 0.08) / (0.31 - 0.08) * (bottom - top))
            d.rounded_rectangle((int(x), y, int(x + bar_w), bottom), radius=8, fill=c)
            d.text((int(x) - 5, y - 28), f"{v:.3f}", font=font(17, True), fill=COLORS["ink"])
        d.text((cx - 45, bottom + 18), name, font=font(18), fill=COLORS["muted"])
    d.rounded_rectangle((right - 210, top + 15, right - 30, top + 90), radius=12, fill="#FFFFFF", outline="#D8E3EF")
    d.rectangle((right - 190, top + 35, right - 166, top + 55), fill=COLORS["blue"])
    d.text((right - 155, top + 31), "验证峰值", font=font(18), fill=COLORS["ink"])
    d.rectangle((right - 190, top + 63, right - 166, top + 83), fill=COLORS["green"])
    d.text((right - 155, top + 59), "独立测试", font=font(18), fill=COLORS["ink"])
    return img


def fig7_detection_example(size=(734, 734)) -> Image.Image:
    src = ROOT / "runs" / "thesis_media_extract_20260527" / "current_image_07.jpeg"
    img = Image.open(src).convert("RGB").resize(size)
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Sharpness(img).enhance(1.18)
    w, h = img.size
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    # Soft dark top band for readable label without covering anatomy too much.
    d.rounded_rectangle((20, 18, w - 20, 84), radius=16, fill=(10, 24, 42, 150))
    d.text((40, 35), "示例：Cardiomegaly 0.96", font=font(28, True), fill=(255, 255, 255, 255))
    d.text((w - 228, 39), "模型输出可视化", font=font(18, True), fill=(199, 232, 255, 255))
    # Reinforce bbox.
    box = (311, 262, 620, 548)
    for off in range(3):
        d.rectangle((box[0] - off, box[1] - off, box[2] + off, box[3] + off), outline=(0, 225, 200, 255), width=2)
    d.rectangle((box[0], box[1] - 34, box[0] + 270, box[1]), fill=(0, 225, 200, 220))
    d.text((box[0] + 8, box[1] - 31), "Cardiomegaly 0.96", font=font(24, True), fill=(9, 35, 48, 255))
    d.rounded_rectangle((28, h - 74, w - 28, h - 24), radius=12, fill=(255, 255, 255, 175), outline=(210, 224, 238, 230), width=1)
    d.text((48, h - 60), "说明：矩形框表示模型定位到的疑似异常区域，不能替代医师诊断。", font=font(18, True), fill=(28, 43, 58, 255))
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def fig8_rfdetr_loop(size=(2779, 1580)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "跨数据集与RF-DETR训练难点—解决策略—效果闭环", "Transformer检测器前期探索：高分辨率、全局建模与显存/收敛约束")
    sections = [
        ("难点", [("高分辨率胸片", "病灶细节依赖大尺寸输入"), ("跨数据集域偏移", "设备、体位、窗宽窗位差异"), ("长尾弱类", "少样本类别AP波动明显")], COLORS["red"]),
        ("策略", [("1088/960高分辨率", "保留小病灶纹理"), ("梯度累积+AMP", "压缩显存峰值"), ("EQL/CFNWA/WeakBoost", "缓解负样本淹没")], COLORS["blue"]),
        ("观察", [("验证集可达约0.196", "具备全局建模潜力"), ("训练成本较高", "Windows/CUDA兼容受限"), ("独立测试需补强", "泛化复核仍是重点")], COLORS["orange"]),
        ("沉淀", [("作为对比参照", "保留Transformer路线价值"), ("反馈YOLO训练", "强化长尾与早停策略"), ("后续方向", "多中心评估与算子稳定化")], COLORS["green"]),
    ]
    left = int(w * 0.055)
    top = int(h * 0.18)
    sec_w = int((w - 2 * left - 3 * int(w * 0.025)) / 4)
    gap = int(w * 0.025)
    for i, (title, items, color) in enumerate(sections):
        x = left + i * (sec_w + gap)
        d.rounded_rectangle((x, top, x + sec_w, int(h * 0.82)), radius=30, fill="#FFFFFF", outline="#D8E4F0", width=3)
        d.rounded_rectangle((x, top, x + sec_w, top + 86), radius=30, fill=color)
        d.text((x + 36, top + 22), title, font=font(42, True), fill="white")
        for j, (t, b) in enumerate(items):
            yy = top + 128 + j * 175
            card(d, (x + 34, yy, x + sec_w - 34, yy + 125), t, b, color, "", fill="#F9FBFE", lw=2)
        if i < len(sections) - 1:
            arrow(d, (x + sec_w + 10, int(h * 0.50)), (x + sec_w + gap - 14, int(h * 0.50)), "#95A9BF", 8)
    return img


def fig9_yolo_loop(size=(2779, 1580)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "跨数据集与YOLO训练难点—解决策略—效果闭环", "YOLO主线：逐类增量学习、弱类回放与泛化稳定性控制")
    cx, cy = w // 2, int(h * 0.52)
    radius = int(min(w, h) * 0.28)
    nodes = [
        ("跨数据集整合", "24,243训练图像\n患者级划分", COLORS["blue"]),
        ("医学增强", "ROI/Patch/灰度域\n小目标重采样", COLORS["teal"]),
        ("YOLO11-L改进", "MedicalSimAM/CBAM\nMedicalDetect", COLORS["purple"]),
        ("逐类增量训练", "7类核心→14类全量\n阳性回放", COLORS["orange"]),
        ("评估与回滚", "mAP50-95/Recall\n综合早停", COLORS["green"]),
        ("系统部署", "Streamlit前端\n检测+RAG+报告", COLORS["slate"]),
    ]
    positions = []
    for i in range(len(nodes)):
        ang = -math.pi / 2 + i * 2 * math.pi / len(nodes)
        x = int(cx + radius * math.cos(ang))
        y = int(cy + radius * math.sin(ang))
        positions.append((x, y))
    bw, bh = int(w * 0.22), int(h * 0.13)
    for i, (x, y) in enumerate(positions):
        nx, ny = positions[(i + 1) % len(nodes)]
        arrow(d, (x, y), (nx, ny), "#AAB8C7", 5)
    for (x, y), (t, b, c) in zip(positions, nodes):
        card(d, (x - bw // 2, y - bh // 2, x + bw // 2, y + bh // 2), t, b, c, "", fill="#FFFFFF", lw=3)
    d.ellipse((cx - 220, cy - 110, cx + 220, cy + 110), fill="#203047", outline="#203047")
    d.text((cx - 170, cy - 50), "持续冲高", font=font(54, True), fill="white")
    d.text((cx - 166, cy + 18), "以独立测试集泛化为准", font=font(28, True), fill="#CFE2FF")
    return img


def fig10_system_arch(size=(2779, 1979)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "医学影像辅助分析原型系统架构", "前端交互、模型检测、知识检索、LLM报告与本地持久化的端到端闭环")
    left, right = int(w * 0.055), int(w * 0.945)
    top = int(h * 0.16)
    layer_h = int(h * 0.125)
    gap_y = int(h * 0.032)
    layers = [
        ("交互层", [("Streamlit Web", "注册/登录、图片上传、患者信息"), ("结果呈现", "标注图、检测表、报告预览"), ("导出下载", "PDF / Markdown / 标注图")], COLORS["blue"]),
        ("模型检测层", [("级联门控", "独立分类器或低阈值快速门控"), ("YOLO11-L检测", "14类胸部异常框定位"), ("后处理", "肺野约束、体外假阳性过滤")], COLORS["teal"]),
        ("知识增强层", [("PDF文献库", "8664篇医学影像PDF"), ("Qwen3-Embedding-8B", "文本向量化与相似度检索"), ("FAISS/知识图谱", "Top-10候选召回、去重精简")], COLORS["purple"]),
        ("报告生成层", [("Prompt锚定", "检测框+置信度+患者信息"), ("Qwen LLM", "结构化中文医学报告"), ("质量约束", "事实/诊断分离、免责声明")], COLORS["orange"]),
        ("数据持久化层", [("SQLite", "用户、记录、聊天历史"), ("本地权重/索引", "模型与知识库离线部署"), ("审计与回溯", "历史记录查看与下载")], COLORS["green"]),
    ]
    for i, (name, cells, color) in enumerate(layers):
        y = top + i * (layer_h + gap_y)
        d.rounded_rectangle((left, y, right, y + layer_h), radius=28, fill="#FFFFFF", outline="#D7E3F0", width=3)
        d.rounded_rectangle((left, y, left + int(w * 0.13), y + layer_h), radius=28, fill=color)
        d.text((left + 44, y + layer_h // 2 - 24), name, font=font(44, True), fill="white")
        cell_w = int((right - left - int(w * 0.16)) / 3)
        for j, (t, b) in enumerate(cells):
            x = left + int(w * 0.16) + j * cell_w
            card(d, (x, y + 22, x + cell_w - 24, y + layer_h - 22), t, b, color, "", fill="#F9FBFE", lw=2)
        if i < len(layers) - 1:
            arrow(d, (w // 2, y + layer_h + 4), (w // 2, y + layer_h + gap_y - 8), "#9FB2C8", 7)
    d.text((left + 10, int(h * 0.93)), "技术栈：Python 3.12 · PyTorch/Ultralytics · Streamlit · SQLite · LM Studio API · FAISS · Qwen3-Embedding-8B", font=font(30, True), fill=COLORS["muted"])
    return img


def fig11_report_flow(size=(2992, 1979)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "检测模型与LLM/RAG知识库协同生成医学报告流程", "以检测证据锚定文本生成，以外部知识降低幻觉风险")
    left = int(w * 0.06)
    top = int(h * 0.17)
    step_w = int((w - 2 * left - 4 * int(w * 0.025)) / 5)
    step_h = int(h * 0.20)
    gap = int(w * 0.025)
    steps = [
        ("1 输入", "胸部X线图像\n患者年龄/症状/病史", COLORS["blue"]),
        ("2 YOLO检测", "14类病灶框\n类别、坐标、置信度", COLORS["teal"]),
        ("3 语义查询", "病灶类别 + 主诉\n构建检索Query", COLORS["purple"]),
        ("4 RAG检索", "Qwen3-Embedding-8B\nFAISS Top-10候选", COLORS["orange"]),
        ("5 报告生成", "Qwen LLM结构化输出\nMarkdown/PDF导出", COLORS["green"]),
    ]
    for i, (t, b, c) in enumerate(steps):
        x = left + i * (step_w + gap)
        card(d, (x, top, x + step_w, top + step_h), t, b, c, "", fill="#FFFFFF", lw=3)
        if i < len(steps) - 1:
            arrow(d, (x + step_w + 10, top + step_h // 2), (x + step_w + gap - 15, top + step_h // 2), "#9CADC3", 7)
    # RAG branch detail
    mid_y = int(h * 0.52)
    branch = [
        ("PDF解析与清洗", "8664篇医学文献"),
        ("语义切块", "67,443 chunks"),
        ("知识图谱", "24,982 nodes / 82,703 edges"),
        ("去重精简", "候选片段压缩注入Prompt"),
    ]
    bw = int((w - 2 * left - 3 * gap) / 4)
    d.text((left, mid_y - 70), "知识库构建与推理期召回", font=font(42, True), fill=COLORS["ink"])
    for i, (t, b) in enumerate(branch):
        x = left + i * (bw + gap)
        card(d, (x, mid_y, x + bw, mid_y + int(h * 0.16)), t, b, COLORS["purple"], "", fill="#F8FAFE", lw=2)
        if i < len(branch) - 1:
            arrow(d, (x + bw + 8, mid_y + int(h * 0.08)), (x + bw + gap - 12, mid_y + int(h * 0.08)), "#B3C1D2", 5)
    # Quality gates
    qy = int(h * 0.78)
    d.rounded_rectangle((left, qy, w - left, int(h * 0.90)), radius=26, fill="#F2F8FC", outline="#D7E5F2", width=3)
    txt = "报告约束：仅基于检测框、患者信息和检索片段组织文本；事实描述与诊断印象分离；输出免责声明，明确不能替代专业医师诊断。"
    yy = qy + 30
    for line in wrap_text(d, txt, font(36, True), int(w * 0.82), 3):
        d.text((left + 42, yy), line, font=font(36, True), fill=COLORS["ink"])
        yy += 50
    return img


def fig12_cascade(size=(2979, 1380)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "医学影像辅助分析级联推理架构", "先进行异常风险门控，再执行14类检测与知识增强报告生成")
    left = int(w * 0.055)
    top = int(h * 0.22)
    block_h = int(h * 0.20)
    gap = int(w * 0.032)
    bw = int((w - 2 * left - 4 * gap) / 5)
    steps = [
        ("胸部X线输入", "图像预处理\n肺野/灰度标准化", COLORS["blue"]),
        ("Stage 1 门控", "独立YOLO11n-cls分类器\n或YOLO低阈值快速粗扫", COLORS["purple"]),
        ("风险分流", "正常/低风险：输出异常风险提示\n异常/可疑：进入检测", COLORS["orange"]),
        ("Stage 2 检测", "YOLO11-L 14类病灶定位\n高分辨率推理", COLORS["teal"]),
        ("报告与回溯", "RAG + LLM结构化报告\nSQLite历史记录", COLORS["green"]),
    ]
    centers = []
    for i, (t, b, c) in enumerate(steps):
        x = left + i * (bw + gap)
        card(d, (x, top, x + bw, top + block_h), t, b, c, "", fill="#FFFFFF", lw=3)
        centers.append((x + bw // 2, top + block_h // 2))
        if i < len(steps) - 1:
            arrow(d, (x + bw + 10, top + block_h // 2), (x + bw + gap - 15, top + block_h // 2), "#9CADC3", 7)
    # Branches
    by = int(h * 0.59)
    d.rounded_rectangle((left + bw + gap, by, left + bw + gap + bw, by + int(h * 0.15)), radius=20, fill="#FFF8ED", outline="#F3C58A", width=3)
    d.text((left + bw + gap + 28, by + 26), "门控阴性", font=font(32, True), fill=COLORS["orange"])
    d.text((left + bw + gap + 28, by + 72), "输出“未定位到可靠病灶框”\n但保留临床复核提示", font=font(24), fill=COLORS["muted"])
    arrow(d, centers[1], (left + bw + gap + bw // 2, by - 8), COLORS["orange"], 5)
    d.rounded_rectangle((left + 3 * (bw + gap), by, left + 3 * (bw + gap) + bw * 2 + gap, by + int(h * 0.15)), radius=20, fill="#EEF9F6", outline="#9EDFCC", width=3)
    d.text((left + 3 * (bw + gap) + 28, by + 26), "门控阳性/可疑", font=font(32, True), fill=COLORS["green"])
    d.text((left + 3 * (bw + gap) + 28, by + 72), "触发检测模型与报告链路，适合“有病但无框”的风险提示场景", font=font(24), fill=COLORS["muted"])
    d.text((left, int(h * 0.88)), "说明：论文架构层面推荐独立分类门控；当前系统也保留YOLO快速粗扫作为工程兼容路径。", font=font(30, True), fill=COLORS["muted"])
    return img


def fig13_user_flow(size=(3179, 1779)) -> Image.Image:
    w, h = size
    img, d = new_canvas(w, h, "原型系统用户业务流程", "从登录上传到检测、报告、下载与历史回溯")
    left = int(w * 0.06)
    top = int(h * 0.19)
    gap = int(w * 0.025)
    bw = int((w - 2 * left - 5 * gap) / 6)
    bh = int(h * 0.18)
    steps = [
        ("用户登录", "注册/登录\n会话状态管理", COLORS["blue"]),
        ("上传影像", "JPG/PNG\n批量预览", COLORS["teal"]),
        ("填写信息", "年龄、性别\n症状与病史", COLORS["purple"]),
        ("AI分析", "门控 + YOLO检测\n体外框过滤", COLORS["orange"]),
        ("报告生成", "RAG检索\nLLM结构化报告", COLORS["green"]),
        ("结果回溯", "下载PDF/MD\n历史记录查看", COLORS["slate"]),
    ]
    for i, (t, b, c) in enumerate(steps):
        x = left + i * (bw + gap)
        card(d, (x, top, x + bw, top + bh), t, b, c, str(i + 1), fill="#FFFFFF", lw=3)
        if i < len(steps) - 1:
            arrow(d, (x + bw + 8, top + bh // 2), (x + bw + gap - 12, top + bh // 2), "#9AAEC4", 6)
    # UI state strip
    y = int(h * 0.50)
    d.text((left, y - 58), "关键页面状态", font=font(42, True), fill=COLORS["ink"])
    pages = [
        ("影像分析页", "模型已就绪、图片预览、患者表单、开始分析"),
        ("历史记录页", "检测表格、报告内容、Markdown/PDF/纯文本下载"),
        ("AI咨询页", "基于本地LLM的医学问答，失败时本地知识回退"),
        ("关于系统页", "系统架构、核心技术、14类病变说明"),
    ]
    pw = int((w - 2 * left - 3 * gap) / 4)
    for i, (t, b) in enumerate(pages):
        x = left + i * (pw + gap)
        card(d, (x, y, x + pw, y + int(h * 0.19)), t, b, [COLORS["blue"], COLORS["green"], COLORS["purple"], COLORS["orange"]][i], "", fill="#F9FBFE", lw=2)
    d.rounded_rectangle((left, int(h * 0.78), w - left, int(h * 0.89)), radius=24, fill="#F2F7FC", outline="#D7E3F0", width=3)
    d.text((left + 38, int(h * 0.805)), "工程边界：系统为毕业设计辅助分析原型，输出仅供临床参考；公网演示需访问控制，真实临床部署仍需DICOM/PACS与权限审计。", font=font(34, True), fill=COLORS["ink"])
    return img


FIG_SPECS = [
    ("image1.png", fig1_problem_chain, (1343, 701), ".png"),
    ("image2.png", fig2_training_flow, (2779, 1779), ".png"),
    ("image3.png", fig3_yolo_model, (2379, 1580), ".png"),
    ("image4.png", fig4_literature, (1302, 975), ".png"),
    ("image5.png", fig5_dataset, (3572, 1178), ".png"),
    ("image6.png", fig6_generalization, (1280, 657), ".png"),
    ("image7.jpeg", fig7_detection_example, (734, 734), ".jpeg"),
    ("image8.png", fig8_rfdetr_loop, (2779, 1580), ".png"),
    ("image9.png", fig9_yolo_loop, (2779, 1580), ".png"),
    ("image10.png", fig10_system_arch, (2779, 1979), ".png"),
    ("image11.png", fig11_report_flow, (2992, 1979), ".png"),
    ("image12.png", fig12_cascade, (2979, 1380), ".png"),
    ("image13.png", fig13_user_flow, (3179, 1779), ".png"),
]


def replace_text_in_paragraph(paragraph, replacements: dict[str, str]) -> None:
    if not paragraph.runs:
        return
    original = paragraph.text
    new = original
    for old, new_text in replacements.items():
        new = new.replace(old, new_text)
    if new == original:
        return
    paragraph.runs[0].text = new
    for run in paragraph.runs[1:]:
        run.text = ""


def update_doc_text(src: Path, dst: Path) -> None:
    doc = Document(src)
    replacements = {
        "本地8723篇医学影像相关PDF文献": "本地8664篇医学影像相关PDF文献",
        "8723篇医学影像相关PDF文献": "8664篇医学影像相关PDF文献",
        "17319篇医学文献": "8664篇医学影像PDF文献",
        "系统整合了17319篇医学文献": "系统整合了8664篇医学影像PDF文献",
        "Top-K（K=5）医学知识片段": "Top-10候选医学知识片段，并经去重后压缩为精简上下文",
        "召回Top-5最相关的病理机制与影像表现片段": "召回Top-10候选病理机制与影像表现片段，并经去重筛选后注入大模型上下文",
        "召回Top-10候选病理机制与影像表现片段，并经去重筛选后注入大模型上下文，注入大模型上下文": "召回Top-10候选病理机制与影像表现片段，并经去重筛选后注入大模型上下文",
        "可召回Top-5相关医学片段注入LLM上下文": "可召回Top-10候选医学片段，并经去重筛选后注入LLM上下文",
        "FAISS知识检索": "FAISS知识检索/知识图谱检索",
        "Qwen系列LLM结构化报告生成": "Qwen系列LLM结构化报告生成",
        "准确率验证达99.4%": "可采用独立YOLO11n-cls分类器，前期分类实验准确率约99%；当前系统也保留YOLO低阈值快速粗扫作为工程兼容路径",
        "实现了准确率99.4%的二分类门控，并建设了包含17319篇文献的专属医学知识库": "构建了二分类门控与RAG知识增强链路，并建设了包含8664篇医学影像PDF文献、67,443个文本块和知识图谱结构的专属知识库",
        "一个轻量级分类器（验证集准确率达99.4%）判断输入图像是否为胸部X线且是否存在疑似异常": "一个轻量级分类器或YOLO低阈值快速粗扫模块判断输入图像是否存在疑似异常",
        "在保证检出率的前提下减少了约30%~40%的无效推理计算": "在保证异常风险提示能力的前提下减少正常图像的无效深度推理开销",
        "当前知识库：_smoke_pdf_graph_kb_qwen3_8b_v2、_smoke_pdf_graph_kb_qwen3_8b": "当前知识库：pdf_graph_kb_qwen3_8b_full_20260526（8664篇PDF、67,443个文本块、知识图谱节点24,982个）",
    }
    for para in doc.paragraphs:
        replace_text_in_paragraph(para, replacements)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for para in cell.paragraphs:
                    replace_text_in_paragraph(para, replacements)
    dst.parent.mkdir(parents=True, exist_ok=True)
    doc.save(dst)


def replace_media(src_docx: Path, dst_docx: Path, generated: dict[str, Path]) -> None:
    with zipfile.ZipFile(src_docx, "r") as zin, zipfile.ZipFile(dst_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            key = Path(item.filename).name
            if item.filename.startswith("word/media/") and key in generated:
                data = generated[key].read_bytes()
            zout.writestr(item, data)


def write_manifest(generated: dict[str, Path]) -> None:
    manifest = {
        "source_docx": str(SRC_DOCX),
        "output_docx": str(OUT_DOCX),
        "figures": {k: str(v) for k, v in generated.items()},
        "kb_current": {
            "pdf_count": 8664,
            "chunks": 67443,
            "graph_nodes": 24982,
            "graph_edges": 82703,
        },
        "notes": [
            "Original docx is not overwritten.",
            "All existing word/media images were replaced with same-size optimized figures.",
            "Selected inconsistent text values were updated to match the current project state.",
        ],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    if not SRC_DOCX.exists():
        raise FileNotFoundError(SRC_DOCX)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}
    for media_name, fn, size, ext in FIG_SPECS:
        img = fn(size)
        p = save(img, Path(media_name).stem, ext)
        generated[media_name] = p
        print(f"[figure] {media_name} <- {p} {img.size}", flush=True)
    update_doc_text(SRC_DOCX, TMP_DOCX)
    replace_media(TMP_DOCX, OUT_DOCX, generated)
    write_manifest(generated)
    print(f"[done] {OUT_DOCX}", flush=True)


if __name__ == "__main__":
    main()
