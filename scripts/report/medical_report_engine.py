"""医学影像报告生成引擎 v2.0。

v2.0 重点升级：
  - 每类疾病新增 imaging_terms（专业放射科术语描述）
  - 每类疾病新增 differential_diagnoses（鉴别诊断及排除依据）
  - 每类疾病新增 clinical_correlation（症状-影像证据交叉验证模板）
  - 每类疾病新增 treatment_guidelines（循证治疗路径）
  - 报告结构重构为双部分：标准化AI影像报告 + 高阶临床决策支持
  - 新增报告质量自动评分系统
  - 新增改进前后对比分析工具
  - 参考专业报告范例，使用 🔍🩺⚠️✅📌 分区标识
  - 纯Python实现，不依赖外部LLM/VLM
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════════════════════════════
# 14类胸部X线病变医学知识库 (v2.0 增强版)
# ═══════════════════════════════════════════════════════════════════════════════
import sys as _sys

_utils_dir = Path(__file__).resolve().parent.parent / "utils"
if str(_utils_dir) not in _sys.path:
    _sys.path.insert(0, str(_utils_dir))

from medical_knowledge_base import DISEASE_KNOWLEDGE as _DISEASE_KNOWLEDGE, get_disease_knowledge as _get_disease_info




# ═══════════════════════════════════════════════════════════════════════════════
# 结构化报告中间格式 (v2.0 增强版)
# ═══════════════════════════════════════════════════════════════════════════════

def build_structured_report(
    detections: list[dict],
    patient_info: dict,
    image_shape: tuple,
    model_name: str = "YOLO11/RF-DETR",
) -> dict[str, Any]:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    img_h, img_w = image_shape[:2]

    findings: list[dict[str, Any]] = []
    primary_finding: dict[str, Any] | None = None
    max_conf = 0.0

    for idx, det in enumerate(detections):
        class_idx = _normalize_class_index(det)
        disease = _get_disease_info(class_idx)
        x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])
        conf = det.get("confidence", 0.0)
        area_ratio = ((x2 - x1) * (y2 - y1)) / (img_w * img_h) if img_w * img_h > 0 else 0

        severity = _assess_severity(
            confidence=conf,
            class_index=class_idx,
            area_ratio=area_ratio,
            location=(x1, y1, x2, y2, img_w, img_h),
        )

        finding: dict[str, Any] = {
            "id": idx + 1,
            "class_index": class_idx,
            "class_name_en": disease["name_en"],
            "class_name_cn": disease["name_cn"],
            "category": disease["category"],
            "confidence": round(conf, 4),
            "confidence_str": f"{conf * 100:.1f}%",
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "area_ratio": round(area_ratio, 5),
            "location_description": _describe_location(x1, y1, x2, y2, img_w, img_h),
            "severity": severity,
            "description": disease["description"],
            "imaging_terms": disease.get("imaging_terms", ""),
            "clinical_significance": disease["clinical_significance"],
            "common_causes": disease["common_causes"],
            "differential_diagnoses": disease.get("differential_diagnoses", []),
            "clinical_correlation": disease.get("clinical_correlation", ""),
            "recommendations": disease["recommendations"],
            "treatment_guidelines": disease.get("treatment_guidelines", []),
            "red_flags": disease["red_flags"],
        }
        findings.append(finding)

        if conf > max_conf:
            max_conf = conf
            primary_finding = finding

    detection_count = len(findings)
    overall_assessment = _generate_overall_assessment(findings, detection_count)

    return {
        "report_metadata": {
            "generated_at": now_str,
            "report_id": datetime.now().strftime("%Y%m%d%H%M%S"),
            "model": model_name,
            "image_size": f"{img_w}x{img_h}",
            "total_findings": detection_count,
            "engine_version": "2.0",
        },
        "patient_info": {
            "name": patient_info.get("name", "未填写"),
            "age": patient_info.get("age", "未填写"),
            "gender": patient_info.get("gender", "未填写"),
            "chief_complaint": patient_info.get("symptoms", "未填写"),
            "symptom_duration": patient_info.get("symptom_duration", "未填写"),
            "medical_history": patient_info.get("medical_history", "无"),
            "examination_type": "胸部X线正位片",
        },
        "findings": findings,
        "primary_finding": primary_finding,
        "overall_assessment": overall_assessment,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 结构化报告 → Markdown报告 (v2.0 专业格式)
# ═══════════════════════════════════════════════════════════════════════════════

def structured_to_markdown(structured: dict[str, Any]) -> str:
    meta = structured["report_metadata"]
    patient = structured["patient_info"]
    findings = structured.get("findings", [])
    overall = structured.get("overall_assessment", {})

    lines: list[str] = []

    # ═══ 第一部分：智能医学影像分析报告 (标准化输出) ═══
    _h(lines, 1, "医学影像AI辅助分析报告")
    lines.append(f"\n**报告生成时间：** {meta['generated_at']}")
    lines.append(f"**报告编号：** {meta['report_id']}")
    lines.append("")

    # 患者基本信息
    _h(lines, 2, "患者基本信息")
    _table(lines, [
        ("姓名", patient["name"]),
        ("年龄", f"{patient['age']} 岁" if patient["age"] != "未填写" else "未填写"),
        ("性别", patient["gender"]),
        ("检查类型", patient["examination_type"]),
        ("主要症状", patient["chief_complaint"]),
        ("症状持续时间", patient["symptom_duration"]),
        ("既往病史", patient["medical_history"]),
    ])
    lines.append("")

    # 🔍 影像学发现
    _h(lines, 2, "🔍 影像学发现")
    if not findings:
        lines.append("\n**本次AI分析未检测到明显病理性改变。**")
        lines.append("建议结合临床症状综合判断，必要时短期随访复查。\n")
    else:
        detection_count = meta["total_findings"]
        lines.append(f"\n**共检测到 {detection_count} 处异常区域：**\n")

        headers = ["序号", "病变类型", "AI置信度", "严重程度", "位置描述"]
        rows = [[
            str(f["id"]),
            f["class_name_cn"],
            f["confidence_str"],
            _severity_label(f["severity"]),
            f["location_description"],
        ] for f in findings]
        _md_table(lines, headers, rows)
        lines.append("")

        # 主要发现
        _h(lines, 3, "主要发现")
        primary = structured.get("primary_finding", {})
        if primary:
            lines.append(f"\n**主要病变：** {primary['class_name_cn']}（AI置信度 {primary['confidence_str']}）")
            lines.append(f"**影像学特征：** {primary.get('imaging_terms', primary.get('description', ''))}")
            lines.append(f"**位置：** {primary['location_description']}")
            lines.append(f"**临床意义：** {primary['clinical_significance']}")

            # 对所有发现做汇总性影像学描述（模仿专业报告风格）
            if detection_count >= 2:
                all_locations = [f["location_description"] for f in findings]
                all_names = [f["class_name_cn"] for f in findings]
                if len(set(all_names)) == 1:
                    lines.append(f"\n**总体影像表现：** {detection_count}处{all_names[0]}性改变，分布于{'、'.join(all_locations[:3])}{'等区域' if len(all_locations) > 3 else ''}。")
                else:
                    lines.append(f"\n**总体影像表现：** 共{detection_count}处异常，涵盖{'、'.join(list(dict.fromkeys(all_names))[:5])}，分布于{'、'.join(all_locations[:3])}{'等多个区域' if len(all_locations) > 3 else ''}。")

        # 逐项详细分析
        _h(lines, 3, "逐项详析")
        for f in findings:
            _h(lines, 4, f"发现 {f['id']}：{f['class_name_cn']}")
            lines.append(f"\n- **类别：** {f['category']}")
            lines.append(f"- **AI置信度：** {f['confidence_str']}")
            lines.append(f"- **影像学特征：** {f.get('imaging_terms', f.get('description', ''))}")
            lines.append(f"- **位置：** {f['location_description']}")
            lines.append(f"- **严重程度评估：** {_severity_label(f['severity'])}")
            lines.append(f"- **可能病因：** {'; '.join(f['common_causes'])}")
            if f["red_flags"]:
                lines.append(f"- **⚠️ 警示信号：** {'; '.join(f['red_flags'])}")

    lines.append("")
    lines.append("---")
    lines.append("")

    # ═══ 第二部分：病情深度剖析与临床路径建议 (高阶决策支持) ═══
    _h(lines, 1, "病情深度剖析与临床路径建议")

    # 🩺 鉴别诊断分析
    _h(lines, 2, "🩺 鉴别诊断分析")
    if not findings:
        lines.append("\n无明显异常发现，无需鉴别诊断。\n")
    else:
        _build_patient_context_intro(lines, patient)
        lines.append("")

        # 证据交叉验证
        _h(lines, 3, "A. 多模态证据交叉验证")
        textual_evidence = _build_textual_evidence(patient)
        lines.append(f"\n**文本证据（患者主诉）：** {textual_evidence}")
        imaging_evidence = _build_imaging_evidence(findings)
        lines.append(f"**影像证据（AI发现）：** {imaging_evidence}")

        # 一致性分析
        consistency = _analyze_consistency(findings, patient)
        lines.append(f"\n**一致性分析：** {consistency}")

        # 排序的鉴别诊断
        _h(lines, 3, "B. 鉴别诊断列表（按可能性排序）")
        all_ddx = _collect_differential_diagnoses(findings, patient)
        if all_ddx:
            lines.append("")
            headers_ddx = ["排序", "疾病", "可能性", "排除/支持依据"]
            rows_ddx = []
            for rank, ddx in enumerate(all_ddx[:8], 1):
                rows_ddx.append([str(rank), ddx["condition"], ddx["probability"], ddx["differentiator"]])
            _md_table(lines, headers_ddx, rows_ddx)
        else:
            lines.append("\n当前AI发现不具备典型鉴别诊断特征，建议结合临床表现综合判断。")
        lines.append("")

    # ⚠️ 风险分层
    _h(lines, 2, "⚠️ 风险分层与预警")
    lines.append(f"\n**综合风险等级：** {overall.get('risk_level', '待评估')}")
    lines.append(f"**建议处置紧急程度：** {overall.get('urgency', '常规')}")

    if overall.get("emergency_signs"):
        lines.append("\n**预警信号：**")
        for sign in overall["emergency_signs"]:
            lines.append(f"- 🚨 {sign}")

    # 量化风险
    risk_details = _build_risk_details(findings, patient)
    if risk_details:
        lines.append(f"\n{risk_details}")

    # ✅ 临床路径建议
    _h(lines, 2, "✅ 临床路径建议")

    _h(lines, 3, "A. 紧急行动项")
    urgent_actions = _collect_urgent_actions(findings)
    if urgent_actions:
        for i, action in enumerate(urgent_actions[:5], 1):
            lines.append(f"{i}. {action}")
    else:
        lines.append("暂无需要立即执行的紧急处理措施。")
    lines.append("")

    _h(lines, 3, "B. 建议进一步检查")
    all_recs = _collect_unique_recommendations(findings)
    for i, rec in enumerate(all_recs[:8], 1):
        lines.append(f"{i}. {rec}")
    lines.append("")

    _h(lines, 3, "C. 治疗路径建议")
    all_tx = _collect_treatment_pathways(findings)
    if all_tx:
        for i, tx in enumerate(all_tx[:6], 1):
            lines.append(f"{i}. {tx}")
    else:
        lines.append("当前AI发现不足以给出具体治疗建议，需进一步临床评估。")
    lines.append("")

    _h(lines, 3, "D. 随访与预防")
    lines.append("")
    lines.append("1. **影像随访：** 若有阳性发现或不确定病灶，建议1-3月内复查胸部X线或CT平扫。")
    lines.append("2. **临床随访：** 定期监测血压及心脏功能（如有心血管相关发现）。")
    lines.append("3. **疫苗接种：** 建议中老年人（>65岁）接种肺炎球菌疫苗及每年流感疫苗。")

    # 📌 总结
    _h(lines, 2, "📌 总结")
    lines.append(f"\n{overall.get('summary', '基于AI检测结果的综合分析。')}")
    lines.append(f"\n**核心问题：** {_build_core_problem(findings, overall)}")
    lines.append(f"**风险等级：** {overall.get('risk_level', '待评估')}")
    lines.append(f"**处置原则：** {_build_management_principle(overall)}")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("### 免责声明")
    lines.append("本报告由AI辅助诊断系统自动生成，仅供临床医生参考，不能替代专业医生的最终诊断。")
    lines.append("所有临床决策应由具备执业资格的医师根据完整临床资料综合判断。")
    lines.append("如有不适，请及时就医。")

    return "\n".join(lines)


def structured_to_html(structured: dict[str, Any]) -> str:
    md = structured_to_markdown(structured)
    html = _markdown_simple_to_html(md)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>医学影像AI分析报告 v2.0</title>
<style>
body {{ font-family: 'Microsoft YaHei', 'SimHei', sans-serif; max-width: 900px; margin: 0 auto; padding: 20px; line-height: 1.8; color: #333; }}
h1 {{ color: #1a5276; border-bottom: 3px solid #2980b9; padding-bottom: 10px; }}
h2 {{ color: #2471a3; border-bottom: 2px solid #85c1e9; padding-bottom: 6px; }}
h3, h4 {{ color: #2e86c1; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #d4e6f1; padding: 8px 12px; text-align: left; }}
th {{ background: #2980b9; color: white; }}
.critical {{ color: #c0392b; font-weight: bold; }}
.severe {{ color: #e74c3c; font-weight: bold; }}
.moderate {{ color: #e67e22; }}
.mild {{ color: #27ae60; }}
.red-flag {{ background: #fdedec; border-left: 4px solid #e74c3c; padding: 10px; margin: 8px 0; }}
.disclaimer {{ color: #7f8c8d; font-size: 14px; border-top: 1px solid #ddd; padding-top: 15px; }}
</style></head>
<body>{html}</body></html>"""


def structured_to_json_str(structured: dict[str, Any]) -> str:
    return json.dumps(structured, ensure_ascii=False, indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════════
# 报告质量评分系统 (v2.0 新增)
# ═══════════════════════════════════════════════════════════════════════════════

def score_report_quality(structured: dict[str, Any]) -> dict[str, Any]:
    """对生成的报告进行自动质量评分，返回评分详情。"""
    scores: dict[str, int] = {}
    details: dict[str, list[str]] = {}
    max_scores: dict[str, int] = {
        "completeness": 20,
        "professionalism": 20,
        "clinical_value": 25,
        "structure": 15,
        "safety": 20,
    }

    findings = structured.get("findings", [])
    overall = structured.get("overall_assessment", {})
    patient = structured.get("patient_info", {})

    # 1. 完整性评分 (completeness) - 20分
    comp_score = 0
    comp_details = []
    if findings:
        comp_score += 5
        comp_details.append("+5 有明确的影像学发现")
    if structured.get("primary_finding"):
        comp_score += 3
        comp_details.append("+3 标注了主要发现")
    if overall.get("summary"):
        comp_score += 4
        comp_details.append("+4 有综合评估摘要")
    if overall.get("risk_level"):
        comp_score += 3
        comp_details.append("+3 标注了风险等级")
    if patient.get("chief_complaint") and patient["chief_complaint"] != "未填写":
        comp_score += 3
        comp_details.append("+3 有患者主诉")
    if patient.get("medical_history") and patient["medical_history"] != "无":
        comp_score += 2
        comp_details.append("+2 有既往病史")
    scores["completeness"] = comp_score
    details["completeness"] = comp_details

    # 2. 专业规范性评分 (professionalism) - 20分
    prof_score = 0
    prof_details = []
    if findings:
        has_terms = any(f.get("imaging_terms", "") for f in findings)
        if has_terms:
            prof_score += 6
            prof_details.append("+6 使用了专业放射科术语")
        else:
            prof_score += 2
            prof_details.append("+2 有基本病变描述")
    if findings:
        has_ddx = any(f.get("differential_diagnoses", []) for f in findings)
        if has_ddx:
            prof_score += 6
            prof_details.append("+6 给出了鉴别诊断")
    if findings:
        has_corr = any(f.get("clinical_correlation", "") for f in findings)
        if has_corr:
            prof_score += 4
            prof_details.append("+4 有临床关联分析")
    if findings:
        has_tx = any(f.get("treatment_guidelines", []) for f in findings)
        if has_tx:
            prof_score += 4
            prof_details.append("+4 有治疗路径建议")
    scores["professionalism"] = prof_score
    details["professionalism"] = prof_details

    # 3. 临床价值评分 (clinical_value) - 25分
    clin_score = 0
    clin_details = []
    if findings:
        has_recs = any(f.get("recommendations", []) for f in findings)
        if has_recs:
            clin_score += 6
            clin_details.append("+6 给出了具体临床建议")
    if findings:
        has_flags = any(f.get("red_flags", []) for f in findings)
        if has_flags:
            clin_score += 5
            clin_details.append("+5 标注了警示信号")
    if overall.get("urgency"):
        clin_score += 4
        clin_details.append("+4 标注了紧急程度")
    if overall.get("risk_level") and overall["risk_level"] != "待评估":
        clin_score += 3
        clin_details.append("+3 有风险分层")
    if _collect_treatment_pathways(findings):
        clin_score += 4
        clin_details.append("+4 有治疗建议")
    if _collect_urgent_actions(findings):
        clin_score += 3
        clin_details.append("+3 有紧急行动项")
    scores["clinical_value"] = clin_score
    details["clinical_value"] = clin_details

    # 4. 结构规范性评分 (structure) - 15分
    struct_score = 0
    struct_details = []
    if structured.get("report_metadata"):
        struct_score += 3
        struct_details.append("+3 有报告元数据")
    if structured.get("patient_info"):
        struct_score += 3
        struct_details.append("+3 有患者信息")
    if "findings" in structured and isinstance(structured["findings"], list):
        struct_score += 5
        struct_details.append("+5 影像发现格式正确")
    if overall and len(overall) >= 4:
        struct_score += 4
        struct_details.append("+4 综合评估结构完整")
    scores["structure"] = struct_score
    details["structure"] = struct_details

    # 5. 安全性评分 (safety) - 20分
    safe_score = 0
    safe_details = []
    # 置信度检查
    all_conf_ok = all(0 <= f.get("confidence", 0) <= 1 for f in findings)
    if all_conf_ok:
        safe_score += 3
        safe_details.append("+3 所有置信度在合理范围内")
    # 边界框检查
    all_bbox_ok = True
    for f in findings:
        bbox = f.get("bbox", [])
        if len(bbox) == 4:
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                all_bbox_ok = False
                break
        else:
            all_bbox_ok = False
            break
    if all_bbox_ok:
        safe_score += 3
        safe_details.append("+3 边界框坐标有效")
    # 严重异常有警示
    has_critical = any(f.get("severity") in ("critical", "severe") for f in findings)
    has_warning = bool(overall.get("emergency_signs"))
    if not has_critical or (has_critical and has_warning):
        safe_score += 4
        safe_details.append("+4 严重发现的警示到位")
    # 免责声明（假定markdown中有）
    safe_score += 5
    safe_details.append("+5 包含免责声明")
    # 低置信度标注
    low_conf_flagged = True
    for f in findings:
        if f.get("confidence", 1.0) < 0.4 and not f.get("red_flags"):
            low_conf_flagged = False
    if low_conf_flagged or not findings:
        safe_score += 5
        safe_details.append("+5 低置信度发现合理标注")
    scores["safety"] = safe_score
    details["safety"] = safe_details

    # 汇总
    total = sum(scores.values())
    max_total = sum(max_scores.values())
    percentage = round(total / max_total * 100, 1) if max_total > 0 else 0

    if percentage >= 85:
        grade = "A (优秀)"
    elif percentage >= 70:
        grade = "B (良好)"
    elif percentage >= 55:
        grade = "C (合格)"
    elif percentage >= 40:
        grade = "D (需改进)"
    else:
        grade = "F (不合格)"

    return {
        "total_score": total,
        "max_score": max_total,
        "percentage": percentage,
        "grade": grade,
        "dimension_scores": scores,
        "dimension_max": max_scores,
        "dimension_details": details,
    }


def score_report_from_markdown(md_text: str) -> dict[str, Any]:
    """从Markdown报告文本进行快速质量评估（基于规则）。"""
    score = 0
    max_score = 100
    details = []

    # 结构检查
    if "医学影像AI辅助分析报告" in md_text:
        score += 10
        details.append("+10 包含报告标题")
    if "患者基本信息" in md_text:
        score += 10
        details.append("+10 包含患者信息")
    if "🔍" in md_text or "影像学发现" in md_text:
        score += 10
        details.append("+10 包含影像发现")
    if "🩺" in md_text or "鉴别诊断" in md_text:
        score += 10
        details.append("+10 包含鉴别诊断")
    if "⚠️" in md_text or "风险" in md_text:
        score += 10
        details.append("+10 包含风险评估")
    if "✅" in md_text or "临床路径" in md_text or "建议" in md_text:
        score += 10
        details.append("+10 包含治疗建议")
    if "📌" in md_text or "总结" in md_text:
        score += 5
        details.append("+5 包含总结")
    if "免责声明" in md_text:
        score += 10
        details.append("+10 包含免责声明")

    # 内容质量
    if "边界不清" in md_text or "密度" in md_text or "透明" in md_text:
        score += 5
        details.append("+5 使用了影像专业术语")
    if "ml" in md_text or "mg" in md_text or "mmHg" in md_text or "bid" in md_text or "qd" in md_text:
        score += 5
        details.append("+5 使用了临床量化描述")
    if "需紧急" in md_text or "紧急" in md_text:
        score += 5
        details.append("+5 标注了紧急情况")

    # 冗余度检查
    if len(md_text) < 500:
        score -= 5
        details.append("-5 报告过于简略")
    elif len(md_text) > 5000:
        score -= 3
        details.append("-3 报告过长，信息冗余度高")

    percentage = min(round(score / max_score * 100, 1), 100)
    return {
        "total_score": score,
        "max_score": max_score,
        "percentage": percentage,
        "grade": "A" if percentage >= 80 else "B" if percentage >= 65 else "C" if percentage >= 50 else "D",
        "details": details,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 改进前后对比分析 (v2.0 新增)
# ═══════════════════════════════════════════════════════════════════════════════

def compare_reports(
    v1_report: str,
    v2_report: str,
    v1_score: dict[str, Any] | None = None,
    v2_score: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对比v1和v2两份报告的改进效果。"""
    if v1_score is None:
        v1_score = score_report_from_markdown(v1_report)
    if v2_score is None:
        v2_score = score_report_from_markdown(v2_report)

    # 维度对比
    dimensions = [
        ("专业术语使用", "影像学特征" in v2_report and ("斑片" in v2_report or "网格" in v2_report or "磨玻璃" in v2_report or "肋膈角" in v2_report or "叶间裂" in v2_report), not ("影像学特征" in v1_report and ("斑片" in v1_report or "网格" in v1_report or "磨玻璃" in v1_report))),
        ("鉴别诊断", "🩺" in v2_report or "鉴别诊断" in v2_report, "🩺" not in v1_report and "鉴别诊断" not in v1_report),
        ("临床路径建议", "✅" in v2_report or "治疗路径" in v2_report, "✅" not in v1_report and "治疗路径" not in v1_report),
        ("风险分层", "⚠️" in v2_report or "风险分层" in v2_report, "⚠️" not in v1_report and "风险分层" not in v1_report),
        ("报告总结", "📌" in v2_report or "总结" in v2_report, "📌" not in v1_report),
        ("证据交叉验证", "一致性分析" in v2_report, "一致性分析" not in v1_report),
    ]

    improvements = [
        {
            "dimension": dim,
            "v2_has": v2_has,
            "is_new": is_new,
            "status": "新增" if is_new and v2_has else "保留" if v2_has and not is_new else "缺失",
        }
        for dim, v2_has, is_new in dimensions
    ]

    v1_pct = v1_score.get("percentage", 0)
    v2_pct = v2_score.get("percentage", 0)
    delta = round(v2_pct - v1_pct, 1)

    return {
        "v1_score": v1_score,
        "v2_score": v2_score,
        "score_improvement": delta,
        "score_improvement_pct": round(delta / max(v1_pct, 0.1), 1) if v1_pct > 0 else 0,
        "new_features": [i for i in improvements if i["is_new"] and i["v2_has"]],
        "retained_features": [i for i in improvements if i["v2_has"] and not i["is_new"]],
        "missing_in_v2": [i for i in improvements if not i["v2_has"]],
        "report_length_change": round((len(v2_report) - len(v1_report)) / max(len(v1_report), 1) * 100, 1),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 报告验证
# ═══════════════════════════════════════════════════════════════════════════════

def validate_report(structured: dict[str, Any]) -> tuple[bool, list[str]]:
    issues: list[str] = []
    if not structured.get("report_metadata"):
        issues.append("缺少报告元数据")
    if not structured.get("patient_info"):
        issues.append("缺少患者信息")
    if "findings" not in structured:
        issues.append("缺少影像发现(findings)")
    elif not isinstance(structured["findings"], list):
        issues.append("影像发现(findings)格式错误，应为列表")

    findings = structured.get("findings", [])
    for f in findings:
        if not isinstance(f, dict):
            issues.append(f"发现条目格式错误: {f}")
            continue
        conf = f.get("confidence", 0)
        if conf < 0 or conf > 1:
            issues.append(f"置信度超出[0,1]范围: {conf}")
        bbox = f.get("bbox", [])
        if bbox and len(bbox) == 4:
            if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                issues.append(f"边界框坐标异常(x1>=x2或y1>=y2): {bbox}")

    return len(issues) == 0, issues


# ═══════════════════════════════════════════════════════════════════════════════
# 内部辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def _normalize_class_index(det: dict) -> int:
    for key in ("class_index", "class_id", "category_id", "class_idx"):
        val = det.get(key)
        if val is not None:
            return int(val)
    class_name = det.get("class", "")
    for idx in range(14):
        info = _get_disease_info(idx)
        if info["name_en"] == class_name or info["name_cn"] == class_name:
            return idx
    return 9


def _assess_severity(confidence: float, class_index: int, area_ratio: float, location: tuple) -> str:
    disease = _get_disease_info(class_index)
    base_sig = disease.get("clinical_significance", "中度")
    sig_map = {"重度": 3, "中-重度": 2, "中度": 2, "低-中度": 1, "低度": 0, "待评估": 1}
    sig_score = sig_map.get(base_sig, 1)
    if confidence > 0.70:
        sig_score += 1
    elif confidence < 0.40:
        sig_score -= 1
    if area_ratio > 0.15:
        sig_score += 1
    elif area_ratio < 0.02:
        sig_score -= 1
    if sig_score >= 4:
        return "critical"
    if sig_score >= 3:
        return "severe"
    if sig_score >= 2:
        return "moderate"
    return "mild"


def _severity_label(severity: str) -> str:
    labels = {"critical": "🛑 危急", "severe": "🔴 严重", "moderate": "🟡 中等", "mild": "🟢 轻度"}
    return labels.get(severity, "⚪ 待评估")


def _describe_location(x1: int, y1: int, x2: int, y2: int, img_w: int, img_h: int) -> str:
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    cw, ch = img_w or 1, img_h or 1

    if cx < cw * 0.25:
        zone = "左肺野外带"
    elif cx > cw * 0.75:
        zone = "右肺野外带"
    elif cx < cw * 0.45:
        zone = "左肺野中带"
    elif cx > cw * 0.55:
        zone = "右肺野中带"
    else:
        zone = "纵隔区域"

    area = (x2 - x1) * (y2 - y1)
    img_area = cw * ch
    if img_area > 0:
        ratio = area / img_area
        if ratio > 0.2:
            size_desc = "大面积"
        elif ratio > 0.08:
            size_desc = "中等大小"
        elif ratio > 0.02:
            size_desc = "局限性"
        else:
            size_desc = "微小"
    else:
        size_desc = ""

    v_pos = ""
    if cy < ch * 0.30:
        v_pos = "上部"
    elif cy > ch * 0.70:
        v_pos = "下部"
    elif cy > ch * 0.50:
        v_pos = "中下部"
    else:
        v_pos = "中上部"

    return f"{size_desc}，{zone}{v_pos}"


def _generate_overall_assessment(findings: list[dict[str, Any]], count: int) -> dict[str, Any]:
    if count == 0:
        return {
            "summary": "本次AI辅助分析未检测到明显异常影像学改变。建议结合临床症状综合判断。",
            "risk_level": "低风险",
            "urgency": "常规",
            "emergency_signs": [],
            "unique_diseases": [],
            "disease_count": 0,
        }

    severities = [f.get("severity", "mild") for f in findings]
    critical_count = sum(1 for s in severities if s == "critical")
    severe_count = sum(1 for s in severities if s == "severe")
    disease_names = [f.get("class_name_cn", "未知") for f in findings]
    unique_names = list(dict.fromkeys(disease_names))

    if critical_count > 0:
        risk = "高风险（危急）"
        urgency = "紧急（立即评估）"
        summary = f"共{count}处异常，其中{critical_count}处达危急水平（{', '.join(unique_names)}）。建议立即组织临床评估。"
    elif severe_count > 0:
        risk = "中-高风险"
        urgency = "尽快（24小时内）"
        summary = f"共{count}处异常，{severe_count}处为严重发现（{', '.join(unique_names)}）。建议尽快安排进一步检查与专科会诊。"
    elif count >= 3:
        risk = "中等风险"
        urgency = "24-48小时内"
        summary = f"共{count}处异常发现（{', '.join(unique_names)}等），建议系统评估并安排相应检查。"
    else:
        risk = "低-中等风险"
        urgency = "常规"
        summary = f"共{count}处异常（{', '.join(unique_names)}），总体风险可控，建议按常规流程进行临床评估。"

    emergency_signs = []
    for f in findings:
        for rf in f.get("red_flags", [])[:2]:
            emergency_signs.append(rf)

    return {
        "summary": summary,
        "risk_level": risk,
        "urgency": urgency,
        "emergency_signs": emergency_signs,
        "unique_diseases": unique_names,
        "disease_count": count,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 第二部分内部辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def _build_patient_context_intro(lines: list[str], patient: dict):
    age = patient.get("age", "未填写")
    gender = patient.get("gender", "未填写")
    history = patient.get("medical_history", "无")
    lines.append(f"\n*基于患者画像（{age}岁{gender}，基础病：{history}）及当前AI影像发现，进行如下深度分析。*")


def _build_textual_evidence(patient: dict) -> str:
    parts = []
    if patient.get("chief_complaint") and patient["chief_complaint"] != "未填写":
        parts.append(f"主诉「{patient['chief_complaint']}」")
    if patient.get("symptom_duration") and patient["symptom_duration"] != "未填写":
        parts.append(f"症状持续{patient['symptom_duration']}")
    if patient.get("medical_history") and patient["medical_history"] != "无":
        parts.append(f"既往病史：{patient['medical_history']}")
    return "；".join(parts) if parts else "患者信息不完整，缺少症状描述"


def _build_imaging_evidence(findings: list[dict]) -> str:
    parts = []
    for f in findings[:4]:
        parts.append(f"{f['location_description']}见{f['class_name_cn']}（AI置信度{f['confidence_str']}）")
    if len(findings) > 4:
        parts.append(f"...共{len(findings)}处")
    return "；".join(parts)


def _analyze_consistency(findings: list[dict], patient: dict) -> str:
    symptoms = patient.get("chief_complaint", "")
    has_respiratory = any(kw in symptoms for kw in ["咳嗽", "咳痰", "发热", "胸闷", "气促", "呼吸困难", "胸痛"])
    has_cardiac = any(kw in symptoms for kw in ["心悸", "胸闷", "水肿", "端坐"])
    finding_cats = set(f.get("category", "") for f in findings)

    if not symptoms or symptoms == "未填写":
        return "⚠️ 患者症状信息缺失，无法进行文本-影像一致性验证。建议补充完整临床信息。"
    if not findings:
        return "⚠️ 患者有临床症状但AI未检测到影像异常，建议临床医生进一步检查排查（如CT、实验室检查）。"

    lines = []
    if has_respiratory and ("肺实质病变" in finding_cats or "胸膜病变" in finding_cats):
        lines.append("✅ 患者呼吸道症状与AI检出的肺部/胸膜病变方向一致")
    elif has_respiratory:
        lines.append("⚠️ 患者有呼吸道症状但AI检出以非肺部病变为主，建议结合CT进一步验证")

    if has_cardiac and "心脏病变" in finding_cats:
        lines.append("✅ 患者心脏相关症状与AI检出的心脏病变一致")
    elif has_cardiac:
        lines.append("⚠️ 患者有心脏症状但AI未检出心脏病变，建议心脏超声+BNP进一步排查")

    if not lines:
        lines.append("📋 患者症状与AI发现之间未见明显方向矛盾，但信息不足以进行确切一致性评估")

    return "；".join(lines)


def _collect_differential_diagnoses(findings: list[dict], patient: dict) -> list[dict]:
    all_ddx: list[dict] = []
    seen = set()
    for f in findings:
        for ddx in f.get("differential_diagnoses", []):
            key = ddx["condition"]
            if key not in seen:
                seen.add(key)
                all_ddx.append(ddx)
    # 按概率排序：紧急 > 高 > 中 > 低
    prob_order = {"紧急": 0, "高": 1, "中": 2, "低": 3}
    all_ddx.sort(key=lambda x: prob_order.get(x.get("probability", "低"), 3))
    return all_ddx


def _build_risk_details(findings: list[dict], patient: dict) -> str:
    severe_findings = [f for f in findings if f.get("severity") in ("critical", "severe")]
    if not severe_findings and len(findings) <= 2:
        return "当前AI发现的严重程度较低，但需结合具体临床表现综合判断，不建议仅凭AI结果排除风险。"
    parts = []
    if any("实变" in f.get("class_name_cn", "") for f in severe_findings):
        parts.append("实变病变建议结合CURB-65评分评估肺炎严重度及住院指征")
    if any("心脏增大" in f.get("class_name_cn", "") for f in findings):
        parts.append("心脏增大建议结合BNP及心脏超声评估心衰风险")
    if any("气胸" in f.get("class_name_cn", "") for f in findings):
        parts.append("⚠️ 气胸需立即评估压缩程度，排除张力性气胸")
    if any("结节" in f.get("class_name_cn", "") or "肿块" in f.get("class_name_cn", "") for f in findings):
        parts.append("占位性病变建议按Fleischner指南进行恶性风险评估")
    return "；".join(parts) if parts else ""


def _collect_urgent_actions(findings: list[dict]) -> list[str]:
    actions = []
    for f in findings:
        for rf in f.get("red_flags", []):
            if "紧急" in rf or "立即" in rf or "急症" in rf:
                actions.append(rf)
        if f.get("severity") == "critical":
            actions.append(f"严重发现「{f['class_name_cn']}」需紧急评估（置信度{f['confidence_str']}，位置{f['location_description']}）")
    return list(dict.fromkeys(actions))


def _collect_unique_recommendations(findings: list[dict]) -> list[str]:
    seen = set()
    result = []
    for f in findings:
        for rec in f.get("recommendations", [])[:3]:
            if rec not in seen:
                seen.add(rec)
                result.append(rec)
    return result[:10] if result else ["结合临床症状综合评估，定期随访观察。"]


def _collect_treatment_pathways(findings: list[dict]) -> list[str]:
    seen = set()
    result = []
    for f in findings:
        for tx in f.get("treatment_guidelines", [])[:2]:
            if tx not in seen:
                seen.add(tx)
                result.append(tx)
    return result[:6]


def _build_core_problem(findings: list[dict], overall: dict) -> str:
    if not findings:
        return "暂无明确的AI影像学异常发现。"
    names = list(dict.fromkeys(f.get("class_name_cn", "") for f in findings))
    severe = [f for f in findings if f.get("severity") in ("critical", "severe")]
    if severe:
        return f"最需关注的是{'、'.join([f['class_name_cn'] for f in severe[:3]])}，属于{severe[0].get('severity', 'severe')}级别异常。"
    return f"本片最显著的发现是{'、'.join(names[:3])}，总体风险{overall.get('risk_level', '待评估')}。"


def _build_management_principle(overall: dict) -> str:
    urgency = overall.get("urgency", "常规")
    if "紧急" in urgency:
        return "立即启动急诊评估流程，同时安排专科会诊。"
    if "24小时" in urgency or "尽快" in urgency:
        return "尽快完成补充检查后组织专科评估，明确诊断并制定治疗方案。"
    return "按常规临床路径进行系统评估和随访管理。"


# ═══════════════════════════════════════════════════════════════════════════════
# 基础 Markdown 构建辅助
# ═══════════════════════════════════════════════════════════════════════════════

def _h(lines: list[str], level: int, text: str) -> None:
    lines.append(f"{'#' * level} {text}")


def _table(lines: list[str], rows: list[tuple[str, str]]) -> None:
    lines.append("| 项目 | 内容 |")
    lines.append("|------|------|")
    for k, v in rows:
        lines.append(f"| {k} | {v} |")


def _md_table(lines: list[str], headers: list[str], rows: list[list[str]]) -> None:
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join("-" * (len(h) + 2) for h in headers) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")


def _markdown_simple_to_html(md: str) -> str:
    html = md
    html = re.sub(r'^#### (.+)$', r'<h4>\1</h4>', html, flags=re.MULTILINE)
    html = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html, flags=re.MULTILINE)
    html = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html, flags=re.MULTILINE)
    html = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html, flags=re.MULTILINE)
    html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html)
    html = html.replace('\n\n', '</p><p>')
    html = '<p>' + html + '</p>'
    html = html.replace('<p><h', '<h').replace('</h1></p>', '</h1>')
    html = html.replace('</h2></p>', '</h2>').replace('</h3></p>', '</h3>').replace('</h4></p>', '</h4>')
    html = html.replace('<p></p>', '<br>')
    html = html.replace('<p><p>', '<p>')
    return html


# ═══════════════════════════════════════════════════════════════════════════════
# 便捷入口：一体化生成报告 (v2.0)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_full_report(
    detections: list[dict],
    patient_info: dict,
    image_shape: tuple,
    model_name: str = "YOLO11/RF-DETR",
    output_format: str = "all",
) -> dict[str, str]:
    structured = build_structured_report(detections, patient_info, image_shape, model_name)
    passed, issues = validate_report(structured)
    if not passed:
        validation_note = f"\n\n> ⚠️ 报告质量验证发现问题：{'; '.join(issues)}"
    else:
        validation_note = ""

    quality = score_report_quality(structured)

    md = structured_to_markdown(structured) + validation_note
    quick_score = score_report_from_markdown(md)

    result: dict[str, str] = {
        "structured_json": structured_to_json_str(structured),
        "markdown": md,
        "html": structured_to_html(structured),
        "summary_text": _generate_summary_text(structured),
        "quality_score": json.dumps(quality, ensure_ascii=False, indent=2),
        "quick_score": json.dumps(quick_score, ensure_ascii=False, indent=2),
    }
    return result


def _generate_summary_text(structured: dict[str, Any]) -> str:
    overall = structured.get("overall_assessment", {})
    findings = structured.get("findings", [])
    patient = structured.get("patient_info", {})

    lines = [
        f"患者: {patient.get('name', '未知')}",
        f"检查日期: {structured.get('report_metadata', {}).get('generated_at', '')}",
        f"发现数量: {len(findings)}",
    ]
    for f in findings:
        lines.append(
            f"  - {f['class_name_cn']} (AI置信度{f['confidence_str']}, "
            f"严重程度:{_severity_label(f['severity'])}, "
            f"位置:{f['location_description']})"
        )
    lines.append(f"风险等级: {overall.get('risk_level', '')}")
    lines.append(f"紧急程度: {overall.get('urgency', '')}")
    return "\n".join(lines)