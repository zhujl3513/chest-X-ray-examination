"""医学影像报告生成引擎。

检测结果 → 结构化中间格式 → 自然语言报告 + 临床建议
纯Python实现，不依赖外部LLM/VLM即可生成专业级中文医学报告。
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════════════════════════════
# 14类胸部X线病变医学知识库
# ═══════════════════════════════════════════════════════════════════════════════

_DISEASE_KNOWLEDGE: dict[int, dict[str, Any]] = {
    0: {
        "name_en": "Aortic enlargement",
        "name_cn": "主动脉增宽",
        "category": "血管性病变",
        "description": "主动脉影增宽，常见于高血压、动脉粥样硬化、主动脉瘤等。X线表现为纵隔影增宽，主动脉结突出。",
        "clinical_significance": "中度",
        "common_causes": ["高血压", "动脉粥样硬化", "主动脉瓣病变", "年龄相关性改变"],
        "recommendations": [
            "建议测量血压，评估高血压控制情况",
            "必要时行胸部CT血管成像(CTA)进一步评估主动脉直径",
            "心血管内科随访"
        ],
        "red_flags": ["主动脉直径>5cm需紧急评估", "伴胸痛需排除主动脉夹层"]
    },
    1: {
        "name_en": "Atelectasis",
        "name_cn": "肺不张",
        "category": "肺实质病变",
        "description": "肺组织含气量减少，肺容积缩小。X线表现为局部密度增高影，可伴叶间裂移位、膈肌抬高。常见于气道阻塞（痰栓、肿瘤）、胸腔积液压迫或术后。",
        "clinical_significance": "中-重度",
        "common_causes": ["气道阻塞(痰栓/异物/肿瘤)", "胸腔积液压迫", "气胸", "术后", "长期卧床"],
        "recommendations": [
            "鼓励深呼吸、咳嗽排痰、体位引流",
            "必要时行支气管镜检查排除气道阻塞",
            "若持续不缓解，建议胸部CT平扫明确原因",
            "呼吸内科随访"
        ],
        "red_flags": ["大面积肺不张致低氧血症需紧急处理", "伴发热需排查阻塞性肺炎"]
    },
    2: {
        "name_en": "Calcification",
        "name_cn": "钙化",
        "category": "良性改变",
        "description": "肺内或淋巴结钙化灶，多为陈旧性病变的愈合表现（如结核、组织胞浆菌病）。X线表现为高密度点状或结节状影。单纯钙化通常为良性。",
        "clinical_significance": "低度",
        "common_causes": ["陈旧性结核感染", "陈旧性真菌感染", "职业性粉尘暴露", "年龄相关性"],
        "recommendations": [
            "单纯钙化灶无需特殊处理",
            "若钙化形态不规则或伴软组织成分，建议CT进一步评估",
            "定期随访观察"
        ],
        "red_flags": ["爆米花样钙化需排除错构瘤", "泥沙样钙化伴结节需排除恶性"]
    },
    3: {
        "name_en": "Cardiomegaly",
        "name_cn": "心脏增大",
        "category": "心脏病变",
        "description": "心影增大，心胸比率>0.5。X线表现为心影向左右扩大。常见于心衰、心肌病、心包积液、瓣膜病变等。",
        "clinical_significance": "重度",
        "common_causes": ["心力衰竭", "扩张型心肌病", "心包积液", "瓣膜性心脏病", "高血压性心脏病"],
        "recommendations": [
            "建议行心脏超声(UCG)评估心腔大小及心功能",
            "检测BNP/NT-proBNP协助判断心衰",
            "心电图排除心律失常",
            "心内科随访，控制血压和液体入量"
        ],
        "red_flags": ["急性心衰表现(呼吸困难、端坐呼吸)需紧急处理", "伴胸痛需排除急性冠脉综合征"]
    },
    4: {
        "name_en": "Consolidation",
        "name_cn": "实变",
        "category": "肺实质病变",
        "description": "肺泡腔内被病理性液体、细胞或组织填充，肺组织密度增高。X线表现为均匀致密影，可伴空气支气管征。最常见的原因为肺炎。",
        "clinical_significance": "重度",
        "common_causes": ["细菌性肺炎(肺炎链球菌最常见)", "病毒性肺炎", "吸入性肺炎", "肺水肿", "肺泡出血"],
        "recommendations": [
            "急查血常规+CRP+PCT评估感染程度",
            "留取痰培养及血培养指导抗生素选择",
            "经验性抗生素治疗(覆盖社区获得性肺炎常见病原体)",
            "监测血氧饱和度，必要时氧疗",
            "72小时后评估疗效，若无效需调整方案"
        ],
        "red_flags": ["大面积实变伴低氧血症需住院", "伴脓毒症休克需ICU", "免疫低下宿主需覆盖特殊病原体"]
    },
    5: {
        "name_en": "ILD",
        "name_cn": "间质性肺病",
        "category": "间质性病变",
        "description": "一组以肺间质(肺泡壁、血管周围组织)弥漫性炎症和纤维化为特征的疾病群。X线表现为网格状、蜂窝状或磨玻璃样改变。",
        "clinical_significance": "中-重度",
        "common_causes": ["特发性肺纤维化(IPF)", "结缔组织病相关ILD", "过敏性肺炎", "药物性肺损伤", "职业性粉尘暴露"],
        "recommendations": [
            "建议行高分辨率CT(HRCT)明确ILD类型和分布",
            "肺功能检查(含弥散功能)",
            "风湿免疫科会诊排除结缔组织病",
            "呼吸内科随访，评估抗纤维化治疗适应症"
        ],
        "red_flags": ["急性加重期需紧急处理", "伴明显低氧需长期氧疗评估"]
    },
    6: {
        "name_en": "Infiltration",
        "name_cn": "浸润",
        "category": "肺实质病变",
        "description": "肺组织内异常物质(炎性细胞、液体)的弥漫性或局限性聚集。X线表现为片状模糊影，边界不清。常见于肺炎早期、肺水肿、过敏性肺炎等。",
        "clinical_significance": "中度",
        "common_causes": ["感染性肺炎(细菌/病毒/真菌)", "肺水肿", "过敏性肺炎", "嗜酸性粒细胞肺炎"],
        "recommendations": [
            "结合临床症状(发热、咳嗽、咳痰)判断感染性可能",
            "必要时查血常规+CRP辅助判断",
            "若考虑感染，按社区获得性肺炎指南处理",
            "随访胸片观察吸收情况"
        ],
        "red_flags": ["快速进展的浸润影需排除ARDS", "免疫抑制患者需覆盖机会性感染"]
    },
    7: {
        "name_en": "Lung Opacity",
        "name_cn": "肺透明度降低",
        "category": "肺实质病变",
        "description": "肺野透亮度弥漫性或局限性降低，反映肺组织密度增高。可由肺炎、肺水肿、肺不张、胸腔积液等多种原因引起。",
        "clinical_significance": "中度",
        "common_causes": ["肺炎", "肺水肿", "肺不张", "胸腔积液", "肺出血"],
        "recommendations": [
            "需结合透明度降低的具体形态和分布判断病因",
            "必要时行胸部CT进一步明确",
            "结合临床症状综合评估"
        ],
        "red_flags": ["急性弥漫性肺透明度降低需排除ARDS或心源性肺水肿"]
    },
    8: {
        "name_en": "Nodule/Mass",
        "name_cn": "结节/肿块",
        "category": "占位性病变",
        "description": "肺内局灶性密度增高影。结节指直径≤3cm的病变，肿块指直径>3cm。X线表现为类圆形或不规则形高密度影。需警惕恶性肿瘤可能。",
        "clinical_significance": "中-重度",
        "common_causes": ["肺原发恶性肿瘤", "转移瘤", "良性肿瘤(错构瘤)", "炎性假瘤", "结核球"],
        "recommendations": [
            "建议行胸部CT(薄层+增强)评估结节特征(大小、边缘、密度)",
            "根据结节风险分层(Fleischner指南)制定随访或进一步检查计划",
            "若恶性风险高，建议PET-CT和/或穿刺活检",
            "胸外科/呼吸内科/肿瘤科多学科会诊"
        ],
        "red_flags": ["分叶、毛刺、胸膜凹陷征需高度警惕恶性", "短期增大需积极处理"]
    },
    9: {
        "name_en": "Other lesion",
        "name_cn": "其他病变",
        "category": "其他病变",
        "description": "AI模型检测到无法归入上述类别的异常区域。可能为罕见病变、非典型表现或模型置信度较低的潜在异常。需临床医生结合经验综合判断。",
        "clinical_significance": "待评估",
        "common_causes": ["非典型感染", "罕见肿瘤", "先天性异常", "医源性改变", "假阳性(需排除)"],
        "recommendations": [
            "建议由影像科资深医生复核确认",
            "必要时行CT进一步明确性质",
            "结合临床症状和实验室检查综合判断",
            "动态随访观察变化"
        ],
        "red_flags": ["若有临床症状且影像持续存在，需积极排查"]
    },
    10: {
        "name_en": "Pleural effusion",
        "name_cn": "胸腔积液",
        "category": "胸膜病变",
        "description": "胸膜腔内异常液体积聚。X线表现为肋膈角变钝或消失，大量积液时呈大片均匀致密影。可由心衰、感染、肿瘤、低蛋白等多种原因引起。",
        "clinical_significance": "中度",
        "common_causes": ["心力衰竭", "肺炎旁积液", "结核性胸膜炎", "恶性肿瘤胸膜转移", "低蛋白血症"],
        "recommendations": [
            "行胸腔超声定位并评估积液量",
            "必要时行诊断性胸腔穿刺(送检常规、生化、ADA、细胞学、培养)",
            "Light标准区分漏出液和渗出液",
            "病因治疗(心衰者利尿、感染者抗感染、肿瘤者抗癌治疗)",
            "大量积液有症状者可治疗性引流"
        ],
        "red_flags": ["大量积液伴呼吸困难需紧急引流", "血性积液需警惕恶性肿瘤或结核"]
    },
    11: {
        "name_en": "Pleural thickening",
        "name_cn": "胸膜增厚",
        "category": "胸膜病变",
        "description": "胸膜组织增厚，可为局限性或弥漫性。X线表现为沿胸壁的带状或片状密度增高影。常见于陈旧性胸膜炎、石棉暴露、脓胸后等。",
        "clinical_significance": "低-中度",
        "common_causes": ["陈旧性胸膜炎", "脓胸后改变", "石棉暴露相关", "结核性胸膜炎后遗症", "胸部放疗后"],
        "recommendations": [
            "轻度局限性胸膜增厚多为良性，定期随访即可",
            "广泛或进行性增厚建议胸部CT评估",
            "若有石棉暴露史，需警惕间皮瘤可能",
            "呼吸内科定期随访"
        ],
        "red_flags": ["弥漫性胸膜增厚伴胸痛需排除间皮瘤", "进行性加重需积极排查病因"]
    },
    12: {
        "name_en": "Pneumothorax",
        "name_cn": "气胸",
        "category": "胸膜病变",
        "description": "胸膜腔内异常气体聚集，导致肺组织被压缩。X线表现为肺野外带无肺纹理透亮带，可见脏层胸膜线。可自发性（瘦高体型青年）或继发性（COPD、外伤）。",
        "clinical_significance": "重度",
        "common_causes": ["自发性(肺大泡破裂)", "外伤性", "继发性(COPD/肺结核/肺纤维化)", "医源性(穿刺/机械通气)"],
        "recommendations": [
            "评估气胸压缩程度(轻/中/重度)",
            "少量气胸(<20%)无基础肺病者可观察、吸氧",
            "中大量气胸或有症状者行胸腔闭式引流",
            "复发性气胸考虑胸膜固定术或胸腔镜手术",
            "胸外科/呼吸内科紧急会诊"
        ],
        "red_flags": ["张力性气胸是急症(纵隔移位、休克)需立即穿刺减压", "双侧气胸需紧急处理"]
    },
    13: {
        "name_en": "Pulmonary fibrosis",
        "name_cn": "肺纤维化",
        "category": "间质性病变",
        "description": "肺组织过度纤维化增生，正常肺泡结构被瘢痕组织替代。X线表现为网格状、蜂窝状改变，肺容积缩小。常见于特发性肺纤维化(IPF)或继发于结缔组织病。",
        "clinical_significance": "重度",
        "common_causes": ["特发性肺纤维化(IPF)", "结缔组织病相关", "药物性(博来霉素/胺碘酮)", "职业性(矽肺/石棉肺)", "放射性肺炎后"],
        "recommendations": [
            "建议行高分辨率CT(HRCT)明确纤维化类型(UIP/NSIP等)",
            "肺功能检查(含弥散功能DLCO)",
            "风湿免疫科会诊排除继发性因素",
            "评估抗纤维化药物(尼达尼布/吡非尼酮)适应症",
            "长期氧疗评估，肺移植评估(终末期)",
            "呼吸内科定期随访"
        ],
        "red_flags": ["急性加重(呼吸困难急速恶化)需紧急处理", "重度低氧需长期家庭氧疗"]
    }
}


def _get_disease_info(class_index: int) -> dict[str, Any]:
    """获取指定类别索引的疾病知识。"""
    return _DISEASE_KNOWLEDGE.get(class_index, {
        "name_en": "Unknown",
        "name_cn": "未分类病变",
        "category": "待分类",
        "description": "检测到异常区域，但AI模型无法将其归入已知类别。建议人工复核确认。",
        "clinical_significance": "待评估",
        "common_causes": ["待进一步检查确认"],
        "recommendations": ["建议由影像科医生复核确认", "必要时行CT进一步明确"],
        "red_flags": []
    })


# ═══════════════════════════════════════════════════════════════════════════════
# 结构化报告中间格式
# ═══════════════════════════════════════════════════════════════════════════════

def build_structured_report(
    detections: list[dict],
    patient_info: dict,
    image_shape: tuple,
    model_name: str = "RF-DETR/YOLO11",
) -> dict[str, Any]:
    """从检测结果构建结构化医学报告(JSON格式)。

    这是报告生成的核心步骤：将原始检测结果转换为包含
    医学知识增强的标准化中间格式。
    """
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
            "clinical_significance": disease["clinical_significance"],
            "common_causes": disease["common_causes"],
            "recommendations": disease["recommendations"],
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
# 结构化报告 → Markdown报告
# ═══════════════════════════════════════════════════════════════════════════════

def structured_to_markdown(structured: dict[str, Any]) -> str:
    """将结构化报告转换为专业Markdown医学报告。"""
    meta = structured["report_metadata"]
    patient = structured["patient_info"]
    findings = structured.get("findings", [])
    overall = structured.get("overall_assessment", {})

    lines: list[str] = []
    _h(lines, 1, "医学影像AI辅助分析报告")
    lines.append(f"\n**报告生成时间：** {meta['generated_at']}")
    lines.append(f"**报告编号：** {meta['report_id']}")
    lines.append(f"**AI检测模型：** {meta['model']}")
    lines.append("")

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

    _h(lines, 2, "AI影像学发现")
    if not findings:
        lines.append("\n**本次AI分析未检测到明显病理性改变。**")
        lines.append("建议结合临床症状综合判断，必要时短期随访复查。\n")
    else:
        detection_count = meta["total_findings"]
        lines.append(f"\n**共检测到 {detection_count} 处异常区域：**\n")

        headers = ["序号", "病变类型", "置信度", "严重程度", "位置描述"]
        rows = [[
            str(f["id"]),
            f["class_name_cn"],
            f["confidence_str"],
            _severity_label(f["severity"]),
            f["location_description"],
        ] for f in findings]
        _md_table(lines, headers, rows)
        lines.append("")

        _h(lines, 3, "主要发现")
        primary = structured.get("primary_finding", {})
        if primary:
            lines.append(f"\n**主要病变：** {primary['class_name_cn']}（置信度 {primary['confidence_str']}）")
            lines.append(f"**病变描述：** {primary['description']}")
            lines.append(f"**位置：** {primary['location_description']}")
            lines.append(f"**临床意义：** {primary['clinical_significance']}")

        _h(lines, 3, "逐项详细分析")
        for f in findings:
            _h(lines, 4, f"发现 {f['id']}：{f['class_name_cn']}")
            lines.append(f"\n- **类别：** {f['category']}")
            lines.append(f"- **AI置信度：** {f['confidence_str']}")
            lines.append(f"- **病变描述：** {f['description']}")
            lines.append(f"- **位置：** {f['location_description']}")
            lines.append(f"- **严重程度评估：** {_severity_label(f['severity'])}")
            lines.append(f"- **可能原因：** {'; '.join(f['common_causes'])}")
            if f["red_flags"]:
                lines.append(f"- **⚠️ 警示信号：** {'; '.join(f['red_flags'])}")

    _h(lines, 2, "综合分析")
    lines.append(f"\n{overall.get('summary', '基于AI检测结果的综合分析。')}")
    lines.append(f"\n**风险等级：** {overall.get('risk_level', '待评估')}")
    lines.append(f"\n**紧急程度：** {overall.get('urgency', '常规')}")

    _h(lines, 2, "临床建议")
    all_recs: list[str] = []
    for f in findings:
        for rec in f.get("recommendations", [])[:3]:
            if rec not in all_recs:
                all_recs.append(rec)
    if not all_recs:
        all_recs.append("结合临床症状综合评估，定期随访观察。")
    for i, rec in enumerate(all_recs[:12], 1):
        lines.append(f"{i}. {rec}")

    if overall.get("emergency_signs"):
        lines.append("")
        _h(lines, 3, "⚠️ 紧急警示")
        for sign in overall["emergency_signs"]:
            lines.append(f"- **{sign}**")

    lines.append("")
    _h(lines, 2, "AI推理过程概述")
    lines.append("")
    lines.append("1. **图像预处理**：灰度归一化、对比度增强、尺寸标准化")
    lines.append(f"2. **深度学习特征提取**：采用{meta['model']}目标检测架构进行多尺度特征提取")
    lines.append(f"3. **病变识别与定位**：检测到{meta['total_findings']}处异常，逐一分析")
    lines.append("4. **医学知识增强**：结合14类胸部病变医学知识库，生成结构化诊断建议")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("### 免责声明")
    lines.append("本报告由AI辅助诊断系统自动生成，仅供临床医生参考，不能替代专业医生的最终诊断。")
    lines.append("所有临床决策应由具备执业资格的医师根据完整临床资料综合判断。")
    lines.append("如有不适，请及时就医。")

    return "\n".join(lines)


def structured_to_html(structured: dict[str, Any]) -> str:
    """将结构化报告转换为HTML格式（适合前端展示）。"""
    md = structured_to_markdown(structured)
    html = _markdown_simple_to_html(md)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>医学影像AI分析报告</title>
<style>
body {{ font-family: 'Microsoft YaHei', 'SimHei', sans-serif; max-width: 900px; margin: 0 auto; padding: 20px; line-height: 1.8; color: #333; }}
h1 {{ color: #1a5276; border-bottom: 3px solid #2980b9; padding-bottom: 10px; }}
h2 {{ color: #2471a3; border-bottom: 2px solid #85c1e9; padding-bottom: 6px; }}
h3, h4 {{ color: #2e86c1; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
th, td {{ border: 1px solid #d4e6f1; padding: 8px 12px; text-align: left; }}
th {{ background: #2980b9; color: white; }}
.severity-high {{ color: #c0392b; font-weight: bold; }}
.severity-medium {{ color: #e67e22; font-weight: bold; }}
.severity-low {{ color: #27ae60; }}
.red-flag {{ background: #fdedec; border-left: 4px solid #e74c3c; padding: 10px; margin: 8px 0; }}
.disclaimer {{ color: #7f8c8d; font-size: 14px; border-top: 1px solid #ddd; padding-top: 15px; }}
</style></head>
<body>{html}</body></html>"""


def structured_to_json_str(structured: dict[str, Any]) -> str:
    """结构化报告序列化为JSON字符串。"""
    return json.dumps(structured, ensure_ascii=False, indent=2, default=str)


# ═══════════════════════════════════════════════════════════════════════════════
# 报告验证
# ═══════════════════════════════════════════════════════════════════════════════

def validate_report(structured: dict[str, Any]) -> tuple[bool, list[str]]:
    """验证结构化报告质量，返回(通过, 问题列表)。"""
    issues: list[str] = []

    if not structured.get("report_metadata"):
        issues.append("缺少报告元数据")
    if not structured.get("patient_info"):
        issues.append("缺少患者信息")
    if "findings" not in structured:
        issues.append("缺少影像发现(fieldings)")
    elif not isinstance(structured["findings"], list):
        issues.append("影像发现(fieldings)格式错误，应为列表")

    findings = structured.get("findings", [])
    for f in findings:
        if not isinstance(f, dict):
            issues.append(f"发现条目格式错误: {f}")
            continue
        if f.get("confidence", 0) < 0 or f.get("confidence", 0) > 1:
            issues.append(f"置信度超出[0,1]范围: {f.get('confidence')}")
        if "bbox" in f:
            bbox = f["bbox"]
            if len(bbox) != 4:
                issues.append(f"边界框格式错误(应为4元素): {bbox}")
            elif bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                issues.append(f"边界框坐标异常(x1>=x2或y1>=y2): {bbox}")

    return len(issues) == 0, issues


# ═══════════════════════════════════════════════════════════════════════════════
# 内部辅助函数
# ═══════════════════════════════════════════════════════════════════════════════

def _normalize_class_index(det: dict) -> int:
    """统一获取类别索引(兼容多种key格式)。"""
    for key in ("class_index", "class_id", "category_id", "class_idx"):
        val = det.get(key)
        if val is not None:
            return int(val)
    class_name = det.get("class", "")
    for idx in range(14):
        info = _get_disease_info(idx)
        if info["name_en"] == class_name or info["name_cn"] == class_name:
            return idx
    return 9  # 默认"其他病变"


def _assess_severity(
    confidence: float,
    class_index: int,
    area_ratio: float,
    location: tuple,
) -> str:
    """综合评估单个发现的严重程度：mild/moderate/severe/critical。"""
    disease = _get_disease_info(class_index)
    base_sig = disease.get("clinical_significance", "中度")

    sig_score = {"重度": 3, "中-重度": 2, "中度": 2, "低-中度": 1, "低度": 0, "待评估": 1}.get(base_sig, 1)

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


def _describe_location(
    x1: int, y1: int, x2: int, y2: int,
    img_w: int, img_h: int,
) -> str:
    """描述检测框在图像中的位置。"""
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    cw, ch = img_w or 1, img_h or 1

    h_pos = "左侧" if cx < cw * 0.4 else "右侧" if cx > cw * 0.6 else "中部"
    v_pos = "上部" if cy < ch * 0.35 else "下部" if cy > ch * 0.65 else "中部"

    zone = f"{h_pos}{v_pos}"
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

    size_desc = ""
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

    return f"{size_desc}，{zone}"


def _generate_overall_assessment(
    findings: list[dict[str, Any]],
    count: int,
) -> dict[str, Any]:
    """生成综合评估。"""
    if count == 0:
        return {
            "summary": "本次AI辅助分析未检测到明显异常影像学改变。",
            "risk_level": "低风险",
            "urgency": "常规",
            "emergency_signs": [],
        }

    severities = [f.get("severity", "mild") for f in findings]
    critical_count = sum(1 for s in severities if s == "critical")
    severe_count = sum(1 for s in severities if s == "severe")
    disease_names = [f.get("class_name_cn", "未知") for f in findings]
    unique_names = list(dict.fromkeys(disease_names))

    if critical_count > 0:
        risk = "高风险（危急）"
        urgency = "紧急"
        summary = f"检测到{count}处异常，其中{critical_count}处达到危急水平（{', '.join(unique_names)}）。建议立即临床评估。"
    elif severe_count > 0:
        risk = "中-高风险"
        urgency = "尽快"
        summary = f"检测到{count}处异常，其中{severe_count}处为严重发现（{', '.join(unique_names)}）。建议尽快安排进一步检查。"
    elif count >= 3:
        risk = "中等风险"
        urgency = "24小时内"
        summary = f"多处异常发现（{', '.join(unique_names)}等{count}处），建议系统评估并安排进一步检查。"
    else:
        risk = "低-中等风险"
        urgency = "常规"
        summary = f"检测到{count}处异常（{', '.join(unique_names)}），总体风险可控，建议按常规流程进行临床评估。"

    emergency_signs = []
    for f in findings:
        for rf in f.get("red_flags", []):
            emergency_signs.append(rf)

    return {
        "summary": summary,
        "risk_level": risk,
        "urgency": urgency,
        "emergency_signs": emergency_signs,
        "unique_diseases": unique_names,
        "disease_count": count,
    }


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
    """简易Markdown→HTML转换(用于报告嵌入)。"""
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
# 便捷入口：一体化生成报告
# ═══════════════════════════════════════════════════════════════════════════════

def generate_full_report(
    detections: list[dict],
    patient_info: dict,
    image_shape: tuple,
    model_name: str = "YOLO11/RF-DETR",
    output_format: str = "all",
) -> dict[str, str]:
    """一站式生成完整医学报告(多种格式)。

    Args:
        detections: 检测结果列表，每项含bbox/class/confidence等
        patient_info: 患者信息，含name/age/gender/symptoms等
        image_shape: (H, W)原图尺寸
        model_name: 模型名称(用于报告中显示)
        output_format: 输出格式，"all"返回所有格式

    Returns:
        dict with keys: structured_json, markdown, html, summary_text
    """
    structured = build_structured_report(detections, patient_info, image_shape, model_name)
    passed, issues = validate_report(structured)
    if not passed:
        validation_note = f"\n\n> ⚠️ 报告质量验证发现问题：{'; '.join(issues)}"
    else:
        validation_note = ""

    result: dict[str, str] = {
        "structured_json": structured_to_json_str(structured),
        "markdown": structured_to_markdown(structured) + validation_note,
        "html": structured_to_html(structured),
        "summary_text": _generate_summary_text(structured),
    }
    return result


def _generate_summary_text(structured: dict[str, Any]) -> str:
    """生成简短纯文本摘要（适合嵌入数据库或移动端展示）。"""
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
            f"  - {f['class_name_cn']} (置信度{f['confidence_str']}, "
            f"严重程度:{_severity_label(f['severity'])}, "
            f"位置:{f['location_description']})"
        )
    lines.append(f"风险等级: {overall.get('risk_level', '')}")
    lines.append(f"紧急程度: {overall.get('urgency', '')}")
    return "\n".join(lines)