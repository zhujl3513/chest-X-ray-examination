"""v1.0 vs v2.0 报告对比分析脚本"""
import json
from medical_report_engine import *
from pathlib import Path

patient = {
    "name": "李明", "age": "58", "gender": "男",
    "symptoms": "咳嗽2周、咳黄痰、发热38.5°C、胸闷",
    "symptom_duration": "2周",
    "medical_history": "高血压8年、吸烟30年（20支/天）",
}

detections = [
    {"class_index": 4, "confidence": 0.85, "bbox": [180, 160, 500, 480]},
    {"class_index": 6, "confidence": 0.62, "bbox": [400, 220, 650, 450]},
    {"class_index": 8, "confidence": 0.71, "bbox": [560, 180, 720, 350]},
    {"class_index": 10, "confidence": 0.55, "bbox": [60, 420, 200, 620]},
]

# 生成v2.0报告
result_v2 = generate_full_report(detections, patient, (896, 896))
quality_v2 = json.loads(result_v2["quality_score"])
quick_v2 = json.loads(result_v2["quick_score"])

# 模拟v1.0样式报告作为对比基线（模拟旧版格式）
v1_md = """# 医学影像AI辅助分析报告

**报告生成时间：** 2026-05-11 10:00:00
**报告编号：** 20260511100000
**AI检测模型：** YOLO11/RF-DETR

## 患者基本信息
| 项目 | 内容 |
|------|------|
| 姓名 | 李明 |
| 年龄 | 58 岁 |
| 性别 | 男 |
| 检查类型 | 胸部X线正位片 |
| 主要症状 | 咳嗽2周、咳黄痰、发热38.5°C、胸闷 |
| 症状持续时间 | 2周 |
| 既往病史 | 高血压8年、吸烟30年（20支/天） |

## AI影像学发现

**共检测到 4 处异常区域：**

| 序号 | 病变类型 | 置信度 | 严重程度 | 位置描述 |
|----|------|-------|------|------|
| 1 | 实变 | 85.0% | 🛑 危急 | 中等大小，左肺野中带中上部 |
| 2 | 浸润 | 62.0% | 🟡 中等 | 中等大小，右肺野中带中上部 |
| 3 | 结节/肿块 | 71.0% | 🟡 中等 | 局限性，右肺野外带中上部 |
| 4 | 胸腔积液 | 55.0% | 🟡 中等 | 局限性，左肺野外带下部 |

### 主要发现

**主要病变：** 实变（置信度 85.0%）
**病变描述：** 肺泡腔内被病理性液体、细胞或组织填充，肺组织密度增高。X线表现为均匀致密影，可伴空气支气管征。最常见的原因为肺炎。
**位置：** 中等大小，左肺野中带中上部
**临床意义：** 重度

### 逐项详细分析

[逐项分析省略...]

## 综合分析

**风险等级：** 中-高风险
**紧急程度：** 尽快

## 临床建议
1. 急查血常规+CRP+PCT评估感染程度
2. 留取痰培养及血培养指导抗生素选择
3. 建议行胸部CT(薄层+增强)评估结节特征

## AI推理过程概述
1. **图像预处理**：灰度归一化、对比度增强、尺寸标准化
2. **深度学习特征提取**：采用YOLO11/RF-DETR目标检测架构进行多尺度特征提取
3. **病变识别与定位**：检测到4处异常，逐一分析
4. **医学知识增强**：结合14类胸部病变医学知识库，生成结构化诊断建议

---

### 免责声明
本报告由AI辅助诊断系统自动生成，仅供临床医生参考。
"""

print("=" * 70)
print("  v1.0 vs v2.0 医学报告引擎对比分析")
print("=" * 70)
print()
print(f"患者: {patient['name']}, {patient['age']}岁, {patient['gender']}")
print(f"主诉: {patient['symptoms']}")
print(f"检测发现: {len(detections)}处异常")
print()
print("=" * 70)
print("  一、质量评分对比")
print("=" * 70)
print()

quick_v1 = score_report_from_markdown(v1_md)

print(f"{'指标':<20} {'v1.0':>8} {'v2.0':>8} {'变化':>10}")
print("-" * 50)
print(f"{'快速评分':<20} {quick_v1['percentage']:>7.1f}% {quick_v2['percentage']:>7.1f}% {quick_v2['percentage'] - quick_v1['percentage']:>+9.1f}%")
print()

print("v2.0 结构化质量评分详情：")
for dim_name, dim_label in [
    ("completeness", "完整性"), ("professionalism", "专业性"),
    ("clinical_value", "临床价值"), ("structure", "结构规范"), ("safety", "安全性")
]:
    s = quality_v2["dimension_scores"].get(dim_name, 0)
    m = quality_v2["dimension_max"].get(dim_name, 1)
    bar = "█" * int(s / m * 20)
    print(f"  {dim_label:<12} [{bar:<20}] {s}/{m}")

# 快速评分详情
print()
print("v2.0 快速评分详情：")
for d in quick_v2.get("details", []):
    print(f"  {d}")

print()
print("=" * 70)
print("  二、新增功能逐项对比")
print("=" * 70)
print()

# 对比分析
comparison = compare_reports(v1_md, result_v2["markdown"])
for feat in comparison["new_features"]:
    print(f"  ✅ 新增: {feat['dimension']}")
for feat in comparison["retained_features"]:
    print(f"  🔄 保留: {feat['dimension']}")
for feat in comparison["missing_in_v2"]:
    print(f"  ❌ 缺失: {feat['dimension']}")

print()
print(f"评分提升: {comparison['score_improvement']:+0.1f} 分")
print(f"报告长度变化: {comparison['report_length_change']:+0.1f}%")

print()
print("=" * 70)
print("  三、关键改进点详细说明")
print("=" * 70)
print()

improvements = [
    {
        "改进点": "专业放射科术语",
        "v1.0": "仅用通用描述（'肺组织密度增高'等）",
        "v2.0": "每类疾病融入专业术语（如'大叶/肺段分布的均匀致密影；空气支气管征'）",
        "效果": "报告更接近真实影像科描述风格",
    },
    {
        "改进点": "鉴别诊断能力",
        "v1.0": "无鉴别诊断分析",
        "v2.0": "每类疾病含3-4个鉴别诊断，含概率排序及排除/支持依据",
        "效果": "从单一描述升级为完整的诊断推理链",
    },
    {
        "改进点": "证据交叉验证",
        "v1.0": "无文本-影像一致性分析",
        "v2.0": "整合患者主诉（文本证据）与AI发现（影像证据），给出一致性分析",
        "效果": "模拟临床MDT思维模式",
    },
    {
        "改进点": "治疗路径建议",
        "v1.0": "仅有通用'临床建议'",
        "v2.0": "包含循证治疗指南（含药物、剂量、评分工具、随访节点）",
        "效果": "可直接指导一线医师的临床决策",
    },
    {
        "改进点": "报告结构",
        "v1.0": "线性单层结构",
        "v2.0": "双部分结构：标准化AI报告 + 高阶临床决策支持，🔍🩺⚠️✅📌 分区",
        "效果": "逻辑清晰，信息分层明确，临床实用性增强",
    },
    {
        "改进点": "质量评分系统",
        "v1.0": "无评分",
        "v2.0": "五维度自动评分（完整性/专业性/临床价值/结构/安全）+ 快速评分",
        "效果": "可量化评估报告质量，指导持续优化",
    },
    {
        "改进点": "风险分层",
        "v1.0": "简单风险分级",
        "v2.0": "结合CURB-65评分、Fleischner指南等工具量化评估",
        "效果": "更精确的风险分层，指导分级诊疗",
    },
]

for i, imp in enumerate(improvements, 1):
    print(f"  {i}. **{imp['改进点']}**")
    print(f"     v1.0: {imp['v1.0']}")
    print(f"     v2.0: {imp['v2.0']}")
    print(f"     效果: {imp['效果']}")
    print()

print("=" * 70)
print("  四、v2.0 完整报告输出")
print("=" * 70)
print()

output_path = Path("e:/biyesheji/report_v2_sample.md")
output_path.write_text(result_v2["markdown"], encoding="utf-8")
print(f"v2.0 完整报告已保存至: {output_path}")

html_path = Path("e:/biyesheji/report_v2_sample.html")
html_path.write_text(result_v2["html"], encoding="utf-8")
print(f"v2.0 HTML报告已保存至: {html_path}")

json_path = Path("e:/biyesheji/report_v2_sample.json")
json_path.write_text(result_v2["structured_json"], encoding="utf-8")
print(f"v2.0 结构化JSON已保存至: {json_path}")
print()

print("=== 全流程测试完成 ===")