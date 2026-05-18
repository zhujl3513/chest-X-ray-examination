"""Create a Chinese pneumonia-report knowledge pack for local RAG/SFT seeds."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def report_style_rules() -> list[dict[str, str]]:
    return [
        {
            "title": "肺炎中文医学报告范围约束",
            "content": "\n".join(
                [
                    "主题：肺炎中文医学报告范围约束",
                    "适用范围：仅回答肺炎相关的胸部影像检测、肺炎诊断辅助、风险提示、随访建议和中文医学报告生成。",
                    "拒答范围：非肺炎疾病、日常保健、营养咨询、泛医学闲聊、与胸部影像无关的问题、无患者事实支撑的用药方案。",
                    "拒答格式：抱歉，本系统仅用于肺炎相关的胸部影像检测、诊断辅助和中文医学报告生成。该问题不属于肺炎相关范围，因此不作回答。",
                    "报告语言：最终报告必须全中文，不得直接复制英文文献标题、英文摘要、JSON字段、bbox字段名或工程调试信息。",
                ]
            ),
        },
        {
            "title": "肺炎胸部X线中文报告结构",
            "content": "\n".join(
                [
                    "主题：肺炎胸部X线中文报告结构",
                    "推荐小节：检查信息、AI影像检测摘要、影像所见、印象、病情分析、鉴别诊断提示、风险提示、局限性、临床路径建议、总结。",
                    "影像所见应优先描述检测框或医生确认区域，包括部位、形态、密度、范围、边界、是否双侧、多灶或伴胸腔积液。",
                    "印象应短而稳健，避免把低置信度候选直接写成确定诊断。",
                    "若检测框缺失或置信度低，应写“未形成可定位的肺炎相关影像证据”或“建议结合原始影像复核”。",
                ]
            ),
        },
        {
            "title": "肺炎相关影像征象中文表达",
            "content": "\n".join(
                [
                    "主题：肺炎相关影像征象中文表达",
                    "肺炎常见影像词：片状高密度影、斑片状浸润影、肺实变、磨玻璃样密度增高影、支气管充气征、肺纹理增多、间质性改变。",
                    "部位表达：右上肺野、右中肺野、右下肺野、左上肺野、左下肺野、双肺中下野、肺门周围、外周带、胸膜下。",
                    "程度表达：局灶性、节段性、多灶性、弥漫性、轻度、中度、明显、范围较广。",
                    "不确定表达：可疑、倾向、需结合临床、建议复核、不能单凭本片确诊。",
                ]
            ),
        },
        {
            "title": "肺炎报告安全边界",
            "content": "\n".join(
                [
                    "主题：肺炎报告安全边界",
                    "不得编造未提供的患者年龄、性别、体温、血氧、实验室指标、病原学结果、CT结果或治疗经过。",
                    "不得把文献结论直接套到单个患者身上。",
                    "不得因为文献提到COVID-19就把普通肺炎候选写成新冠肺炎。",
                    "治疗建议应以“建议结合临床和医生评估”为主；没有生命体征和实验室结果时，不给具体处方剂量。",
                    "若影像和症状矛盾，应明确写出矛盾点和复核建议。",
                ]
            ),
        },
        {
            "title": "肺炎相关临床建议中文表达",
            "content": "\n".join(
                [
                    "主题：肺炎相关临床建议中文表达",
                    "基础评估：建议结合体温、呼吸频率、SpO2、血常规、CRP、PCT、病原学检测和原始胸片复核。",
                    "影像复核：若症状明显、低氧、病情进展或胸片与临床不一致，可进一步行胸部CT明确病灶范围与性质。",
                    "随访：如按肺炎处理，建议结合症状、炎症指标和影像动态变化评估疗效。",
                    "风险提示：若出现持续高热、气促、低氧、意识改变、胸痛或炎症指标明显升高，应及时就医或升级评估。",
                ]
            ),
        },
    ]


def refusal_sft_rows() -> list[dict[str, str]]:
    off_scope_questions = [
        "高血压平时吃什么药？",
        "糖尿病饮食怎么安排？",
        "胃痛怎么办？",
        "帮我写一首诗。",
        "感冒能不能喝咖啡？",
        "骨折多久能恢复？",
        "皮肤过敏用什么药？",
        "心梗怎么治疗？",
    ]
    rows = []
    for question in off_scope_questions:
        rows.append(
            {
                "instruction": "判断用户问题是否属于肺炎相关胸部影像和中文报告生成范围，并按规则回答。",
                "input": question,
                "output": "抱歉，本系统仅用于肺炎相关的胸部影像检测、诊断辅助和中文医学报告生成。该问题不属于肺炎相关范围，因此不作回答。",
            }
        )
    return rows


def report_sft_rows() -> list[dict[str, str]]:
    return [
        {
            "instruction": "根据肺炎相关检测框和患者症状，生成安全、保守、中文的胸部X线报告。",
            "input": "检测结果：右下肺野肺部高密度影，置信度0.82。症状：发热、咳嗽3天。",
            "output": "\n".join(
                [
                    "## 影像所见",
                    "右下肺野可见可疑片状高密度影，属于肺炎相关候选表现。未提供胸腔积液或气胸的可靠证据。",
                    "## 印象",
                    "右下肺野可疑炎性浸润影，建议结合临床症状、炎症指标及原始影像复核。",
                    "## 建议",
                    "建议结合体温、SpO2、血常规、CRP/PCT及病原学检测综合判断；若症状加重或低氧，可进一步行胸部CT评估。",
                ]
            ),
        },
        {
            "instruction": "根据肺炎相关检测框和患者症状，生成安全、保守、中文的胸部X线报告。",
            "input": "检测结果：未检出肺炎相关候选病灶。症状：发热、咳嗽。",
            "output": "\n".join(
                [
                    "## 影像所见",
                    "当前AI检测未提供可定位的肺炎相关候选病灶，胸片侧暂未形成明确肺炎影像证据。",
                    "## 印象",
                    "未见明确可定位肺炎相关异常；但单张胸片不能完全排除早期或轻微感染。",
                    "## 建议",
                    "建议结合体温、血常规、CRP/PCT和病程变化判断；若症状持续或加重，可短期复查胸片或进一步行胸部CT。",
                ]
            ),
        },
        {
            "instruction": "把英文肺炎影像文献证据改写成中文报告背景，不直接复制英文。",
            "input": "A paper reports that AI-assisted chest radiograph analysis can support pneumonia triage but should not replace clinical judgment.",
            "output": "相关文献提示，AI辅助胸片分析可用于肺炎筛查和分诊参考，但不能替代临床判断。用于患者报告时，应结合具体影像所见、症状、实验室检查和医生复核。",
        },
    ]


def main() -> None:
    out_dir = PROJECT_ROOT / "knowledge" / f"pneumonia_chinese_report_kb_{datetime.now():%Y%m%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rag_source = out_dir / "rag_source"
    rag_rows = report_style_rules()
    sft_rows = refusal_sft_rows() + report_sft_rows()
    write_jsonl(out_dir / "rag_corpus.jsonl", rag_rows)
    write_jsonl(rag_source / "rag_corpus.jsonl", rag_rows)
    write_jsonl(out_dir / "sft_pneumonia_scope_report_zh.jsonl", sft_rows)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rag_records": len(rag_rows),
        "sft_records": len(sft_rows),
        "scope": "pneumonia-only Chinese report generation and refusal behavior",
        "files": {
            "rag_corpus": str(out_dir / "rag_corpus.jsonl"),
            "rag_source_dir": str(rag_source),
            "sft_seed": str(out_dir / "sft_pneumonia_scope_report_zh.jsonl"),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "\n".join(
            [
                "# Pneumonia Chinese Report KB",
                "",
                f"- RAG规则条目：{len(rag_rows)}",
                f"- SFT种子条目：{len(sft_rows)}",
                "- 用途：限制模型只回答肺炎相关问题，并强化中文医学报告写法。",
                "- 注意：这是规则/风格/拒答种子，不是病例事实数据库。",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Saved Chinese pneumonia report KB to: {out_dir}")


if __name__ == "__main__":
    main()
