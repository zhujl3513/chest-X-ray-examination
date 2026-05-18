from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_SUMMARY = Path(r"C:\Users\46523\Desktop\yolo\batch_20260427_092543\summary_zh_positive_final.json")


def issue_bucket(issue: str) -> str:
    text = str(issue or "")
    if "未提供可安全复用" in text or "未由MedGemma" in text:
        return "vlm_no_reusable_visual_facts"
    if "印象" in text:
        return "report_impression_quality"
    if "偏短" in text:
        return "report_too_short"
    if "工程" in text or "JSON" in text or "英文" in text:
        return "model_output_format"
    if "定位" in text:
        return "localization_missing_or_unsupported"
    return "other"


def main() -> None:
    summary_path = DEFAULT_SUMMARY
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = data.get("cases", [])
    total = len(cases)
    accepted = [item for item in cases if item.get("accepted_formal_report")]
    blocked = [item for item in cases if not item.get("accepted_formal_report")]
    yolo_missed_positive = [
        item for item in cases
        if item.get("pneumonia_positive_context", {}).get("positive") and not item.get("trusted_yolo_detections")
    ]
    low_conf = [
        item for item in cases
        if item.get("trusted_yolo_detections") and float(item.get("top_yolo_confidence") or 0) < 0.5
    ]
    issue_counter: Counter[str] = Counter()
    for item in blocked:
        for issue in item.get("quality_issues", []):
            issue_counter[issue_bucket(issue)] += 1

    output = {
        "summary_path": str(summary_path),
        "total_cases": total,
        "accepted_formal_reports": len(accepted),
        "blocked_or_intercepted": len(blocked),
        "accepted_rate": round(len(accepted) / total, 4) if total else 0.0,
        "known_positive_yolo_missed": [item.get("case_name") for item in yolo_missed_positive],
        "low_confidence_but_accepted": [
            {"case_name": item.get("case_name"), "top_yolo_confidence": item.get("top_yolo_confidence")}
            for item in low_conf
        ],
        "blocked_issue_buckets": dict(issue_counter),
        "next_optimization_priority": [
            "Train or distill detection/localization on known-positive missed cases first.",
            "Store MedGemma structured visual-review JSON as supervised data for no-YOLO cases.",
            "Fine-tune the report organizer only after localization recall is stable.",
        ],
    }
    out_path = summary_path.with_name("quality_metrics_zh_positive_final.json")
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
