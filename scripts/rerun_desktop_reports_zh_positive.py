from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_DIR = Path(r"C:\Users\46523\Desktop\yolo\batch_20260427_092543")
QWOPUS_DIR = Path(r"E:\Qwopus3.5-9B-v3.5")
QWEN4B_DIR = Path(r"E:\Qwen3.5-4B")


def _latest_json(report_dir: Path) -> Path | None:
    files = sorted(report_dir.glob("chest_zh_report_*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _run_case(case_dir: Path, stage2_dir: Path, output_name: str, max_new_tokens: int) -> dict[str, Any]:
    output_root = case_dir / output_name
    log_path = case_dir / f"{output_name}.log"
    cmd = [
        sys.executable,
        "-u",
        str(PROJECT_ROOT / "generate_chest_xray_zh_report.py"),
        "--image-path",
        str(case_dir / "yolo_annotated.png"),
        "--detections-json",
        str(case_dir / "detections.json"),
        "--output-root",
        str(output_root),
        "--device-index",
        "0",
        "--stage2-device-index",
        "0",
        "--report-language",
        "zh",
        "--stage1-model",
        "medgemma",
        "--stage2-model",
        "qwen",
        "--stage2-qwen-dir",
        str(stage2_dir),
        "--load-mode",
        "4bit",
        "--stage1-max-new-tokens",
        "1024",
        "--stage2-max-new-tokens",
        str(max_new_tokens),
        "--stage1-auto-max-new-tokens-cap",
        "1024",
        "--auto-max-new-tokens-cap",
        "4096",
        "--temperature",
        "0",
        "--top-p",
        "0.9",
        "--known-pneumonia-positive",
    ]
    payload: dict[str, Any] = {
        "case_dir": str(case_dir),
        "output_root": str(output_root),
        "log_file": str(log_path),
        "stage2_dir": str(stage2_dir),
        "max_new_tokens": max_new_tokens,
    }
    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=1800,
                env={**dict(__import__("os").environ), "CUDA_VISIBLE_DEVICES": "1"},
            )
        payload["returncode"] = completed.returncode
    except subprocess.TimeoutExpired:
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write("\nTIMEOUT: report generation exceeded 1800 seconds and was stopped.\n")
        payload.update({"returncode": -9, "timeout": True})
        return payload
    latest = _latest_json(output_root)
    if latest and latest.exists():
        data = json.loads(latest.read_text(encoding="utf-8"))
        quality = data.get("report_quality") or {}
        payload.update(
            {
                "report_json": str(latest),
                "report_md": data.get("final_report_file"),
                "quality_passed": bool(quality.get("passed")),
                "quality_score": quality.get("score"),
                "quality_issues": quality.get("issues", []),
                "final_report_source": data.get("final_report_source"),
                "final_report_is_model_output": data.get("final_report_is_model_output"),
                "visual_review_mode": data.get("visual_review_mode"),
                "pneumonia_positive_context": data.get("pneumonia_positive_context"),
            }
        )
    return payload


def main() -> None:
    if not BATCH_DIR.exists():
        raise FileNotFoundError(BATCH_DIR)
    summary: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "batch_dir": str(BATCH_DIR),
        "policy": "Chinese output, user-provided pneumonia-positive context, no fake/simulated report text.",
        "cases": [],
    }
    for case_dir in sorted(path for path in BATCH_DIR.iterdir() if path.is_dir() and (path / "detections.json").exists()):
        first = _run_case(case_dir, QWOPUS_DIR, "reports_zh_positive_qwopus9b_cap2048", 2048)
        selected = first
        if not first.get("quality_passed"):
            second = _run_case(case_dir, QWEN4B_DIR, "reports_zh_positive_qwen4b_cap2048", 2048)
            selected = second if second.get("quality_passed") or not first.get("report_json") else first
            first["fallback_attempt"] = second
        summary["cases"].append({"case_name": case_dir.name, "selected": selected, "first_attempt": first})

    out_json = BATCH_DIR / "summary_zh_positive.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 中文肺炎阳性上下文报告重跑汇总",
        "",
        f"- 批次目录：{BATCH_DIR}",
        "- 策略：中文优先；四张图均按用户提供的肺炎阳性病例背景处理；正式报告必须为模型真实输出并通过质量门控。",
        "",
        "| Case | Review mode | Status | Quality | Report | Log |",
        "|---|---|---|---:|---|---|",
    ]
    for item in summary["cases"]:
        selected = item["selected"]
        status = "accepted model report" if selected.get("quality_passed") and selected.get("final_report_is_model_output") else "quality blocked"
        lines.append(
            f"| {item['case_name']} | {selected.get('visual_review_mode', '')} | {status} | "
            f"{selected.get('quality_score', '')} | {selected.get('report_md', selected.get('report_json', ''))} | {selected.get('log_file', '')} |"
        )
    out_md = BATCH_DIR / "summary_zh_positive.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary_json": str(out_json), "summary_md": str(out_md), "cases": summary["cases"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
