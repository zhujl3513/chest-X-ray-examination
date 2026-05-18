from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"YAML must be a mapping: {path}")
    return payload


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _validation_rows(metrics_path: Path) -> list[dict[str, str]]:
    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if _float_or_none(row.get("val/mAP_50_95")) is not None]


def _best_row_for_class(rows: list[dict[str, str]], class_name: str) -> dict[str, str]:
    key = f"val/AP/{class_name}"
    if not rows:
        raise RuntimeError("No validation rows found in metrics.csv")
    if key not in rows[0]:
        available = sorted(k for k in rows[0] if k.startswith("val/AP/"))
        raise KeyError(f"Missing {key} in metrics.csv. Available class AP keys: {available}")
    usable = [row for row in rows if _float_or_none(row.get(key)) is not None]
    if not usable:
        raise RuntimeError(f"No usable rows for {key}")
    return max(usable, key=lambda row: float(row[key]))


def _best_row_for_overall(rows: list[dict[str, str]]) -> dict[str, str]:
    return max(rows, key=lambda row: float(row["val/mAP_50_95"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether an incremental lesion stage passed its AP threshold.")
    parser.add_argument("--run-dir", required=True, help="RF-DETR run directory containing metrics.csv")
    parser.add_argument("--plan-yaml", required=True, help="Incremental plan YAML")
    parser.add_argument("--stage", type=int, required=True, help="1-based stage index in the plan")
    parser.add_argument("--class-name", default=None, help="Override class name from the plan")
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold from the plan")
    parser.add_argument("--write-summary", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.csv: {metrics_path}")

    plan = _read_yaml(Path(args.plan_yaml).resolve())
    stages = plan.get("stages")
    if not isinstance(stages, list):
        raise ValueError("plan YAML must contain stages: list")
    if args.stage < 1 or args.stage > len(stages):
        raise ValueError(f"stage must be within 1..{len(stages)}")

    stage_payload = stages[args.stage - 1]
    class_name = args.class_name or str(stage_payload["class_name"])
    threshold = args.threshold if args.threshold is not None else float(stage_payload["pass_ap_threshold"])

    rows = _validation_rows(metrics_path)
    best_class = _best_row_for_class(rows, class_name)
    best_overall = _best_row_for_overall(rows)
    class_ap = float(best_class[f"val/AP/{class_name}"])
    passed = class_ap >= threshold

    summary = {
        "run_dir": str(run_dir),
        "metrics_path": str(metrics_path),
        "stage": args.stage,
        "class_name": class_name,
        "threshold": threshold,
        "passed": passed,
        "best_class_epoch": int(float(best_class.get("epoch", -1))),
        "best_class_ap": class_ap,
        "best_class_map50_95": _float_or_none(best_class.get("val/mAP_50_95")),
        "best_class_precision": _float_or_none(best_class.get("val/precision")),
        "best_class_recall": _float_or_none(best_class.get("val/recall")),
        "best_overall_epoch": int(float(best_overall.get("epoch", -1))),
        "best_overall_map50_95": _float_or_none(best_overall.get("val/mAP_50_95")),
        "best_overall_precision": _float_or_none(best_overall.get("val/precision")),
        "best_overall_recall": _float_or_none(best_overall.get("val/recall")),
        "next_action": "advance_to_next_stage" if passed else "continue_or_refine_current_stage",
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.write_summary:
        out_path = run_dir / f"stage_gate_{args.stage:02d}_{class_name.lower().replace('/', '_').replace(' ', '_')}.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
