# Repository Guidelines

## Project Structure
- `app_streamlit.py`: Streamlit UI entrypoint.
- `configs/`: YAML configs for models and training (`configs/models/`, `configs/train_lines/`).
- `ultralytics/`: embedded/modified Ultralytics; prefer this copy via `PYTHONPATH`.
- `datasets/`: datasets (YOLO-format under `datasets/yolo_detection_dataset_v1/`).
- `models/`: local checkpoints (large binaries).
- `runs/`: training/inference outputs and experiment logs.
- `knowledge/`: RAG assets and LoRA outputs.
- `sqlite/`: SQLite sources and `sqlite/pneumonia_db.sqlite`.

## Setup, Run, and Training
Use a virtual environment (some setups keep a local `venv/` in the repo):

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r .\requirements.txt

# Prefer the embedded Ultralytics implementation in this repo.
$env:PYTHONPATH="$PWD\ultralytics"

.\venv\Scripts\python.exe -m streamlit run .\app_streamlit.py --server.port 8518
```

Train YOLO with a config from `configs/train_lines/`:

```powershell
$env:CUDA_VISIBLE_DEVICES='0'
.\venv\Scripts\python.exe -u .\train_yolo_detection_v1.py --config-yaml .\configs\train_lines\gpu0_YYYYMMDD_*.yaml
```

## Coding Style & Naming Conventions
- Python: 4-space indentation; prefer `snake_case` for files/functions (`train_*.py`, `prepare_*.py`, `test_*.py`).
- Avoid hard-coded machine paths (for example `E:\...`); prefer `pathlib.Path`, config YAML, or environment variables.
- Do not commit environment/cache folders (`venv/`, `__pycache__/`, `.ruff_cache/`, `.mypy_cache/`).

## Testing Guidelines
Tests are mostly script-style smoke checks:

```powershell
.\venv\Scripts\python.exe .\test_medical_modules.py
.\venv\Scripts\python.exe .\test_lora_inference.py
```

`test_vlm_analysis.py` is GPU/model-path dependent (requires local VLM weights), so treat it as a manual test.

## Commit & Pull Request Guidelines
- Follow existing commit subjects: `<prefix>: <summary>` (examples in history include `train-record: ...`, `local-sync: ...`).
- Note: `.gitignore` is whitelist-based (starts with `*`). If you add new files meant to be tracked, add an explicit `!path` rule.
- PRs should include: what changed, how to run it, and evidence (metrics for training changes; screenshots for Streamlit UI changes).

## Agent-Specific Instructions
- Do not delete code or run destructive commands. Prefer additive, reversible changes and new files over removing existing ones.

