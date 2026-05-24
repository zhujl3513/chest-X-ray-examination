# 2026-04-15 20:10:00 | restore_yaml_gpu_split_commands

## Plan
- 确认当前用户要恢复到“按 YAML 配置文件启动训练”的方式，而不是继续使用内联 `python -c` 命令。
- 读取 GPU0、GPU1 对应的 reboost YAML，核对它们绑定的 `device`、`batch`、`imgsz` 等关键字段。
- 重新整理两条区分显卡的训练命令，避免 `CUDA_VISIBLE_DEVICES` 与 YAML 内 `device` 双重控制导致显卡编号混乱。
- 写入本轮结论，方便后续直接复用。

## Execution
- 已读取以下两份现有配置：
  - `E:\biyesheji\configs\train_lines\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1.yaml`
  - `E:\biyesheji\configs\train_lines\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r1.yaml`
- 已确认两份 YAML 的核心区别：
  - GPU0 配置：`device='0'`、`batch=16`
  - GPU1 配置：`device='1'`、`batch=18`
- 因此如果继续使用这两份 YAML，就不应再额外通过 `CUDA_VISIBLE_DEVICES` 重映射设备编号；
  - 否则容易出现“环境变量映射后的逻辑编号”和“YAML 中写死的物理编号”不一致，导致显卡使用混乱。
- 本轮重新整理的命令保留以下环境变量：
  - `CUDA_DEVICE_ORDER='PCI_BUS_ID'`
  - `PYTHONPATH='E:\biyesheji\ultralytics'`
  - `ULTRALYTICS_NPY_CACHE_DIR='E:\biyesheji\datasets\yolo_detection_dataset_v1\npy'`
- 同时显式清理 `CUDA_VISIBLE_DEVICES`，把显卡选择完全交给 YAML 内的 `device` 字段。

## Result
- 本轮已恢复为“按 YAML 文件启动”的标准命令形式。
- GPU0、GPU1 现在各自由自己的 YAML 控制设备，不再混用内联训练命令和额外显卡重映射。
- 若 GPU1 继续 OOM，应优先检查卡上其他进程；其次再考虑把其 YAML 内 `batch` 从 `18` 下调到 `16`。
