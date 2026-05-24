# 2026-04-15 19:15:00 | add_cascade_reuse_scripts

## Plan
- 复核当前 `cascade` 两阶段训练主线是否已经具备“直接复用现成 Stage2 数据集继续训练”的代码能力。
- 核对最新记录中提到的 `GPU1 Stage2 reuse` 启动脚本是否真实存在，若缺失则以最小增量补齐。
- 为了减少后续重复手敲长命令，补充可直接复用 `Stage2` 数据集的 GPU0/GPU1 PowerShell 启动脚本，只新增文件，不改已有训练逻辑。
- 完成后做基础校验，写回执行结果，并补一份简短 txt 总结。

## Execution
- 已复核 `train_cascade_detection.py`，确认当前主线代码已经支持：
  - `--existing-stage2-data`
  - `--skip-stage1`
  - 可直接复用已有 `Stage2` 数据集并进入 `Stage2` 训练
- 已核对当前 `cascade` 资产状态：
  - 复用数据集存在：`E:\biyesheji\runs\cascade\cascade_detection_20260415_160146\stage2_dataset\data_stage2.yaml`
  - 近期真实训练目录存在：`E:\biyesheji\runs\cascade\cascade_detection_20260415_163750`
  - 该次 `Stage2` 训练已跑到 `epoch 22`，`results.csv` 最新 `mAP50-95(B)=0.11198`
- 已发现记录中提到的 `scripts\run_gpu1_cascade_stage2_reuse_20260415.ps1` 在仓库内未能正常检索到，因此本轮按记录中既定参数将其补齐。
- 已新增两个可直接执行的 PowerShell 启动脚本：
  - `scripts\run_gpu1_cascade_stage2_reuse_20260415.ps1`
  - `scripts\run_gpu0_cascade_stage2_reuse_20260415.ps1`
- 两个脚本共同特点：
  - 默认复用同一份 `Stage2` 数据集，不再重新裁剪
  - 默认使用 `yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1\weights\best.pt` 作为 `Stage1`
  - 默认使用 `yolo26s_xray_safe_decoupled_simam_20260411_r3\weights\best.pt` 作为 `Stage2`
  - 内置必需路径检查，缺文件会立即报错，避免启动后才发现路径问题
  - 保留 `$args` 透传，后续可在命令行继续覆盖参数
- 默认差异化设置：
  - GPU1 脚本：`device=1`、`stage2_epochs=84`、`stage2_batch=24`
  - GPU0 脚本：`device=0`、`stage2_epochs=72`、`stage2_batch=18`
- 已完成基础校验：
  - `GetDiagnostics` 检查两份 `.ps1` 无报错
  - 使用 PowerShell Parser 对两份脚本做语法解析，均通过
- 已创建本地 git 标签备份：`backup/20260415_191500_before_add_cascade_reuse_scripts`

## Result
- 本轮没有改动 `cascade` 训练逻辑，只补齐了“记录里已经打算提供、但仓库内缺失”的复用启动脚本。
- 现在你可以不再手敲超长命令，直接用脚本在 GPU0/GPU1 上复用现成 `Stage2` 数据集继续两阶段训练。
- 如果下一步要继续推进当前主线，优先建议先用 GPU1 脚本启动，因为它就是前一轮记录里已经确定的主推方案。
