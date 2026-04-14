# 2026-04-14 22:45:00 | optimize_stable_refine_r3

## Plan
- 查看 `记忆.md`，确认 `yolo11s_parallel_stable_gpu0_best_refine_1024_20260414_r2` 的早停原因和当前最优指标。
- 先做一次本地 git 备份，保证本轮优化可以追溯。
- 改造 `train_yolo_detection_v1.py`，加入低风险的渐进解冻机制：前几轮保持 backbone 冻结，稳定 head 精修；达到指定 epoch 后自动解冻，释放 backbone 微调能力。
- 新建一份用于下一轮训练的配置文件，不覆盖 `r2` 原始配置，重点调整 `freeze`、`epochs`、`patience`、`lr0`、`weight_decay`、`warmup` 与 ROI/CLAHE 精修参数。
- 完成后做静态检查和必要说明，给出新的训练命令，并把本次执行过程与结论写回本文件。

## Execution
- 已查看 `记忆.md`，确认 `r2` 在第 2 个 epoch 达到本轮峰值 `mAP50-95=0.15838`，随后逐步回落，并在 `patience=12` 下提前停止，说明当前 refine 配置更像是“过早进入平台并继续下滑”，而不是“训练不够久”。
- 已创建本地 git 标签备份：`backup/20260414_224500_before_optimize_stable_refine_r3`。
- 已在 `train_yolo_detection_v1.py` 中新增渐进解冻支持，新增配置项：
  - `progressive_unfreeze_epoch`
  - `progressive_unfreeze_freeze`
- 实现方式：
  - 通过 patch `BaseTrainer._model_train()` 在每个 epoch 开始前检查是否达到解冻阈值。
  - 达到阈值后，将 `freeze_layer_names` 从初始冻结层数切换为目标冻结层数，并自动恢复其余浮点参数的 `requires_grad=True`。
  - 该实现不修改 Ultralytics 主训练循环，兼容性和回滚成本都更好。
- 已同步把新配置项接入：
  - YAML 自定义键白名单透传
  - 运行时环境变量注入
  - 默认配置
  - CLI 参数解析
  - `记忆.md` 训练日志附加记录
  - 实验 manifest 记录
  - 本地 git 备份跟踪 `config_yaml`
- 已新建下一轮精修配置：`configs/train_lines/yolo11s_parallel_stable_gpu0_best_refine_1024_20260414_r3.yaml`。
- 新配置的核心思路：
  - 初始 `freeze: 4`，先沿用 `r1` 的稳定冻结策略，避免一上来就让 backbone 跟着小学习率抖动。
  - `progressive_unfreeze_epoch: 6`，在前几轮 head 稳定后，再自动 `unfreeze` 到 `0`，释放全网络微调能力。
  - `epochs: 48`、`patience: 18`，给“解冻后阶段”留出真正生效的空间，避免像 `r2` 一样在过早窗口内判断早停。
  - `lr0: 1.5e-5`、`weight_decay: 7e-4`，更适合从 `best.pt` 做细粒度精修，降低参数漂移和过拟合下滑风险。
  - 轻度恢复 `r1` 中更有效的 ROI/CLAHE 强度：`roi_crop_prob=0.8`、`roi_crop_margin=0.08`、`roi_min_area_ratio=0.35`、`clahe_prob=0.1`、`brightness_contrast_prob=0.06`。
- 已完成验证：
  - `GetDiagnostics` 检查 `train_yolo_detection_v1.py` 无报错。
  - `python -m py_compile E:\biyesheji\train_yolo_detection_v1.py` 通过。

## Result
- 本轮没有直接启动训练，只完成了“可执行的脚本优化 + 新训练配置 + 命令准备”。
- 你要求的 `medhead` refine 继续保持延后，等 `yolo11s_parallel_medhead_gpu1_1024_20260414.yaml` 对应训练完成后再启动 `best_refine`。
