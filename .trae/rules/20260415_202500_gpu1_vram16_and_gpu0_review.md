# 2026-04-15 20:25:00 | gpu1_vram16_and_gpu0_review

## Plan
- 检查用户最新修改后的 `gpu0/gpu1 reboost` YAML，确认当前真实训练参数。
- 复核 GPU0 当前 `results.csv`，判断是否已经出现“显著、稳步、快速”的提升趋势。
- 针对 GPU1 显存溢出与共享显存拖慢的问题，设计一份更稳的 `r2` 配置，目标是把显存控制在更合理区间，同时提升真实吞吐与收敛稳定性。
- 完成后做基础校验，给出新的运行命令，并写入本轮结论。

## Execution
- 已读取最新两份 YAML：
  - `yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1.yaml`
  - `yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r1.yaml`
- 当前用户手动调整后的关键参数为：
  - GPU0：`device=0`、`batch=20`、`epochs=100`、`workers=10`
  - GPU1：`device=1`、`batch=10`、`epochs=100`、`workers=8`
- 已读取 GPU0 当前结果文件：
  - `E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1\results.csv`
- GPU0 当前到 `epoch 16` 的结果判断：
  - `mAP50-95(B)` 从 `0.14715` 升到最新 `0.15217`
  - 当前峰值出现在 `epoch 12`，为 `0.15334`
  - `mAP50(B)` 从 `0.28734` 升到最新 `0.29467`
  - 验证损失整体略有改善，但指标仍在小幅震荡
- 结论：
  - GPU0 这条线目前属于“温和上升、尚未跑坏”，不是坏结果；
  - 但也还不能称为“显著、稳步、快速提升”，更像是一个有一定收益、但增益幅度偏小的精修阶段。
- 已针对 GPU1 新建不覆盖原文件的优化配置：
  - `E:\biyesheji\configs\train_lines\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r2.yaml`
- 这版 GPU1 `r2` 的核心改动：
  - `batch: 9`，比当前 `10` 再稳一档，优先避免冲入共享显存
  - `cache: ram`，减少磁盘瓶颈，提升真实吞吐
  - `workers: 10`，比当前 `8` 更积极地喂数
  - `multi_scale: 0.0`，去掉最容易造成显存尖峰和速度波动的因素
  - `freeze: 3`、`progressive_unfreeze_epoch: 10`，让前期更稳，减少过早扰动
  - `lr0: 1.5e-5`，比当前略降，适合从强父权重做稳定 reboost
  - 轻微收敛增强参数更保守：`focal_gamma: 0.9`、`clahe_prob: 0.10`、`brightness_contrast_prob: 0.06`
- 已完成校验：
  - 新 YAML `GetDiagnostics` 无报错。

## Result
- GPU1：已给出新的 `r2` 配置，重点不是盲目堆大 batch，而是优先杜绝共享显存拖慢和显存尖峰，争取“更稳、更快、更容易持续提升”。
- GPU0：当前确实在涨，但涨幅还不算显著；建议继续观察到 `epoch 24-30` 再判断是否值得继续保留这条线作为主力。
- 如果要追求“显著稳步快速提高”：
  - GPU1 现在更值得先切到新 `r2` 方案；
  - GPU0 先继续跑一段，再看 `epoch 24-30` 后是否出现二次抬升，否则再单独做 `r2` 优化更合适。
