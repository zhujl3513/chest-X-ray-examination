# 2026-04-15 20:55:00 | review_gpu0_reboost_r2_and_plan_r3

## Plan
- 读取 `runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r2` 的完整结果，判断这条线是否已经明显优于 `r1`，以及是否已进入高位平台。
- 结合本轮 `args.yaml` 与 `best.pt/last.pt` 状态，判断是否值得继续沿用 `r2` 原参数，还是更适合转入下一轮 refine。
- 若有必要，新增一份更高效的 `gpu0 r3` 配置，目标是在当前更高基线之上继续争取稳定、小幅但真实的提升。
- 完成后做基础校验，并写入简短总结。

## Execution
- 已读取：
  - `E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r2\results.csv`
  - `E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r2\args.yaml`
- 已确认该 run 实际记录到 `epoch 14`，并存在：
  - `weights\best.pt`
  - `weights\last.pt`
- `r2` 的关键结果判断：
  - `mAP50-95(B)` 首个 epoch 即达到 `0.15552`
  - 全程峰值出现在 `epoch 8`，为 `0.15691`
  - 后续 `epoch 9-14` 基本围绕 `0.15598 ~ 0.15640` 高位窄幅震荡
  - `mAP50(B)` 峰值为 `0.30514`
- 结论：
  - 这条线相比 `gpu0 reboost r1` 已有明显提升，且稳定性更好；
  - 但它同样已经不是“继续原参数就会明显持续上涨”的状态，而是较早进入高位平台；
  - 因此不建议继续按 `r2` 原参数硬拖长，而应把这次 `best.pt` 当作新的 refine 起点。
- 已复核 `r2` 当前配置特征：
  - `batch=18`
  - `cache=ram`
  - `multi_scale=0.0`
  - `freeze=3`
  - `progressive_unfreeze_epoch=10`
  - `lr0=1.2e-5`
- 结合结果判断，下一轮最值得做的是继续“refine 化”：
  - 从 `r2 best.pt` 起步；
  - 学习率再降一档；
  - 初期冻结再稳一点；
  - 轻微收紧增强，减少平台期的额外扰动；
  - 保持已经验证有效的 `ram cache + no multi_scale`。
- 已新增下一轮配置：
  - `E:\biyesheji\configs\train_lines\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r3.yaml`
- `r3` 的核心改动：
  - `model/fallback_model/parent_checkpoint` 切换到 `r2 best.pt`
  - `batch: 18`
  - `freeze: 4`
  - `progressive_unfreeze_epoch: 8`
  - `progressive_unfreeze_freeze: 1`
  - `lr0: 1.0e-5`
  - `weight_decay: 7.5e-4`
  - `clahe_prob: 0.08`
  - `brightness_contrast_prob: 0.05`
  - `roi_crop_prob: 0.82`
- 已完成校验：
  - 新 YAML `GetDiagnostics` 无报错。

## Result
- 对这条 `gpu0_reboost_r2` 的评价：
  - 效果不错，已经明显强于 `gpu0_reboost_r1`；
  - 但也已进入高位平台，继续原参数硬拖的性价比不高。
- 更高效的做法已经落地为 `gpu0_reboost_r3`：
  - 以 `r2 best.pt` 为起点；
  - 继续降低 refine 阶段的额外扰动；
  - 在保持训练效率和稳定性的前提下，继续争取小而真实的增益。
