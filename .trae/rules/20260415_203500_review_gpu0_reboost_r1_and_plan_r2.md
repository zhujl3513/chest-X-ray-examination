# 2026-04-15 20:35:00 | review_gpu0_reboost_r1_and_plan_r2

## Plan
- 读取 `runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1` 的完整训练结果，判断这条线到底属于“有效提升”还是“早期抬升后平台震荡”。
- 结合 `args.yaml` 与 `best.pt/last.pt` 状态，判断当前 `r1` 是否值得继续，还是更适合转入下一轮 refine。
- 若有必要，新增一份更高效的 `gpu0 r2` 配置，目标是从 `r1 best.pt` 出发，用更像真实 refine 的方式争取稳定增益。
- 完成后做基础校验，并写入简短总结。

## Execution
- 已读取：
  - `E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1\results.csv`
  - `E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1\args.yaml`
- 已确认该 run 实际记录到 `epoch 20`，并存在：
  - `weights\best.pt`
  - `weights\last.pt`
- `r1` 的关键结果判断：
  - `mAP50-95(B)` 从 `0.14715` 提升到峰值 `0.15334`
  - 峰值出现在 `epoch 12`
  - 之后 `epoch 13-20` 基本围绕 `0.14759 ~ 0.15217` 震荡
  - 最新 `epoch 20` 为 `0.14787`
  - `mAP50(B)` 最高达到 `0.29649`
- 结论：
  - 这条线不是无效训练，前半段确实有收益；
  - 但后半段没有表现出“持续加速上涨”，而是较早进入平台；
  - 因此它更像“一次有效但已接近吃满短期收益的 reboost”，不适合继续原参数硬拖长。
- 已复核当前 `r1` 配置特征：
  - `batch=20`
  - `cache=disk`
  - `multi_scale=0.15`
  - `freeze=2`
  - `progressive_unfreeze_epoch=8`
- 结合结果判断，当前最值得优化的点不是继续放大训练强度，而是减少 refine 阶段不必要的抖动：
  - 从 `r1 best.pt` 起步，而不是回退到更老父权重；
  - 关闭 `multi_scale`；
  - 把 `cache` 切到 `ram`；
  - 把初期冻结再稳一点；
  - 再把学习率略降，让这轮更像“吃平台附近的小而真实的增益”。
- 已新增下一轮配置：
  - `E:\biyesheji\configs\train_lines\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r2.yaml`
- `r2` 的核心改动：
  - `model/fallback_model/parent_checkpoint` 都切换到 `r1 best.pt`
  - `cache: ram`
  - `batch: 18`
  - `multi_scale: 0.0`
  - `freeze: 3`
  - `progressive_unfreeze_epoch: 10`
  - `lr0: 1.2e-5`
  - `weight_decay: 7e-4`
  - `focal_gamma: 0.7`
  - `roi_crop_prob: 0.84`
  - `roi_min_area_ratio: 0.30`
- 已完成校验：
  - 新 YAML `GetDiagnostics` 无报错。

## Result
- 对这条 `gpu0_reboost_r1` 的评价：
  - 有提升，但提升幅度不算显著；
  - 最佳点出得较早，后段平台震荡明显；
  - 不建议继续按 `r1` 原参数硬拉长。
- 更高效的做法已经落地为 `gpu0_reboost_r2`：
  - 以 `r1 best.pt` 为新起点；
  - 用更稳定的 refine 方式继续挖小幅但更真实的增益；
  - 同时通过 `ram cache` 和去掉 `multi_scale` 提升真实训练效率与稳定性。
