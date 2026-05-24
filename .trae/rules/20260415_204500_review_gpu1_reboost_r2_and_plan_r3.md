# 2026-04-15 20:45:00 | review_gpu1_reboost_r2_and_plan_r3

## Plan
- 读取 `runs\detect\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r2` 的完整结果，判断该线是否还在持续提升，还是已经进入高位平台。
- 结合本轮 `args.yaml` 和 `best.pt/last.pt` 状态，判断是否适合继续沿用原参数，还是直接转成下一轮更纯粹的 refine。
- 若有必要，新增一份更高效的 `gpu1 r3` 配置，目标是在当前高位基线之上继续争取稳定、小幅但真实的提升。
- 完成后做基础校验，并生成简短总结。

## Execution
- 已读取：
  - `E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r2\results.csv`
  - `E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r2\args.yaml`
- 已确认该 run 实际记录到 `epoch 17`，并存在：
  - `weights\best.pt`
  - `weights\last.pt`
- `r2` 的关键结果判断：
  - `mAP50-95(B)` 首个 epoch 即达到 `0.15579`
  - 全程峰值出现在 `epoch 9`，为 `0.15712`
  - 后续 `epoch 10-17` 基本围绕 `0.15477 ~ 0.15607` 高位窄幅震荡
  - `mAP50(B)` 峰值为 `0.30801`
- 结论：
  - 这条线整体比此前 `gpu0 reboost r1` 更强，也更稳；
  - 但它已经不是“越训越高”的状态，而是较早进入高位平台；
  - 因此不建议继续按 `r2` 原参数硬拖长，而应把这次 `best.pt` 当作新的精修起点。
- 已复核 `r2` 当前配置特征：
  - `batch=9`
  - `cache=ram`
  - `multi_scale=0.0`
  - `freeze=3`
  - `progressive_unfreeze_epoch=10`
  - `lr0=1.5e-5`
- 结合结果判断，下一轮最值得做的是把这条线进一步“refine 化”：
  - 从 `r2 best.pt` 起步；
  - 学习率再降一档；
  - 初期冻结再稳一点；
  - 轻微收紧增强，减少不必要扰动；
  - 维持当前已经验证有效的 `ram cache + no multi_scale`。
- 已新增下一轮配置：
  - `E:\biyesheji\configs\train_lines\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r3.yaml`
- `r3` 的核心改动：
  - `model/fallback_model/parent_checkpoint` 切换到 `r2 best.pt`
  - `batch: 9`
  - `freeze: 4`
  - `progressive_unfreeze_epoch: 8`
  - `progressive_unfreeze_freeze: 1`
  - `lr0: 1.0e-5`
  - `weight_decay: 7e-4`
  - `focal_gamma: 0.8`
  - `clahe_prob: 0.08`
  - `brightness_contrast_prob: 0.05`
  - `roi_crop_prob: 0.80`
  - `roi_min_area_ratio: 0.30`
- 已完成校验：
  - 新 YAML `GetDiagnostics` 无报错。

## Result
- 对这条 `gpu1_reboost_r2` 的评价：
  - 效果不错，当前峰值与整体稳定性都较好；
  - 但已经明显进入高位平台，继续原参数硬拖的性价比不高。
- 更高效的做法已经落地为 `gpu1_reboost_r3`：
  - 以 `r2 best.pt` 为起点；
  - 降低 refine 阶段的额外扰动；
  - 在保持吞吐和显存稳定的前提下，继续争取小而真实的增益。
