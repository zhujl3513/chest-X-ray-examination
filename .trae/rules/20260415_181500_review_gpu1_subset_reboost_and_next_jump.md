# 2026-04-15 18:15:00 | review_gpu1_subset_reboost_and_next_jump

## Plan
- 读取 `runs\detect\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r1` 的最终结果、验证摘要和训练曲线，判断其是否相对最强 parent 和 `gpu0 reboost` 实现了显著提升。
- 对照 `yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1` 与 `yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1`，确认当前 GPU1 单阶段 refine 是否仍然存在同类退化。
- 如果该线仍未达到“最高效、稳步持续提升”的目标，则不再继续同类 refine，而是直接给出更高效的 GPU1 替代路线。
- 完成后写入执行记录、生成 txt 总结，做基础校验，并按白名单方式提交推送。

## Execution
- 已读取 `yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r1\results.csv` 并确认：
  - 本轮最佳 `val mAP50-95=0.15769`，出现在第 `26` 个 epoch；
  - 第 `20-33` 个 epoch 基本在 `0.154~0.158` 区间震荡，没有继续明显上台阶。
- 该 run 的 `evaluation_summary.json` / `experiment_summary.json` 未落盘，但 `args.yaml` 已确认其配置确实是当前 GPU1 `subset reboost` 方案：
  - `imgsz: 896`
  - `batch: 18`
  - `freeze: 2`
  - `progressive_unfreeze_epoch: 7`
  - `focal_gamma: 1.0`
  - `roi_crop_prob: 0.80`
- 已对照最强 parent `yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1`：
  - parent `val mAP50-95=0.19949`
  - 因此 GPU1 本轮最佳验证值仍低约 `0.0418`，相对下降约 `21%`。
- 已对照 `gpu0 reboost`：
  - `gpu0 reboost val mAP50-95=0.15132`
  - `gpu1 reboost` 虽然略强于 `gpu0 reboost`，但依旧明显弱于最强 parent。
- 结论已经比较稳定：
  - 当前 `subset reboost` 在 GPU1 上同样没有实现“显著提升”；
  - 继续开第三条同类单阶段 refine，成功概率低，收益也不够高效。
- 因此本轮不再新增新的单阶段 refine YAML，而是直接固化更高效的 GPU1 替代路线：
  - 复用最强 `subset best.pt` 做 `Stage1`
  - 复用已经生成好的 `Stage2` 裁剪数据集
  - 让 GPU1 直接承担 `Stage2` 精检训练，避免再花时间重复裁剪或重复重训 `Stage1`
- 为了让这条路线立即可执行，已新增 PowerShell 启动脚本：
  - `scripts\run_gpu1_cascade_stage2_reuse_20260415.ps1`
- 该脚本默认方案：
  - `device: 1`
  - `stage2_epochs: 84`
  - `stage2_imgsz: 640`
  - `stage2_batch: 24`
  - `existing_stage2_data: E:\biyesheji\runs\cascade\cascade_detection_20260415_160146\stage2_dataset\data_stage2.yaml`
- 这样做的原因：
  - 不再浪费 GPU1 在已经证明上限有限的单阶段 refine 上；
  - 直接复用现成 `Stage2` 数据集，是当前提分路径里时间成本最低的方案；
  - `batch 24` 比之前命令里的 `18` 更积极，能更好利用 GPU1 吞吐，但仍保留稳定性边界。

## Result
- 结论 1：`yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r1` 没有实现显著提升，只是略好于 `gpu0 reboost`，但依然明显弱于最强 parent。
- 结论 2：当前最有效率的改进，不是继续单阶段 refine，而是让 GPU1 直接切到复用 `Stage2` 数据的级联精检路线。
- 结论 3：本轮已新增可直接执行的 GPU1 启动脚本：
  - `powershell -ExecutionPolicy Bypass -File E:\biyesheji\scripts\run_gpu1_cascade_stage2_reuse_20260415.ps1`
