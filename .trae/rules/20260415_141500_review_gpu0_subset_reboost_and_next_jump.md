# 2026-04-15 14:15:00 | review_gpu0_subset_reboost_and_next_jump

## Plan
- 读取 `runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1` 的最终结果、验证摘要和训练曲线，判断其是否相对 parent 实现了显著提升。
- 对照其 parent `yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1` 以及近期其他较强历史线，明确问题究竟是过拟合、起点不稳，还是“强 parent 上错误 refine”。
- 如果该线依然没有达到“快速显著提升”的目标，则不再继续同类 refine，而是直接设计更有跃迁潜力的新方案。
- 完成后写入执行记录、生成 txt 总结，做基础校验，并按白名单方式提交推送。

## Execution
- 已复核 `runs\detect\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1`：
  - `val mAP50-95=0.15132`
  - `test mAP50-95=0.15454`
- 已对照其 parent `runs\detect\yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1`：
  - parent `val mAP50-95=0.19949`
  - parent `test mAP50-95=0.19944`
- 结论很明确：这条 `gpu0 reboost` 虽然不是最差，但相对最强 parent 仍明显退化，`test` 绝对值下降约 `0.0449`，降幅约 `22.5%`，不属于“显著提升”，甚至不能算持平。
- 已结合 `results.csv` 观察到，该线在第 `3-6` 个 epoch 左右达到本轮高点区间 `0.152~0.154`，之后没有继续上台阶，说明问题不是“训练轮数不够”，而更像是：
  - 强 parent 本身已经比较接近当前单阶段方案上限；
  - 再叠加 ROI/Focal/progressive unfreeze 并没有形成正向收益，反而把全局分布拉偏。
- 因此本轮没有再新增第三条同类 refine YAML，而是转向当前代码库里更可能带来跃迁的 `cascade` 两阶段方案：
  - 复用最强 `subset best.pt` 作为 `Stage1` 病灶提议器；
  - 只训练更强的 `Stage2` 精检模型；
  - 避免再浪费算力从头重复训练 `Stage1`。
- 为了让这条路线真正可用，已补强 `train_cascade_detection.py`：
  - 新增 CLI 参数 `--stage1-imgsz`
  - 新增 CLI 参数 `--stage2-imgsz`
  - 新增 CLI 参数 `--stage1-batch`
  - 新增 CLI 参数 `--stage2-batch`
  - 新增 CLI 参数 `--proposal-conf-threshold`
  - 新增 CLI 参数 `--proposal-iou-threshold`
  - 新增 CLI 参数 `--proposal-padding`
- 对应地，`run_cascade_training()` 的 manifest 也会记录这些关键参数，便于后续复盘不同 `Stage2` 配置的收益。
- 已完成校验：
  - `GetDiagnostics` 检查 `train_cascade_detection.py` 无报错；
  - `python -m py_compile E:\biyesheji\train_cascade_detection.py` 通过。

## Result
- 结论 1：`yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1` 没有显著提升，反而明显弱于它的最强 parent，因此不建议把“再做一轮同类 refine”作为下一步。
- 结论 2：当前最有效率的提分方式，是保留最强 `subset` 检测器做 `Stage1`，然后直接切到可调 `Stage2` 的级联精检路线。
- 结论 3：本轮已经把 `train_cascade_detection.py` 改到可直接支撑这条新路线，下一步推荐命令为：
  - `python E:\biyesheji\train_cascade_detection.py --data C:\Users\46523\Desktop\datasets\yolo_detection_dataset_v1\data_rebalanced_t700_r3_bg60.yaml --output E:\biyesheji\runs\cascade --stage1-model E:\biyesheji\runs\detect\yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1\weights\best.pt --skip-stage1 --stage2-model E:\biyesheji\runs\detect\yolo26s_xray_safe_decoupled_simam_20260411_r3\weights\best.pt --stage2-epochs 72 --stage2-imgsz 640 --stage2-batch 18 --proposal-conf-threshold 0.04 --proposal-iou-threshold 0.35 --proposal-padding 0.18 --device 0`
