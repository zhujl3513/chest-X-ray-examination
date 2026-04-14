# 2026-04-15 02:46:44 | medhead_r4_review_and_refine_r5

## Plan
- 读取 `yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r4` 的训练结果与评估摘要，判断本轮是平台、回撤还是明显退化。
- 对比 `medhead r1 / r3 / r4` 三条线的训练峰值、最终 val/test 指标、最佳 epoch 与近期波动，确认当前 medhead 线的真正瓶颈。
- 基于对比结果，新增一份更合理的下一轮 medhead refine 配置，避免继续沿用已经验证效果不佳的设置。
- 完成后做静态校验，写回本轮记录和 txt 总结，并仅提交本轮重要配置与记录文件后推送远端。

## Execution
- 已读取 `yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r4` 的 `results.csv` 与 `experiment_manifest.json`，并对比：
  - `yolo11s_parallel_medhead_gpu1_1024_20260414_r1`
  - `yolo11s_parallel_medhead_gpu1_best_refine_1024_20260414_r3`
  - `yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r4`
- 训练期关键对比结论：
  - `r1`：训练峰值 `mAP50-95=0.11955`，最佳 epoch 为 41；
  - `r3`：训练峰值 `0.10499`，最佳 epoch 为 3；
  - `r4`：训练峰值仅 `0.04500`，最佳 epoch 为 3，最新值 `0.04332`，已不是平台而是明显退化。
- 最终评估对比结论：
  - `r1` 的最终 `val/test mAP50-95` 为 `0.10687 / 0.10195`；
  - `r3` 的最终 `val/test mAP50-95` 为 `0.09300 / 0.09175`；
  - `r4` 运行目录中未生成 `evaluation_summary.json` 与 `experiment_summary.json`，但仅从训练期指标已经足以判断其性能远低于 `r1 / r3`。
- 由此可以确认：
  - 当前 medhead 线不是“再 refine 就能继续抬高”；
  - 从 `r1` 出发的两轮 refine 都拉低了最终效果；
  - 问题核心更像是 refine 阶段对 backbone 和增强策略扰动过大，而不是训练轮数不够。
- 已尝试直接用独立 `ultralytics.YOLO(best.pt)` 复评 `r4 best.pt`，但因该权重包含项目内自定义模块 `MedicalSimAM`，脱离项目补丁环境无法直接加载。
- 基于以上判断，已新增下一轮更保守的 medhead 配置：
  - `configs/train_lines/yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r5.yaml`
- `r5` 的核心策略：
  - 重新回到 `r1 best.pt` 作为父检查点，而不是继续沿用已经退化的 `r3 / r4`；
  - `freeze: 5` 且关闭渐进解冻，优先做头部微调；
  - `epochs: 12`、`patience: 4`，缩短无效训练窗口；
  - `lr0: 7e-6`，让本轮更像校准式微调；
  - 降低 `focal_gamma`、ROI 强度和图像增强强度，减少对 medhead 线泛化的破坏。
- 已创建本地 git 标签备份：`backup/20260415_024644_before_medhead_r4_review_and_refine_r5`。

## Result
- 对本次 `medhead r4` 训练的评价：
  - 不是“达到临界值后涨不动”；
  - 而是相比 `r1 / r3` 出现了明显性能退化；
  - 因此不应该继续沿用 `r4` 这条 refine 路线。
- 当前 medhead 线最合理的下一步不是更激进，而是回退到更保守的头部微调方案，先尽量保住 `r1` 的泛化能力。
- 推荐下一轮优先验证 `r5`：
  - `python E:\biyesheji\train_yolo_detection_v1.py --config-yaml E:\biyesheji\configs\train_lines\yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r5.yaml`
- 如果 `r5` 仍然无法超过 `r1`，则 medhead 线后续更值得做的就不是继续 refine，而是：
  - 基于 `r1 best.pt` 做阈值/IoU 校准；
  - 做类别级误检漏检分析；
  - 只对真正薄弱类别做定向增强，而不是全局继续微调。
