# 2026-04-15 02:36:24 | stable_r5_review_and_refine_r6

## Plan
- 读取 `yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r5` 的训练结果与评估摘要，确认本轮是否带来真实提升，还是只是更快停止。
- 对比 `r2 / r4 / r5` 三条 stable refine 线的峰值 epoch、`mAP50-95`、`precision`、`recall` 与 val/test 评估结果，判断当前瓶颈究竟来自训练不足还是过度微调。
- 基于对比结论，设计一份比 `r5` 更保守、更高效的下一轮 stable 配置，尽量避免 backbone 被无效扰动，优先验证“头部微调优先”的路线是否更适合当前数据。
- 完成后做静态校验，写回本轮记录和简短 txt 总结，并仅提交本轮新增的重要配置和记录文件后推送远端。

## Execution
- 已读取 `yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r5` 的 `results.csv`、`experiment_summary.json`、`evaluation_summary.json`。
- `r5` 结果判断：
  - 训练期最佳 `mAP50-95=0.15807`，出现在第 5 个 epoch；
  - 训练最终汇总 `metric=0.15772`；
  - 后 5 个 epoch 的 `mAP50-95` 波动范围只有 `0.00035`，属于非常典型的窄幅平台；
  - 说明本轮新早停机制是有效的，已经能较快识别“继续训练没有明显收益”的状态。
- 已对比三条 stable refine 线：
  - `r2`：训练峰值最高，`best_mAP50-95=0.15838`，但后期回撤较明显；
  - `r4`：训练峰值略低于 `r2`，但最终 `val mAP50-95=0.12826`，在当前 stable 线中最好；
  - `r5`：训练更高效，但峰值和 test 指标都没有超过 `r2 / r4`，属于“更省训练但没有新上限”。
- 由此判断当前 stable 线的主要瓶颈不是“没训够”，而是：
  - 最佳点出现过早；
  - 解冻后收益非常有限；
  - backbone 被继续微调后，容易进入平台或轻微回撤，而不是继续抬高上限。
- 基于这个结论，已新增下一轮更保守的配置：
  - `configs/train_lines/yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r6.yaml`
- `r6` 的核心策略不是继续增强，而是“头部微调优先”：
  - 改用 `r4` 的 `best.pt` 作为父检查点，因为它的最终 val 评估在 stable 线里更优；
  - `freeze: 5`，并关闭渐进解冻（`progressive_unfreeze_epoch: null`），尽量避免 backbone 再次被无效扰动；
  - `epochs: 14`、`patience: 4`，进一步缩短无效训练窗口；
  - `lr0: 8e-6`，继续下调学习率，把这轮定义成更纯粹的微调而不是再训练；
  - 进一步收紧平台与回撤阈值，让它在出现早平台时更快停掉。
- 已创建本地 git 标签备份：`backup/20260415_023624_before_stable_r5_review_and_refine_r6`。

## Result
- 对本次 `stable r5` 训练的评价：
  - 优点：更高效，平台期识别明显更快；
  - 不足：没有超过历史 stable 最优峰值，也没有带来更好的 test 指标；
  - 结论：`r5` 是“节省训练成本”的成功版本，但不是“性能再突破”的成功版本。
- 推荐下一步先验证 `r6` 这条更保守的头部微调路线，而不是再继续做带解冻的 refine。
- 如果 `r6` 仍然不能超过 `r4 / r2`，则更合理的下一步就不再是继续堆训练，而是转向：
  - 阈值/IoU 校准；
  - 类别级误检漏检分析；
  - 按数据子集做针对性增强，而不是全局继续 refine。
