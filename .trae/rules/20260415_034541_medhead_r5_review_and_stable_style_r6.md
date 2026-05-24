# 2026-04-15 03:45:41 | medhead_r5_review_and_stable_style_r6

## Plan
- 读取 `记忆.md` 以及 `runs\detect\yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r5` 下的结果文件，确认 `r5` 的训练峰值、最终 val/test 指标与早停形态。
- 对比 `medhead r1 / r3 / r4 / r5`，判断 `r5` 是否继续退化，还是已经回到可接受区间。
- 复核 `gpu0 stable` 最近有效配置思路，提炼出适合 `medhead` 的“更稳、更长周期、渐进但不过激”的训练方法。
- 新增一份面向 `medhead` 的下一轮长周期配置，目标是合理放宽训练时长到约 `120` epoch，同时保持低风险和可持续提升空间。
- 完成后做静态校验，补写执行结果与 txt 总结，并仅提交本轮重要配置和记录文件后推送远端。

## Execution
- 已读取 `runs\detect\yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r5\experiment_summary.json`，确认 `r5` 没有正常完成训练，而是以 `CUDA error: out of memory` 失败退出，因此不存在可信的最终 `val/test` 总结。
- 已读取 `r5` 的 `results.csv`，确认它在已写出的前 `9` 个 epoch 内最高仅达到：
  - `mAP50 = 0.05470`
  - `mAP50-95 = 0.02184`
  - 峰值出现在第 `8` 个 epoch
- 已对比近几条 `medhead` 线：
  - `r1` 最终 `test mAP50-95 = 0.10195`
  - `r3` 最终 `test mAP50-95 = 0.09175`
  - `r4` 训练期峰值 `mAP50-95 ≈ 0.04500`
  - `r5` 已记录峰值 `mAP50-95 = 0.02184`
- 由此可判断 `r5` 并不是“略差但可继续”，而是已经严重退化：
  - 相比 `r1` 最终 test 指标，`r5` 峰值仅约为其 `21%`
  - 相比 `r3` 最终 test 指标，`r5` 峰值仅约为其 `24%`
  - 相比已经失败的 `r4` 峰值，`r5` 还要再低约 `51%`
- 已复核 `gpu0 stable` 最近有效配置：
  - `freeze: 5` 的高冻结策略更稳
  - 极低学习率 `lr0: 8e-6` 附近更适合从 `best.pt` 做保守精修
  - 若要尝试释放更多能力，也应采用“晚一点、只少冻一层”的轻解冻，而不是前期大幅解冻
- 结合 `medhead` 分支特性，已决定不继续沿用 `r4/r5` 这类激进或短程 refine 思路，而改为“`gpu0 stable` 骨架 + `medhead` 轻量医学增强”的稳健方案。
- 已新增下一轮配置：
  - `configs/train_lines/yolo11s_parallel_medhead_gpu1_best_refine_1024_20260415_r6.yaml`
- 新配置的核心思路：
  - 从 `r1 best.pt` 重新出发，不继承任何已经退化的 `r3/r4/r5` 权重
  - `batch: 18`，回到更安全的显存区间
  - `epochs: 120`、`patience: 20`，允许更长周期观察，但仍由综合早停兜底
  - `freeze: 5` 起步，在 `epoch 24` 才轻微解冻到 `4`
  - `lr0: 6e-6`、`weight_decay: 9e-4`，保持小步稳定更新
  - 保留适量 `CLAHE / brightness-contrast / gamma / ROI crop / focal`，但不再像 `r4` 那样提高解冻和扰动强度

## Result
- 对“`medhead r5` 这个性能都降到什么程度了”的结论是：已经降到不可接受区间，不建议基于它继续调参或续训。
- 对“要不要直接走 gpu0 所对应的参数配置训练方法”的结论是：要，但不建议机械照搬；更合理的做法是迁移 `stable` 的训练骨架，再保留 `medhead` 所需的少量医学增强。
- 对“能不能在合理范围内训练多点 epoch（120）”的结论是：可以，前提是配套采用更低学习率、更高冻结、更晚轻解冻和更宽松但仍受控的综合早停；本轮新增的 `r6` 就是按这个思路设计的。
