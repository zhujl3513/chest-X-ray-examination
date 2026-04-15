# 2026-04-15 11:46:14 | review_stable_r8_medhead_r6_and_next_configs

## Plan
- 读取 `stable r8` 与 `medhead r6` 的 `experiment_summary.json`、`evaluation_summary.json`、`results.csv`，确认两条线的最终 val/test 指标、训练峰值和收敛形态。
- 对比 `stable` 与 `medhead` 各自历史最优结果，判断本轮“不显著提升”的真实原因，是父权重选择问题、长周期横盘、解冻策略失效，还是增强强度与损失权重不匹配。
- 基于对比结果，设计下一轮更强但仍可控的改进方案，优先争取更快、更明显的收益，而不是继续小幅磨参数。
- 新增对应配置文件，并保留必要的回退空间，不覆盖已有历史配置。
- 完成后做静态校验，补写执行结果与 txt 总结，并仅提交本轮重要配置和记录文件后推送远端。

## Execution
- 已读取 `stable r8` 的结果文件，确认最终表现：
  - `val mAP50-95 = 0.1279665`
  - `test mAP50-95 = 0.1171987`
  - 训练记录 `metric = 0.1576047`
- 已读取 `stable r8` 的 `results.csv`，确认它仍然是典型横盘：
  - epoch 1 即到 `mAP50-95 = 0.15691`
  - 全程最佳也仅约 `0.15788`
  - 35 个 epoch 内波动很窄，说明从 `r2 best.pt` 再加长到 `120 epoch` 并没有打开新的增长区间
- 已读取 `medhead r6` 的结果文件，确认最终表现：
  - `val mAP50-95 = 0.0174076`
  - `test mAP50-95 = 0.0183100`
  - 训练记录 `metric = 0.0224854`
- 已读取 `medhead r6` 的 `results.csv`，确认它不是“慢慢变好”，而是从一开始就处于错误区间：
  - 全程 `mAP50-95` 仅在 `0.019 ~ 0.022` 附近波动
  - 没有接近过其父模型应有水平，说明这轮 refine 已经发生严重退化
- 已对比两条线的历史更强结果：
  - `stable` 历史最好测试结果是 `r2 test = 0.1179310`
  - `medhead` 父模型 `r1 test = 0.1019545`
  - 历史更强的通用路线还有：
    - `yolo11s_large_roi_safe_1280_gpu0_20260414_live3 test = 0.1542293`
    - `yolo26s_xray_safe_decoupled_simam_20260411_r3 test = 0.1647983`
- 由此得到结论：
  - `stable r8` 没有显著提升，原因不是 epoch 不够，而是 `yolo11s stable refine` 这条父权重链已经基本饱和
  - `medhead r6` 不是“小幅没提升”，而是相对其父模型 `r1` 出现了灾难性退化，`test` 从 `0.10195` 掉到 `0.01831`
  - 因此如果目标是“快速显著提升”，继续沿 `stable r8` 或 `medhead r6` 原路径微调，成功概率都不高
- 基于项目内已经验证过的更高上限路线，已新增两份下一轮配置：
  - `configs/train_lines/yolo26s_parallel_gpu0_fastboost_896_20260415_r1.yaml`
  - `configs/train_lines/yolo11s_large_roi_gpu1_fastboost_1280_20260415_r1.yaml`
- 新方案的设计原则不是“继续小修”，而是直接切换到历史上显著更强的父模型：
  - GPU0 改走 `yolo26s_xray_safe_decoupled_simam_20260411_r3 best.pt`
  - GPU1 改走 `yolo11s_large_roi_safe_1280_gpu0_20260414_live3 best.pt`
- 两份新配置的核心思路：
  - `yolo26s` 线：
    - 使用项目内当前最高测试指标父模型 `test = 0.1647983`
    - `imgsz: 896`，兼顾小目标分辨率与速度
    - `epochs: 90`、`freeze: 2 -> epoch 14 全解冻`
    - 目标是在强父模型上做中短周期高收益精修
  - `large_roi` 线：
    - 使用历史上已显著高于当前 `stable/medhead` 的 `test = 0.1542293` 父模型
    - 继续保留 `1280 + 强 ROI` 这条对小病灶更友好的路线
    - `epochs: 80`、`freeze: 3 -> epoch 12 解冻到 1`
    - 目标是更快恢复并放大 ROI 路线的优势

## Result
- 对当前两条已结束模型的评价是：
  - `stable r8` 只是继续横盘，没有形成真正的新突破
  - `medhead r6` 已经严重退化，不建议继续沿当前父权重链 refine
- 对“怎么更好提高性能，而且要快速显著提升”的回答是：
  - 不再继续当前两条 `yolo11s refine` 链
  - 直接切换到项目内已被结果验证明显更强的两条父模型路线：`yolo26s` 和 `large_roi 1280`
- 从指标差距看，这个切换本身就属于“显著提升潜力更高”的方案：
  - 相对 `stable r8 test = 0.1172`，`yolo26s r3 test = 0.1648` 高约 `+0.0476`
  - 相对 `medhead r6 test = 0.0183`，`large_roi live3 test = 0.1542` 高约 `+0.1359`
- 本轮没有改训练脚本，只新增了两份更合理的训练配置，风险更可控、回退也更简单。
