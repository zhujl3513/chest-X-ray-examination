# 2026-04-15 03:09:01 | stable_r6_review_and_refine_r7

## Plan
- 读取 `记忆.md` 中 `yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r6` 的训练完成记录，确认本轮超参数、父检查点与最终 metric。
- 分析 `runs\detect\yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r6` 下的 `results.csv`、`evaluation_summary.json`、`experiment_summary.json`，判断其训练峰值、最终 val/test 表现与早停形态。
- 对比 `stable r2 / r4 / r5 / r6` 的峰值与最终评估，确认 head-only refine 是否优于渐进解冻方案。
- 基于对比结果新增更合理的下一轮 stable 配置，优先延续有效策略并避免已证伪设置。
- 完成后做静态校验，补写执行结论和 txt 总结，并仅提交本轮重要配置与记录文件后推送远端。

## Execution
- 已读取 `记忆.md`、`results.csv`、`evaluation_summary.json` 与 `experiment_summary.json`，确认 `stable r6` 实际采用：
  - 父检查点：`yolo11s_parallel_stable_gpu0_best_refine_1024_20260414_r4`
  - `freeze: 5`
  - 无渐进解冻
  - `batch: 18`
  - `lr0: 8e-6`
  - `epochs: 14`
- `stable r6` 训练期表现：
  - 共记录 7 个 epoch，说明综合早停较早生效；
  - 峰值 `mAP50-95=0.15722`，出现在第 3 个 epoch；
  - 第 1 到第 6 个 epoch 基本维持在 `0.15660 ~ 0.15722` 的窄区间内，属于明显高位窄幅平台。
- `stable r6` 最终评估：
  - `val mAP50-95 = 0.12831`
  - `test mAP50-95 = 0.11733`
  - `val precision/recall = 0.33868 / 0.30953`
  - `test precision/recall = 0.31692 / 0.33566`
- 已对比近几轮 stable refine：
  - `r2`：训练 metric `0.15880`，最终 `val/test = 0.12688 / 0.11793`
  - `r4`：训练 metric `0.15816`，最终 `val/test = 0.12826 / 0.11728`
  - `r5`：训练 metric `0.15772`，最终 `val/test = 0.12804 / 0.11675`
  - `r6`：训练 metric `0.15671`，最终 `val/test = 0.12831 / 0.11733`
- 由此可见：
  - `r6` 并没有把训练峰值推高到 `r2` 之上；
  - 但它拿到了目前几轮里最高的 `val mAP50-95`；
  - 说明“头部微调优先”确实提升了稳定性和验证集泛化；
  - 不足之处是 `test` 仍略低于 `r2`，证明完全冻结 backbone 又限制了进一步提升。
- 基于这个判断，下一轮不适合回到 `r4/r5` 那种较激进的解冻方式，也不适合继续纯 head-only 原地踏步。
- 已新增折中版下一轮配置：
  - `configs/train_lines/yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r7.yaml`
- `r7` 的核心思路：
  - 以 `r6 best.pt` 为起点，最大化继承其稳定性；
  - 初始仍 `freeze: 5`，避免一开始扰动 backbone；
  - 到第 8 个 epoch 才仅释放 1 层，变为 `progressive_unfreeze_freeze: 4`；
  - `lr0` 再降到 `6e-6`，只允许 very small update；
  - `epochs: 16`、`patience: 5`，给“轻度晚解冻”留一点空间；
  - `focal_gamma` 从 `0.4` 进一步降到 `0.3`，ROI 强度也略回调，避免重新走回过拟合式 refine。

## Result
- 对 `stable r6` 的评价：
  - 这轮是成功的“稳定化 refine”；
  - 它没有刷新历史训练峰值，但拿到了当前几轮中最好的 `val`；
  - 从风险控制角度看，比 `r4/r5` 更合理。
- 对是否已经达到上限的判断：
  - 还不能说完全到顶；
  - 但继续纯冻结大概率只能在当前平台附近震荡。
- 因此最合理的下一步是做一次“基于 `r6` 的极轻量晚解冻试探”，而不是大幅改配置。
- 推荐下一轮命令：
  - `python E:\biyesheji\train_yolo_detection_v1.py --config-yaml E:\biyesheji\configs\train_lines\yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r7.yaml`
- 如果 `r7` 仍未明显超过 `r2` 的 `test mAP50-95=0.11793`，则 stable 线下一步更值得转向：
  - 基于 `r2` 或 `r6` 做阈值/IoU 校准；
  - 分类别统计误检漏检；
  - 针对弱类做小范围数据与增强调整，而不是继续全局 refine。
