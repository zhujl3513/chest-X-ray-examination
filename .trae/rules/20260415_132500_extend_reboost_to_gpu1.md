# 2026-04-15 13:25:00 | extend_reboost_to_gpu1

## Plan
- 复核 `yolo11s_large_roi_gpu1_fastboost_1280_20260415_r1` 已结束训练的最终结果，确认其是否值得继续作为主线。
- 解释为什么上一轮没有继续在该旧 run 上追加修改，而是优先改 parent 路线，避免用户误解为“只分析不落地”。
- 以当前已新增的 `gpu0 subset reboost` 为基础，快速落一条对应的 `GPU1` 替代训练线，目标是用更高效的方法持续提升，而不是继续在退化 parent 上微调。
- 完成后做基础校验，写入本轮记录与 txt 总结，并按白名单方式提交推送。

## Execution
- 已再次复核 `runs\detect\yolo11s_large_roi_gpu1_fastboost_1280_20260415_r1`：
  - `val mAP50-95=0.11200`
  - `test mAP50-95=0.10247`
- 已结合其 `results.csv` 确认，该线在第 8-9 个 epoch 左右即达到局部峰值 `0.15832`，之后整体横盘，没有形成持续上升趋势。
- 之所以上一轮没有继续“帮它改进”，不是忽略了这条线，而是因为：
  - 这条 run 已经训练结束，不能靠事后修改把它本身变好；
  - 更关键的是它所依赖的 `large_roi` parent 路线已经被证实在这轮 fastboost 方案中整体退化；
  - 因此最高效的动作不是继续救旧 run，而是直接给出新的、更强 parent 的替代训练线。
- 已以当前最强历史 parent `yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1` 为基础，新建 GPU1 对应新主线：
  - `configs\train_lines\yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r1.yaml`
- 新 GPU1 线的设计思路：
  - 与 GPU0 新线保持相同强 parent，避免两张卡分别浪费在弱 parent 上；
  - `device: '1'`
  - `imgsz: 896`
  - `batch: 18`，更充分利用 GPU1 显存和吞吐；
  - `freeze: 2`，`progressive_unfreeze_epoch: 7`，比 GPU0 略更主动解冻；
  - `focal_gamma: 1.0`，比 GPU0 版更激进，优先增强难例学习；
  - `ciou_top_weight: 1.15`，保持对重点区域的额外关注。
- 这条 GPU1 新线的目标不是“稳稳围绕 0.15 抖动”，而是尽快把训练起点抬回到 `subset` 历史强线的区间，再争取继续提升。
- 已完成基础校验：
  - `GetDiagnostics` 检查新 YAML 与本记录文件无报错。

## Result
- 结论 1：`yolo11s_large_roi_gpu1_fastboost_1280_20260415_r1` 不建议继续作为主线，也不值得再围绕它本身做补丁式优化。
- 结论 2：对这条线最有效的“改进”方式，不是再改旧 run，而是让 GPU1 直接切到更强 parent 的 `subset reboost` 路线。
- 结论 3：本轮已新增 `GPU1` 替代主线 `yolo11s_xray_safe_subset_gpu1_reboost_896_20260415_r1`，现在两张卡都可以统一切到更高上限的 parent 体系上。
