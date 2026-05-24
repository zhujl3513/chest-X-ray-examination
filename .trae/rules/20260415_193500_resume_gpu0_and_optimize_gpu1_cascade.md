# 2026-04-15 19:35:00 | resume_gpu0_and_optimize_gpu1_cascade

## Plan
- 确认用户刚刚中断的 GPU0 训练是否为 `cascade_detection_20260415_163750`，检查是否存在可直接续训的 `last.pt`。
- 读取 `results.csv`，判断这条 GPU0 `cascade stage2` 线是否值得继续，并明确当前效果与趋势。
- 新增一个 GPU0 续训脚本，避免用户手写长命令和自定义模块加载问题。
- 基于当前 GPU0 已经跑出的 `best.pt`，为 GPU1 设计一条更优的接力精修脚本：复用同一份 `Stage2` 数据集，但从更强起点继续训练。
- 完成后做基础校验，写入执行结果，并补充 txt 总结，方便后续直接复用。

## Execution
- 已确认用户刚刚中断的 GPU0 训练对应目录为：
  - `E:\biyesheji\runs\cascade\cascade_detection_20260415_163750`
- 已读取该 run 的 `manifest.json` 与 `stage2_fine_classification\args.yaml`，确认其关键信息为：
  - `device=0`
  - `stage2_epochs=72`
  - `stage2_batch=18`
  - `stage2_imgsz=640`
  - `stage2_model=E:\biyesheji\runs\detect\yolo26s_xray_safe_decoupled_simam_20260411_r3\weights\best.pt`
  - `existing_stage2_data=E:\biyesheji\runs\cascade\cascade_detection_20260415_160146\stage2_dataset\data_stage2.yaml`
- 已确认该目录下两份关键权重都存在：
  - `weights\last.pt`
  - `weights\best.pt`
- 因此这条 GPU0 线可以继续训练，而且最稳妥的方式是直接对 `last.pt` 执行原地 `resume=True`，这样会保留优化器状态并继续写回原目录。
- 已读取 `results.csv`，确认到中断前最新跑到 `epoch 24`，当前趋势仍在缓慢上升：
  - `epoch 1` 的 `mAP50-95(B)=0.06208`
  - `epoch 20` 的 `mAP50-95(B)=0.11124`
  - `epoch 24` 的 `mAP50-95(B)=0.11256`
  - `precision(B)` 从 `0.47839` 经震荡后稳定在 `0.29419`
  - `recall(B)` 从 `0.13587` 提升到 `0.29952`
- 结合最近 5 个 epoch，`mAP50-95(B)` 仍在 `0.11124 -> 0.11256` 小幅抬升，训练损失也仍在缓慢下降，因此这条线目前不像“已经跑死”，更像“还可以继续挖一点收益”。
- 需要注意：这里看到的是 `Stage2` 裁剪数据集内部验证指标，不等同于原始整图外部 `val/test` 最终结果；但就当前训练内信号看，继续是合理的。
- 已新增 GPU0 续训脚本：
  - `scripts\resume_gpu0_cascade_stage2_20260415.ps1`
- 该脚本做法：
  - 先导入 `train_cascade_detection.py` 里的自定义模块注册补丁
  - 再用 `YOLO(last.pt).train(resume=True)` 原地恢复
  - 结果会继续保存在原目录：`E:\biyesheji\runs\cascade\cascade_detection_20260415_163750\stage2_fine_classification`
- 已为 GPU1 新增更优接力方案脚本：
  - `scripts\run_gpu1_cascade_stage2_refine_from_gpu0best_20260415.ps1`
- 这条 GPU1 新方案的优化点不是重新从旧 `yolo26s` 起训，而是：
  - 直接以 `E:\biyesheji\runs\cascade\cascade_detection_20260415_163750\stage2_fine_classification\weights\best.pt` 作为新的 `Stage2` 初始化权重
  - 继续复用现成 `Stage2` 数据集
  - 把训练放到 `GPU1`
  - 把 `stage2_batch` 提到 `26`
  - 采用 `stage2_epochs=60` 的接力精修长度，避免从较强起点继续跑过长导致收益递减
- GPU1 这条新命令启动后，会新建新的时间戳目录：
  - `E:\biyesheji\runs\cascade\cascade_detection_YYYYMMDD_HHMMSS\stage2_fine_classification`
  - 这是 `train_cascade_detection.py` 当前的默认行为，不会覆盖 GPU0 现有 run
- 已完成校验：
  - 两个新增 `.ps1` 文件 `GetDiagnostics` 均无报错
  - 使用 PowerShell Parser 解析两份脚本，均通过
- 已创建本地 git 标签备份：
  - `backup/20260415_193500_before_resume_gpu0_and_optimize_gpu1_cascade`

## Result
- GPU0：可以续训，且建议续训；当前最稳妥方式是从 `last.pt` 原地恢复，保存位置不变。
- GPU0 当前效果：内部 `Stage2 val mAP50-95(B)` 已从 `0.06208` 提升到 `0.11256`，近几个 epoch 仍在缓慢上涨。
- GPU1：更优方案不是继续从旧 `Stage2 parent` 开始，而是直接拿 GPU0 当前 `best.pt` 当起点接力精修。
- 本轮已把这两条路线分别固化为可直接执行的 PowerShell 脚本，后续无需再手敲长命令。
