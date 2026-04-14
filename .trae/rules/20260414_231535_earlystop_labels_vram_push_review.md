# 2026-04-14 23:15:35 | earlystop_labels_vram_push_review

## Plan
- 先基于当前 `HEAD` 创建本地 git 标签备份，且后续仅对白名单文件做提交，不纳入现有工作区中的历史删除项和无关改动。
- 审查 `train_yolo_detection_v1.py` 与 Ultralytics 训练/验证流程，设计更合理的综合早停机制，结合 `mAP50-95`、训练损失、验证损失及趋势判断，避免单指标过早停止。
- 修复训练/验证阶段生成的 JPG 可视化框没有类别标签的问题，确保输出包含类别名，并尽量保留置信度信息。
- 优化 `yolo11s_parallel_medhead_gpu1_best_refine_1024_20260414.yaml` 及相关配置，让 20G 显卡训练更接近 16G 显存使用，同时不牺牲速度，优先通过批量、workers、prefetch、persistent_workers 等低风险参数调整。
- 复核 `runs\detect\yolo11s_parallel_medhead_gpu1_1024_20260414_r1` 的收敛情况，判断是否值得继续训练，并给出依据。
- 完成后做静态检查、更新本记录的执行结果，最后仅提交本次涉及的重要代码与配置文件并尝试推送远端，不删除任何文件。

## Execution
- 已先读取 `记忆.md`，并确认继续遵守“禁止删除任何文件、优先增量修改、训练前先做本地 git 备份”的项目约束。
- 已创建本地 git 标签备份：`backup/20260414_233800_before_earlystop_labels_vram_push`。
- 已在 `train_yolo_detection_v1.py` 中扩展 YAML/CLI/环境变量透传白名单，新增以下综合早停参数：
  - `smart_early_stop`
  - `smart_early_stop_min_epochs`
  - `smart_early_stop_overfit_patience`
  - `smart_early_stop_metric_delta`
  - `smart_early_stop_val_delta`
  - `smart_early_stop_gap_ratio`
- 已在 `train_yolo_detection_v1.py` 中新增训练期补丁 `_patch_ultralytics_smart_early_stopping()`：
  - 保持与 Ultralytics 现有 `EarlyStopping` 接口兼容；
  - 在 `validate()` 阶段同时采集 `metrics/mAP50-95(B)`、训练损失总和、验证损失总和；
  - 只有在“指标实质提升”或“验证损失改善且指标未显著变差”时才刷新最优 epoch；
  - 对“训练损失继续下降、验证损失恶化、指标停滞且 val/train gap 变大”的过拟合趋势单独计数并触发更合理的提前停止；
  - 保留原生 `patience` 概念，同时用 `min_epochs` 防止过早停止。
- 已新增 `_patch_ultralytics_training_plot_labels()`，对 `DetectionTrainer.plot_training_samples()` 进行运行时补丁：
  - 训练阶段生成的 `train_batch*.jpg` 现在会把数据集 `names` 传给 `plot_images()`；
  - 因此训练图中的彩色框将显示类别名；
  - 验证/预测图原本已有 `names`，本次补丁主要补齐训练图标签缺失问题。
- 已优化两份 `medhead` 训练配置：
  - `configs/train_lines/yolo11s_parallel_medhead_gpu1_1024_20260414.yaml`
  - `configs/train_lines/yolo11s_parallel_medhead_gpu1_best_refine_1024_20260414.yaml`
- 本次显存与吞吐优化采用低风险组合，而不是激进改结构：
  - `workers: 6`
  - `prefetch_factor: 4`
  - `persistent_workers: true`
  - refine 线 `batch: 15`
  - 主训练线保持 `batch: 20`
  - 同时为两条线启用综合早停参数，避免只是“堆显存”却更容易过拟合或误停。
- 已复核 `runs\detect\yolo11s_parallel_medhead_gpu1_1024_20260414_r1\results.csv`：
  - 从 epoch 44 到 epoch 55，`mAP50-95` 大体仍在高位震荡并继续创出更优结果；
  - epoch 50 为 `0.11760`，epoch 54 为 `0.11667`，epoch 55 为 `0.11755`；
  - 同期训练损失仍持续下降，说明这条线尚未出现“明确无收益的长平台期”。
- 已完成静态校验：
  - `GetDiagnostics` 检查 `train_yolo_detection_v1.py` 与两份 YAML 均无诊断报错；
  - `python -m py_compile E:\biyesheji\train_yolo_detection_v1.py` 通过。

## Result
- 本轮已完成“综合早停 + 训练图标签修复 + medhead 显存/吞吐轻量优化”的代码与配置修改，且未删除任何文件。
- 对问题 1：现在可以基于 `mAP50-95`、训练损失、验证损失、val/train gap 综合判断，不再只看单一 fitness。
- 对问题 2：训练输出的 JPG 已补齐类别名；验证/预测图会继续显示类别名，预测框仍可保留置信度。
- 对问题 3：`medhead` 两份 YAML 已做“小幅抬高显存占用、尽量不降速”的调整，目标是更接近 16G 显存利用，而不是以牺牲训练速度换显存。
- 对问题 5：`runs\detect\yolo11s_parallel_medhead_gpu1_1024_20260414_r1` 目前仍有继续训练价值，暂不建议手动停止；更合理的做法是让新综合早停策略接管后续判断。
- 待完成项：仅对白名单文件进行 git 提交，并尝试配置/推送远端仓库，但绝不纳入当前工作区内已有的历史删除项。
