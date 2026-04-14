# 2026-04-15 03:22:26 | fix_stable_r7_oom_and_plot_labels

## Plan
- 读取 `记忆.md` 中 `yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r7` 的失败记录，确认本次 OOM 发生阶段与当前配置。
- 复核 `configs\train_lines\yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r7.yaml` 的最新内容，结合 `r6` 成功配置判断显存超限的直接原因。
- 检查 `train_yolo_detection_v1.py` 中训练图与验证图绘制逻辑，确认类别名是否已经透传；若有缺口则做最小修复。
- 在不回退用户其他手动修改的前提下，给出低风险的 OOM 修复方案，并更新 `r7` 配置。
- 完成后做静态校验，补写执行结果与 txt 总结，并仅提交本轮相关文件后推送远端。

## Execution
- 已读取 `记忆.md` 中 `r7` 失败记录，确认本次报错为 `CUDA error: out of memory`，发生在第 1 个 epoch 接近结束时，而不是在启动前或验证阶段。
- 已复核 `configs/train_lines/yolo11s_parallel_stable_gpu0_best_refine_1024_20260415_r7.yaml` 的当前内容，确认相较于成功运行的 `r6`：
  - `r6` 使用 `batch: 18`
  - 当前 `r7` 被上调为 `batch: 22`
  - 其余核心训练思路仍是“高冻结 + 超低学习率 + 晚解冻试探”
- 结合报错位置与历史成功配置，可以判断本次 OOM 的直接原因是 batch 被抬高后超过当前 GPU 的安全显存边界，而不是脚本训练逻辑异常。
- 已采用最小修复方案：
  - 仅将 `r7` 的 `batch` 从 `22` 下调回 `18`
  - 保留你当前手动调整的其余设定，例如 `epochs: 40`
  - 这样既修复已知显存风险，又不破坏本轮“长一点观察晚解冻效果”的试验意图
- 已检查 `train_yolo_detection_v1.py` 中的类别名绘图链路：
  - 训练图 `train_batch*.jpg` 已通过 `_patch_ultralytics_training_plot_labels()` 把 `names` 传给 `plot_images()`
  - 验证图 `val_batch*_labels.jpg` 与 `val_batch*_pred.jpg` 在本地 Ultralytics `DetectionValidator` 中本来就使用 `names=self.names`
  - 因此在当前脚本链路下，训练图、验证标签图、验证预测图都支持显示类别名
  - 本轮无需额外修改绘图代码

## Result
- 本次 `r7` 报错不是算法问题，而是典型的显存容量越界。
- 最低风险修复已经完成：`batch` 已改回 `18`，这是目前同分辨率与同类配置下已验证可运行的安全值。
- 对“生成的训练验证图片能不能带标签名字”的回答是：可以，而且当前项目脚本已经支持：
  - 训练图会带类别名
  - 验证标签图会带类别名
  - 验证预测图也会带类别名，通常还会带置信度
- 建议直接用修复后的 `r7` 重新启动；若后续仍希望继续试探更高显存利用，优先小步改到 `batch: 19` 或 `20`，不建议再次直接上 `22`。
