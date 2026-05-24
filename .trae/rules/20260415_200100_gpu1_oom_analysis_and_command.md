# 2026-04-15 20:01:00 | gpu1_oom_analysis_and_command

## Plan
- 确认 GPU1 训练时出现 `CUDA out of memory` 的真实原因，而不是只根据进度条中的显存数字判断。
- 结合当前 GPU 可用显存、`cascade stage2` 原始参数和脚本限制，重新设计更稳且更快的 GPU1 训练命令。
- 保持用户偏好的 PowerShell 环境变量格式，直接输出可复制命令。
- 写回本轮分析结论，便于后续继续调整。

## Execution
- 已检查当前显卡状态：
  - GPU0：`memory.used=9300MB`
  - GPU1：`memory.used=7420MB`，`memory.free=12834MB`
- 这说明 GPU1 当时并不是“20G 全空”，而是只有约 `12.8G` 可用。
- 已确认还有一个 GPU1 计算进程存在，但因权限限制无法读取其详细占用；这也解释了为什么用户看到训练进度条是 `6.98G`，却仍然在后续步骤 OOM。
- 已结合报错栈确认 OOM 发生在：
  - `optimizer_step()`
  - `clip_grad_norm_()`
- 该阶段属于一次迭代中的显存峰值区间，因此进度条显示的 `GPU_mem` 不能代表真正峰值显存。
- 已读取当前 `cascade stage2` 历史训练参数：
  - `batch=18`
  - `workers=8`
  - `cache='disk'`
  - `imgsz=640`
- 已检查 `train_cascade_detection.py`，确认其 `Stage2` 训练参数中：
  - `workers=8` 写死
  - `cache='disk'` 写死
- 因此原来的 GPU1 命令即使把 `batch` 提高到 `26`，也没有同步优化 dataloader 吞吐，属于“显存更激进，但加载侧仍偏保守”的组合。
- 新方案的设计原则：
  - 用 `best.pt` 做新起点，而不是继续沿用失败的激进 batch 命令；
  - 若 GPU1 不能清空其他进程，则优先稳定，推荐 `batch=20`；
  - 若 GPU1 可以独占，推荐 `batch=24`，目标更接近 `16G`；
  - 同时显式启用 `cache='ram'`、`workers=10`；
  - 关闭确定性约束 `deterministic=False`，换取更好的吞吐。
- 另外补充：
  - 在设置 `CUDA_VISIBLE_DEVICES='1'` 后，进程内部这张卡会被重新编号为逻辑 `0`；
  - 因此新命令中应使用 `device='0'`，避免设备编号错位。

## Result
- 本次 OOM 的直接原因不是“模型只用了 7G 却异常报错”，而是：
  - GPU1 实际只剩约 `12.8G` 可用；
  - 进度条显存不是峰值；
  - `optimizer_step/clip_grad_norm_` 阶段会短时冲高；
  - 再叠加 CUDA 内存碎片和其他进程占用，最终触发 OOM。
- 已整理两档 GPU1 命令：
  - 独占 GPU1 时的高利用率版本：`batch=24`
  - GPU1 仍有其他进程占用时的稳妥版本：`batch=20`
