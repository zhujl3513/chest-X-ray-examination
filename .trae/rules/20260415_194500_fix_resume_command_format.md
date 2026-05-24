# 2026-04-15 19:45:00 | fix_resume_command_format

## Plan
- 定位 `resume_gpu0_cascade_stage2_20260415.ps1` 的实际报错根因，避免继续让用户使用会失败的续训方式。
- 在不改动用户其他训练配置的前提下，修复续训脚本中的 Python 字符串拼接问题。
- 按用户指定的环境变量风格，直接给出 GPU0 续训命令和 GPU1 新训练命令，确保可以复制即用。
- 完成后做基础语法校验，并写入简短总结，便于后续查阅。

## Execution
- 已根据用户提供的报错确认失败点位于 `resume_gpu0_cascade_stage2_20260415.ps1` 内嵌 Python 代码：
  - 原写法把 PowerShell 变量直接拼进 Python 原始字符串，实际展开后变成 `sys.path.insert(0, rE:\biyesheji)`，因此触发 `SyntaxError`。
- 已修复脚本：
  - 不再把路径直接插入 Python 字符串；
  - 改为通过 `sys.argv[1]`、`sys.argv[2]` 接收 `ProjectRoot` 和 `ResumeCheckpoint`；
  - 再在 Python 内部调用 `sys.path.insert(0, project_root)` 与 `YOLO(resume_checkpoint).train(resume=True)`。
- 已完成校验：
  - `GetDiagnostics` 检查 `scripts\resume_gpu0_cascade_stage2_20260415.ps1` 无报错；
  - PowerShell Parser 解析通过。
- 已按用户要求整理两条“环境变量 + 训练命令”格式：
  - GPU0：`cascade stage2` 原地续训命令
  - GPU1：从 GPU0 当前 `best.pt` 接力精修的新训练命令

## Result
- `resume_gpu0_cascade_stage2_20260415.ps1` 里的语法错误已修复。
- 现在既可以继续用修复后的 `.ps1`，也可以直接复制我整理出的 PowerShell 环境变量命令来运行。
- GPU0 建议继续原地恢复；GPU1 建议从 GPU0 当前 `best.pt` 起步，而不是从旧 `yolo26s` 权重重新开。
