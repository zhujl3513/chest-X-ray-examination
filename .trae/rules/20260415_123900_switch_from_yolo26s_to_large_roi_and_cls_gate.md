# 2026-04-15 12:39:00 | switch_from_yolo26s_to_large_roi_and_cls_gate

## Plan
- 复核 `runs\detect\yolo26s_parallel_gpu0_fastboost_896_20260415_r1` 的首轮表现，判断是否应继续保留该训练线。
- 检查工程内是否已有“先分类再检测”所需的分类训练、分类权重与级联推理能力，避免重复造轮子。
- 若确认 `yolo26s` 路线不适合，则新增一条更稳的替代训练线，优先复用历史上已验证更强的 parent checkpoint。
- 完成后做基础校验，写出本轮执行结论，并按白名单方式仅提交本次新增的重要文件。

## Execution
- 已确认 `runs\detect\yolo26s_parallel_gpu0_fastboost_896_20260415_r1\results.csv` 首个 epoch 表现非常差，首轮 `mAP50-95` 接近 0，和你观察一致。这说明该线不是“需要再多等几轮”的正常抖动，而是起点就偏离目标分布，继续投入价值很低。
- 已检查工程中现有分类/级联能力：
  - `train_yolo26_classification_v1.py` 可直接训练 YOLO 分类模型。
  - `train_hybrid_classification_v1.py` 可训练混合分类模型。
  - `cascade_triage_inference_v1.py` 已实现“先分类，再决定是否进入检测”的级联推理思路。
- 已复核已有分类实验摘要，当前工程内已经存在较强的前置分类器：
  - `runs\classify\image\image_cls_binary_medical_v1_20260403`：`test_accuracy=0.99424`，`test_macro_f1=0.99316`
  - `runs\classify\image\image_cls_binary_xiongbu_pretrained_20260403`：`test_accuracy=0.98962`，`test_macro_f1=0.98618`
  这说明“先分类再检测”作为系统级路线是成立的，但它更适合作为推理门控方案，而不是把当前这条失败的 `yolo26s` 检测线硬救活。
- 已新增替代训练线配置：
  - `configs\train_lines\yolo11s_large_roi_gpu0_fastboost_1280_20260415_r2.yaml`
- 新训练线的设计原则：
  - 放弃 `yolo26s`，改回已经在本项目数据上验证过更稳、更强的 `yolo11s_large_roi_safe_1280_gpu0_20260414_live3` 作为父模型。
  - 保持 `imgsz=1280` 与 ROI 精修风格，继续强化病灶区域学习，而不是重新冒险换到首轮就崩的 backbone。
  - 使用更温和的 refine 设定：`freeze=4`，并在 `epoch 18` 解冻到 `2`；`lr0=9e-6`；`epochs=100`；`patience=20`。
  - 继续开启综合早停，避免解冻前后被单点波动误停。
- 已完成校验：
  - `GetDiagnostics` 检查新 YAML 无报错。
- 已检查当前工作区，存在大量非本次产生的历史改动；已遵循你的选择，仅按白名单提交本次新增文件，不处理其他文件。

## Result
- 结论 1：`runs\detect\yolo26s_parallel_gpu0_fastboost_896_20260415_r1` 建议直接废弃，不建议继续训练。
- 结论 2：你的“先分类再检测”方向是对的，而且工程里已有高精度分类器和级联推理能力；更合适的落地方式是：
  - 训练阶段：先把检测线切回更稳的 `large_roi` parent；
  - 推理阶段：让二分类/胸部分类模型先筛，再把可疑图像送入检测器。
- 结论 3：本轮已给出新的 GPU0 替代训练线，可直接启动验证，不必再把 GPU 资源浪费在 `yolo26s fastboost` 上。
