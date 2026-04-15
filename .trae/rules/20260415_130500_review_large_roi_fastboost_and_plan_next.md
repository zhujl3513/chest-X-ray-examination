# 2026-04-15 13:05:00 | review_large_roi_fastboost_and_plan_next

## Plan
- 读取并对比 `yolo11s_large_roi_gpu0_fastboost_1280_20260415_r2` 与 `yolo11s_large_roi_gpu1_fastboost_1280_20260415_r1` 的训练结果、验证结果和关键曲线，判断“没有显著提升”的具体表现。
- 对照各自 parent run 与近期更优实验，确认问题主要来自起点不够强、refine 参数过保守、解冻窗口不理想，还是 ROI/损失权重仍然不够激进。
- 基于分析设计一条更可能快速显著提升的新方案，优先使用当前脚本已支持、真实可能转化为指标的组合，而不是空泛建议。
- 完成后补全执行记录、生成 txt 总结，做基础校验，并按白名单方式提交本轮重要文件与推送远端。

## Execution
- 已读取并对比两条已结束训练线：
  - `runs\detect\yolo11s_large_roi_gpu0_fastboost_1280_20260415_r2`
  - `runs\detect\yolo11s_large_roi_gpu1_fastboost_1280_20260415_r1`
- 结论不是“提升不明显”，而是“最终外部评估退化”：
  - `gpu0_fastboost_r2`：`val mAP50-95=0.11876`，`test mAP50-95=0.10682`
  - `gpu1_fastboost_r1`：`val mAP50-95=0.11200`，`test mAP50-95=0.10247`
  - 对照 parent `yolo11s_large_roi_safe_1280_gpu0_20260414_live3`：`val mAP50-95=0.16531`，`test mAP50-95=0.15423`
- 已检查两条 `fastboost` 的 `results.csv`，都在第 1 个 epoch 就接近各自峰值，后续基本横盘：
  - `gpu0_fastboost_r2` 第 1 个 epoch 已到 `0.16513`，之后长期在 `0.164-0.166` 间微抖；
  - `gpu1_fastboost_r1` 第 1 个 epoch 为 `0.15596`，第 8-9 个 epoch 见顶约 `0.15832`，随后无实质突破。
- 这说明当前 `large_roi fastboost` 路线的核心问题不是训练不够久，而是：
  - parent 本身在当前数据上的可释放增益已很有限；
  - 当前 refine 设定偏保守，更多是在原点附近抖动；
  - 即便训练内曲线不差，最终外部 `val/test` 也没有兑现，实际不值得继续。
- 已横向扫描 `runs\detect` 历史外部评估，当前最强可复用 parent 是：
  - `runs\detect\yolo11s_xray_safe_subset_20260406_r2_continue140_gpu0_20260412_r1`
  - 其 `val mAP50-95=0.19949`，`test mAP50-95=0.19944`
- 已确认该 parent 明显高于：
  - `yolo26s_xray_safe_decoupled_simam_20260411_r3` 的 `test mAP50-95=0.16480`
  - `yolo11s_large_roi_safe_1280_gpu0_20260414_live3` 的 `test mAP50-95=0.15423`
- 因此本轮不再继续围绕 `large_roi fastboost` 微调，而是直接新建更强替代训练线：
  - `configs\train_lines\yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1.yaml`
- 新线的核心思路：
  - 直接切换到当前工程里外部测试最强的 `subset best.pt` 作为 parent；
  - 保留当前脚本已验证有效的增强手段：ROI crop、Focal Loss、方向加权 CIoU、综合早停、渐进解冻；
  - 采用 `imgsz=896`，兼顾小目标分辨率提升与吞吐；
  - 采用更主动的解冻与微调：`freeze=2`，`progressive_unfreeze_epoch=8`，之后全量解冻；
  - 相比当前 `large_roi fastboost`，这是一条“换强父模型重启”的路线，而不是“在弱提升 parent 上继续细抠”。
- 已完成基础校验：
  - `GetDiagnostics` 检查新 YAML 与本记录文件均无报错。

## Result
- 结论 1：`yolo11s_large_roi_gpu0_fastboost_1280_20260415_r2` 和 `yolo11s_large_roi_gpu1_fastboost_1280_20260415_r1` 都不建议继续作为主线。
- 结论 2：如果目标是“快速显著提升”，当前最靠谱的办法不是继续磨 `large_roi fastboost`，而是直接从 `test mAP50-95≈0.1994` 的最强 `subset` parent 重新开线。
- 结论 3：本轮已给出新的替代训练线 `yolo11s_xray_safe_subset_gpu0_reboost_896_20260415_r1`，优先建议先跑这条。
- 补充建议：若你还想要系统层面的更快收益，可以在推理阶段叠加现有“先分类再检测”的门控策略；但从训练收益角度看，先把 parent 切到最强历史线，性价比最高。
