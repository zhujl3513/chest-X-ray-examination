"""GPU1续训诊断v2 - 模拟完整训练初始化流程，定位resume失效根因"""
import sys, os, json, shutil, importlib
from pathlib import Path
from datetime import datetime

sys.path.insert(0, 'E:/biyesheji')
os.environ['PYTHONPATH'] = 'E:/biyesheji/ultralytics'
os.environ['BIYESHEJI_FORCE_ARGS_RESUME_TRUE'] = '1'

# 导入训练脚本并应用所有补丁
import train_yolo_detection_v1 as tdv

print('=' * 70)
print('步骤1: 应用所有补丁')
print('=' * 70)
tdv._configure_console_output()
tdv._patch_matplotlib_font_manager()
tdv._patch_ultralytics_cfg_custom_keys()
tdv._patch_ultralytics_csv_write_retry()
tdv._patch_ultralytics_resume_optimizer_mismatch()
tdv._patch_ultralytics_resume_runtime_overrides()
tdv._patch_ultralytics_args_yaml_resume_flag()
tdv._patch_ultralytics_training_plot_labels()
tdv._patch_ultralytics_results_plotter()
tdv._patch_ultralytics_smart_early_stopping()
tdv._patch_ultralytics_windows_multi_gpu_data_parallel()
tdv._patch_ultralytics_eval_dataloader_limits()
tdv._patch_ultralytics_numeric_multi_scale()
print('[OK] 所有补丁已应用')

print('\n' + '=' * 70)
print('步骤2: 构建配置')
print('=' * 70)
prepared = tdv._default_train_config()
yaml_path = 'E:/biyesheji/configs/train_lines/gpu1_yolo11l_medical_continue_896_20260512_r2.yaml'
yaml_config = tdv._load_training_args_yaml(yaml_path)
prepared.update(yaml_config)
prepared = tdv._normalize_prepared_config(prepared)

resume_mode = bool(prepared["resume"])
print(f'resume (from YAML) = {resume_mode}')
print(f'resume_checkpoint = {prepared.get("resume_checkpoint")}')
print(f'project = {prepared["project"]}')
print(f'name = {prepared["name"]}')
print(f'model_cfg = {prepared.get("model_cfg")}')

print('\n' + '=' * 70)
print('步骤3: 解析续训检查点')
print('=' * 70)
save_dir = Path(prepared["project"]) / prepared["name"]
print(f'save_dir = {save_dir}')
print(f'save_dir存在 = {save_dir.exists()}')

resume_checkpoint = tdv._resolve_resume_checkpoint(prepared)
print(f'resume_checkpoint = {resume_checkpoint}')
print(f'文件存在 = {resume_checkpoint.exists()}')

checkpoint_is_current_last = (
    resume_checkpoint.name.lower() == "last.pt"
    and resume_checkpoint.parent.parent.name == str(prepared["name"])
)
print(f'checkpoint_is_current_last = {checkpoint_is_current_last}')

print('\n' + '=' * 70)
print('步骤4: 注册自定义模块后检查检查点')
print('=' * 70)
# 先注册自定义模块
tdv._patch_ultralytics_custom_modules(enable_custom_arch=bool(prepared.get("model_cfg")))
tdv._patch_ultralytics_detection_loss()
print('[OK] 自定义模块和loss已注册')

# 再检查
checkpoint_meta = tdv._inspect_resume_checkpoint(resume_checkpoint)
print(f'checkpoint_meta = {json.dumps(checkpoint_meta, ensure_ascii=False)}')

ultralytics_resume_mode = checkpoint_is_current_last
if ultralytics_resume_mode and not checkpoint_meta["resumable"]:
    print(f'\n*** 关键问题: ultralytics_resume_mode 被设置为 False 因为 checkpoint 不可恢复! ***')
    ultralytics_resume_mode = False
    effective_epochs = int(prepared["epochs"]) - int(checkpoint_meta.get("epoch", -1) + 1)
    if checkpoint_meta.get("epoch", -1) >= 0:
        effective_epochs = int(prepared["epochs"]) - (int(checkpoint_meta["epoch"]) + 1)

print(f'\nultralytics_resume_mode = {ultralytics_resume_mode}')

print('\n' + '=' * 70)
print('步骤5: 模拟 model.train 调用')
print('=' * 70)
model_path = str(resume_checkpoint)
print(f'model_path = {model_path}')

# 模拟 scratch_init 判断
scratch_init = bool(prepared.get("model_cfg") and prepared.get("init_from_scratch") and not resume_mode)
print(f'scratch_init = {scratch_init}')

if prepared.get("model_cfg") and not resume_mode:
    print('分支A: 从model_cfg创建，fresh training')
else:
    print(f'分支B: 从model_path加载 (last.pt)')

print('\n' + '=' * 70)
print('步骤6: Monkey-patch check_resume 来追踪')
print('=' * 70)
from ultralytics.engine.trainer import BaseTrainer

original_check_resume = BaseTrainer.check_resume
captured = {}

def intercept(self, overrides=None):
    print(f'\n[INTERCEPT] check_resume 被调用')
    print(f'  self.args.resume (before) = {getattr(self.args, "resume", False)}')
    
    project = getattr(self.args, "project", "E:/biyesheji/runs/detect")
    name = getattr(self.args, "name", "unknown")
    save_dir_guess = Path(project) / name
    print(f'  推测 save_dir = {save_dir_guess}')
    print(f'  self.args.exist_ok = {getattr(self.args, "exist_ok", "N/A")}')
    
    # 检查last.pt是否存在
    last_pt_path = save_dir_guess / 'weights' / 'last.pt'
    print(f'  查找 last.pt 路径 = {last_pt_path}')
    print(f'  last.pt 存在 = {last_pt_path.exists()}')
    
    result = original_check_resume(self, overrides)
    
    captured['start_epoch'] = getattr(self, 'start_epoch', -1)
    captured['epochs'] = getattr(self, 'epochs', -1)
    captured['resume'] = getattr(self.args, 'resume', False)
    captured['save_dir'] = str(getattr(self, 'save_dir', 'NOT SET'))
    print(f'[INTERCEPT] After: start_epoch={captured["start_epoch"]}, epochs={captured["epochs"]}, resume={captured["resume"]}')
    print(f'[INTERCEPT] save_dir={captured["save_dir"]}')
    
    return result

BaseTrainer.check_resume = intercept

print('[OK] check_resume 已被拦截')

# 现在模拟 model.train() 调用
from ultralytics import YOLO

print('\n' + '=' * 70)
print('步骤7: 模拟 model.train() 实际调用')
print('=' * 70)

# 先备份 args.yaml
args_yaml_path = save_dir / "args.yaml"
args_yaml_backup = save_dir / ("args_backup_%s.yaml" % datetime.now().strftime('%Y%m%d_%H%M%S'))
if args_yaml_path.exists():
    shutil.copy2(str(args_yaml_path), str(args_yaml_backup))
    print(f'[备份] args.yaml -> {args_yaml_backup.name}')

train_kwargs = {
    "data": str(prepared["data"]),
    "epochs": int(prepared["epochs"]),
    "imgsz": int(prepared["imgsz"]),
    "batch": 1,
    "device": "cpu",
    "workers": 0,
    "project": str(prepared["project"]),
    "name": str(prepared["name"]),
    "exist_ok": True,
    "resume": ultralytics_resume_mode,
    "patience": 5,
}

print(f'train_kwargs:')
for k, v in train_kwargs.items():
    print(f'  {k} = {v}')

print('\n调用 model.train(**train_kwargs)...')
try:
    model = YOLO(model_path)
    print(f'[YOLO] 模型已从 {model_path} 加载')
    print(f'[YOLO] model.ckpt keys = {list(model.ckpt.keys())[:15]}')
    print(f'[YOLO] model.ckpt epoch = {model.ckpt.get("epoch", "N/A")}')
    
    results = model.train(**train_kwargs)
except Exception as e:
    print(f'[ERROR] {type(e).__name__}: {e}')
    import traceback
    traceback.print_exc()

print('\n' + '=' * 70)
print('=== 最终结果 ===')
print('=' * 70)
print(f'start_epoch = {captured.get("start_epoch", "NOT CAPTURED")}')
print(f'epochs = {captured.get("epochs", "NOT CAPTURED")}')
print(f'resume = {captured.get("resume", "NOT CAPTURED")}')

if captured.get('start_epoch', 0) >= 13:
    print('\n*** SUCCESS: 续训正确，从 epoch %d 开始 ***' % captured['start_epoch'])
else:
    print('\n*** FAILURE: 续训失败，start_epoch=%s，应从 epoch 13+ 开始 ***' % captured.get('start_epoch', 'N/A'))

# 检查 args.yaml 是否被覆盖
if args_yaml_path.exists():
    print(f'\n检查 args.yaml:')
    with open(args_yaml_path, 'r', encoding='utf-8') as f:
        for line in f:
            if 'resume' in line.lower():
                print(f'  {line.rstrip()}')