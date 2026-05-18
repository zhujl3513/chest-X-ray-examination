"""GPU1 resume flow minimal test - just test Ultralytics core resume"""
import sys, os
sys.path.insert(0, 'E:/biyesheji')
os.environ['PYTHONPATH'] = 'E:/biyesheji/ultralytics'

import train_yolo_detection_v1 as tdv
tdv._patch_ultralytics_custom_modules(enable_custom_arch=True)
tdv._patch_ultralytics_detection_loss()
tdv._patch_ultralytics_resume_optimizer_mismatch()
print('[OK] Patches applied')

from ultralytics import YOLO

last_pt = r'E:\biyesheji\runs\detect\gpu1_yolo11l_medical_continue_896_20260512_r2\weights\last.pt'
print('[LOAD] Loading model from last.pt...')

model = YOLO(last_pt)

print('[CKPT] epoch=%s, best_fitness=%s' % (model.ckpt.get('epoch', 'N/A'), model.ckpt.get('best_fitness', 'N/A')))

# Check Ultralytics internal resume check
from ultralytics.engine.trainer import BaseTrainer

original_check_resume = BaseTrainer.check_resume
captured = {}

def intercept(self, overrides=None):
    print('[INTERCEPT] check_resume called with overrides=%s' % overrides)
    print('[INTERCEPT] self.args.resume (before) = %s' % getattr(self.args, 'resume', False))
    result = original_check_resume(self, overrides)
    captured['start_epoch'] = getattr(self, 'start_epoch', -1)
    captured['epochs'] = getattr(self, 'epochs', -1)
    captured['resume_ckpt'] = getattr(self, 'resume_ckpt_path', None) or str(getattr(self, 'ckpt_path', '') or '')
    print('[INTERCEPT] After: start_epoch=%s, epochs=%s, resume_ckpt=%s' % (captured['start_epoch'], captured['epochs'], captured['resume_ckpt'][-80:]))
    return result

BaseTrainer.check_resume = intercept

print('\n[TRAIN] Calling model.train(resume=True, device=cpu, workers=0, batch=1, epochs=80)...')
try:
    model.train(
        resume=True,
        device='cpu',
        workers=0,
        batch=1,
        epochs=80,
        name='gpu1_yolo11l_medical_continue_896_20260512_r2',
        project='E:/biyesheji/runs/detect',
        exist_ok=True,
        data='C:/Users/46523/Desktop/datasets/yolo_combined_dataset_v1/data.yaml',
    )
except Exception as e:
    print('[TRAIN ERROR] %s: %s' % (type(e).__name__, e))

print('\n=== FINAL ===')
print('start_epoch = %s (should be >= 13)' % captured.get('start_epoch', 'NOT SET'))
print('epochs = %s' % captured.get('epochs', 'NOT SET'))
if captured.get('start_epoch', 0) <= 1:
    print('*** PROBLEM: Training started from epoch 0/1, resume did not work! ***')
else:
    print('*** OK: Resume worked correctly, starting from epoch %s ***' % captured['start_epoch'])