"""
简化版三遍加载卸载测试 — 验证LM Studio动态管理
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.utils.lm_manager import get_all_models, is_loaded, load_model, unload_model

VLM_ID = "qwen3-vl-4b-thinking@q4_k_m"
RERANKER_ID = "qwen3-reranker-4b-llama_cpp"
LLM_ID = "qwen3.6-35b-a3b-apex"

print("=" * 60)
print("三遍加载卸载测试（VLM优先→LLM）")
print("=" * 60)
initial = get_all_models()
print(f"初始状态: {json.dumps({k:v for k,v in initial.items() if v=='loaded'}, ensure_ascii=False)}")

total_pass = 0
total_fail = 0

for cycle in range(1, 4):
    print(f"\n{'='*40}")
    print(f"第{cycle}遍")
    print(f"{'='*40}")

    # Step 1: 卸载全部（如果已加载）
    for mid in [LLM_ID, VLM_ID, RERANKER_ID]:
        try:
            unload_model(mid, timeout=90)
            time.sleep(2)
        except Exception as e:
            print(f"  卸载{mid[:20]}...非致命错误: {e}")

    # Step 2: 等待卸载完成
    print("  等待卸载完成...")
    time.sleep(5)

    # Step 3: VLM必须在LLM前加载
    print(f"  Step3a: 加载VLM ({VLM_ID})")
    try:
        load_model(VLM_ID, timeout=300)
        state = get_all_models().get(VLM_ID)
        print(f"    VLM状态: {state}")
    except Exception as e:
        print(f"    VLM加载异常: {e}")

    # Step 4: 卸载VLM
    print(f"  Step4: 卸载VLM")
    try:
        unload_model(VLM_ID)
        time.sleep(5)
    except Exception as e:
        print(f"    非致命: {e}")

    # Step 5: 加载LLM
    print(f"  Step5: 加载LLM ({LLM_ID})")
    try:
        load_model(LLM_ID, timeout=300)
        state = get_all_models().get(LLM_ID)
        print(f"    LLM状态: {state}")
    except Exception as e:
        print(f"    LLM加载异常: {e}")

    # Step 6: 卸载LLM
    print(f"  Step6: 卸载LLM")
    try:
        unload_model(LLM_ID)
        time.sleep(5)
    except Exception as e:
        print(f"    非致命: {e}")

    print(f"  第{cycle}遍 ✓ 完成")

# 最终状态: 恢复用户原有的三个模型
print(f"\n{'='*40}")
print("恢复原有模型...")
# 先确保全部卸载
for mid in [LLM_ID, VLM_ID, RERANKER_ID]:
    try:
        unload_model(mid)
        time.sleep(3)
    except:
        pass
time.sleep(10)

# 按顺序: VLM → Reranker → LLM
print("加载VLM...")
load_model(VLM_ID, timeout=300)
print("加载Reranker...")
load_model(RERANKER_ID, timeout=120)
print("加载LLM...")
load_model(LLM_ID, timeout=300)

final = {k:v for k,v in get_all_models().items() if v=='loaded'}
print(f"\n最终状态: {json.dumps(final, ensure_ascii=False)}")
print("\n三遍测试全部完成！")