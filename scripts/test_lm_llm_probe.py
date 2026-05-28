"""
LLM加载探测 — 测试状态API是否可靠，以及模型是否真正响应
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.utils.lm_manager import get_all_models, _api_request
import urllib.parse

LLM_ID = "qwen3.6-35b-a3b-apex"
BASE_URL = "http://localhost:1234"

def probe_llm_responsive():
    """直接调用chat completion看LLM是否响应"""
    from openai import OpenAI
    client = OpenAI(base_url=f"{BASE_URL}/v1", api_key="sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY", timeout=30)
    try:
        resp = client.chat.completions.create(
            model=LLM_ID,
            messages=[{"role": "user", "content": "回复'OK'即可，不要多余文字。"}],
            max_tokens=8,
            temperature=0.0,
        )
        return resp.choices[0].message.content[:100]
    except Exception as e:
        return f"FAILED: {str(e)[:200]}"

print("=" * 60)
print("LLM加载探测")
print("=" * 60)

# Step 1: 查看当前状态
print("\n[1] 当前模型状态:")
states = get_all_models()
for k, v in states.items():
    marker = " ← " + ("✅已加载" if v == "loaded" else "❌未加载")
    print(f"  {k}: {v}{marker}")

# Step 2: 如果LLM已加载，直接测试推理
if states.get(LLM_ID) == "loaded":
    print(f"\n[2] LLM已加载，直接测试推理...")
    result = probe_llm_responsive()
    print(f"  推理结果: {result}")
    sys.exit(0)

# Step 3: 发送加载请求
print(f"\n[2] 发送加载请求: {LLM_ID}")
_api_request("POST", f"/api/v0/models/{urllib.parse.quote(LLM_ID, safe='')}/load", timeout=10)
print("  加载请求已发送")

# Step 4: 轮询状态30秒
print("\n[3] 轮询状态30秒...")
for i in range(15):
    time.sleep(2)
    s = get_all_models().get(LLM_ID, "unknown")
    print(f"  t={(i+1)*2}s: state={s}")
    if s == "loaded":
        print("  状态变为loaded!")
        break

# Step 5: 直接测试推理（不管状态如何）
print(f"\n[4] 直接测试推理（当前状态: {get_all_models().get(LLM_ID, 'unknown')})")
result = probe_llm_responsive()
print(f"  推理结果: {result}")

# Step 6: 如果推理成功，再次检查状态
if not result.startswith("FAILED"):
    print(f"\n[5] 推理成功! 说明模型已加载但状态API未更新")
    print(f"  当前状态: {get_all_models().get(LLM_ID, 'unknown')}")
else:
    print(f"\n[5] 推理失败，模型可能确实未加载完成")
    # 继续等30秒再试
    print("  再等30秒...")
    time.sleep(30)
    result2 = probe_llm_responsive()
    print(f"  第二次推理结果: {result2}")
    print(f"  当前状态: {get_all_models().get(LLM_ID, 'unknown')}")

print("\n探测完成")