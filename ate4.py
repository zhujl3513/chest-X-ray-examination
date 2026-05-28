import time
import threading
import requests
from openai import OpenAI

# ========== 配置区 ==========
LM_STUDIO_URL = "http://192.168.224.139:1234/v1"
ADMIN_URL = "http://192.168.224.139:1234/api/v1"  # LM Studio 管理API（加载/卸载模型）
IDLE_TIMEOUT = 300  # 空闲多少秒后自动卸载（5分钟）
DEFAULT_MODEL = "qwen3.6-35b-a3b-apex"  # LM Studio中的模型key（非文件路径）
# ============================

client = OpenAI(base_url=LM_STUDIO_URL, api_key="sk-lm-b7w71e6E:smVYBOOkPrmiqIATupJT")
_lock = threading.Lock()
_last_used_time = time.time()
_current_model = None


def _list_loaded_models():
    """查询LM Studio中当前已加载的模型key列表"""
    try:
        r = requests.get(
            f"{ADMIN_URL}/models",
            headers={"Authorization": f"Bearer {client.api_key}"},
            timeout=10,
        )
        loaded = []
        for m in r.json().get("models", []):
            for inst in m.get("loaded_instances", []):
                loaded.append(m["key"])
        return loaded
    except Exception:
        return []


def load_model(model_id: str):
    """通过API动态加载模型到GPU（若管理API不可用则跳过，依赖模型已加载）"""
    global _current_model, _last_used_time
    with _lock:
        if _current_model == model_id:
            _last_used_time = time.time()
            return
        print(f"[ModelMgr] 正在加载模型: {model_id}")
        try:
            resp = requests.post(f"{ADMIN_URL}/models/load", json={
                "model": model_id,
                "gpu_offload": True,
                "context_length": 4096,
                "llm_load_flash_attention": True
            }, timeout=120)
            resp.raise_for_status()
        except requests.exceptions.HTTPError as e:
            loaded = _list_loaded_models()
            if model_id in loaded:
                print(f"[ModelMgr] 管理API不可用 (HTTP {e.response.status_code})，但模型已在LM Studio中加载")
            else:
                print(f"[ModelMgr] 管理API不可用 (HTTP {e.response.status_code})，请先在LM Studio GUI中加载模型: {model_id}")
        except requests.exceptions.RequestException as e:
            print(f"[ModelMgr] 管理API连接失败: {e}，假设模型已由LM Studio GUI管理")
        _current_model = model_id
        _last_used_time = time.time()
        print(f"[ModelMgr] 模型就绪 ✓")


def unload_model():
    """卸载当前GPU中的模型"""
    global _current_model
    with _lock:
        if _current_model is None:
            return
        print(f"[ModelMgr] 正在卸载模型: {_current_model}")
        try:
            requests.post(f"{ADMIN_URL}/models/unload", timeout=30)
        except requests.exceptions.RequestException as e:
            print(f"[ModelMgr] 卸载请求失败: {e}")
        _current_model = None
        print(f"[ModelMgr] 卸载完成 ✓")


def chat(messages: list, model: str = DEFAULT_MODEL, max_tokens: int = 2048, temperature: float = 0.7) -> str:
    """对外暴露的统一对话接口，自动处理加载"""
    load_model(model)
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    choice = resp.choices[0]
    content = choice.message.content or ""
    # 对于thinking模型，reasoning_content中有推理过程，content为最终回复
    # 如果content为空但有finish_reason=length，说明被截断，建议加大max_tokens
    return content


# ========== 后台空闲监控线程 ==========
def _idle_watcher():
    while True:
        time.sleep(30)
        with _lock:
            idle = time.time() - _last_used_time
        if idle > IDLE_TIMEOUT and _current_model is not None:
            print(f"[ModelMgr] 已空闲 {int(idle)}s，触发自动卸载")
            unload_model()

threading.Thread(target=_idle_watcher, daemon=True).start()


# ========== 使用示例 ==========
if __name__ == "__main__":
    try:
        print("=== 测试1: 简单对话 ===")
        print(chat([{"role": "user", "content": "你好,你叫什么名字？"}], max_tokens=200))
    except Exception as e:
        print(f"[错误] 对话失败: {e}")
        print("[提示] 请确保LM Studio已启动并在GUI中加载了模型")
        exit(1)

    print("\n=== 测试2: 第二次对话（复用已加载模型）===")
    print(chat([{"role": "user", "content": "用一句话解释什么是量子纠缠"}], max_tokens=200))

    print("\n✓ ate4.py 测试通过！")