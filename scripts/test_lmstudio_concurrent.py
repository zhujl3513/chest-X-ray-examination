"""Test LM Studio embedding API concurrency and find optimal settings."""
import requests
import time
import concurrent.futures

url = "http://localhost:1234/v1/embeddings"
headers = {"Authorization": "Bearer sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY", "Content-Type": "application/json"}
model = "text-embedding-qwen3-embedding-8b"

def embed_one(text):
    payload = {"model": model, "input": [text]}
    resp = requests.post(url, json=payload, headers=headers, timeout=120)
    return resp.json()["data"][0]["embedding"]

# Test concurrent requests
for n_workers, n_items in [(2, 16), (4, 32), (8, 64)]:
    texts = [f"胸部X线检查发现异常病灶，需要进一步诊断评估" for _ in range(n_items)]
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(embed_one, texts))
    t1 = time.time()
    rate = n_items / (t1 - t0) if (t1 - t0) > 0 else 0
    print(f"并发={n_workers}, 总数={n_items}: {t1-t0:.1f}s, 速率={rate:.1f}条/s")

# Also test batch of 64 with single request for comparison
print("\n对比: batch=64单请求")
texts = ["胸部X线检查发现异常病灶，需要进一步诊断评估" for _ in range(64)]
payload = {"model": model, "input": texts}
t0 = time.time()
resp = requests.post(url, json=payload, headers=headers, timeout=120)
t1 = time.time()
rate = 64 / (t1 - t0) if (t1 - t0) > 0 else 0
print(f"batch=64: {t1-t0:.1f}s, 速率={rate:.1f}条/s")