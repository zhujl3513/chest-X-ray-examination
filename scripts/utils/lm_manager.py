"""
LM Studio 动态模型管理器 — 用时加载、闲时卸载
支持：LLM (Qwen3.6-35B)、VLM (Qwen3VL-4B)、Reranker (Qwen3-4B)
策略：VLM优先 → VLM分析 → VLM卸载 → LLM加载 → LLM生成 → LLM卸载
"""
import urllib.request, urllib.parse, urllib.error
import json, time, base64, threading, os, sys
from pathlib import Path
from io import BytesIO

# ============ 模型配置 ============
MODELS = {
    "llm": {
        "id": "qwen3.6-35b-a3b-apex",
        "name": "Qwen3.6-35B-A3B-APEX",
        "role": "llm",
        "gpu_offload": 40,
        "context_length": 80000,
        "cpu_threads": 8,
        "eval_batch_size": 512,
        "max_concurrent": 4,
        "max_tokens": 80000,
        "expert_count": 8,
        "kv_cache": True,
        "kv_cache_gpu": True,
    },
    "vlm": {
        "id": "qwen3-vl-4b-thinking@q4_k_m",
        "name": "Qwen3VL-4B-Thinking",
        "role": "vlm",
        "gpu_offload": 36,
        "context_length": 50000,
        "cpu_threads": 5,
        "eval_batch_size": 512,
        "max_concurrent": 4,
        "max_tokens": 4096,
        "kv_cache": True,
        "kv_cache_gpu": True,
    },
    "reranker": {
        "id": "qwen3-reranker-4b-llama_cpp",
        "name": "Qwen3-Reranker-4B",
        "role": "reranker",
        "gpu_offload": 30,
        "context_length": 8192,
        "cpu_threads": 5,
        "eval_batch_size": 512,
        "max_concurrent": 4,
        "max_tokens": 8,
        "kv_cache": True,
        "kv_cache_gpu": True,
    },
    "embedding": {
        "id": "text-embedding-qwen3-embedding-8b",
        "name": "Qwen3-Embedding-8B",
        "role": "embedding",
        "gpu_offload": 30,
        "context_length": 8192,
        "cpu_threads": 5,
        "eval_batch_size": 512,
        "max_concurrent": 4,
        "kv_cache": False,
        "kv_cache_gpu": False,
    },
}

BASE_URL = "http://localhost:1234"
API_KEY = "sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY"
REQUEST_TIMEOUT = 3600
LOAD_TIMEOUT = 600
UNLOAD_TIMEOUT = 90
IDLE_UNLOAD_SECONDS = int(os.environ.get("LM_STUDIO_IDLE_UNLOAD_SECONDS", "900"))

_lock = threading.Lock()
_last_activity_time = 0.0
_unload_timer = None
_initial_state_snapshot = False


def _api_request(method, path, data=None, timeout=30):
    url = f"{BASE_URL}{path}"
    body = json.dumps(data).encode("utf-8") if data else None
    req = urllib.request.Request(url, method=method, data=body)
    req.add_header("Authorization", f"Bearer {API_KEY}")
    req.add_header("Content-Type", "application/json")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
        raise RuntimeError(f"LM Studio API {method} {path} -> HTTP {e.code}: {err_body[:500]}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"LM Studio 连接失败 ({path}): {e.reason}")


def _get_models_v1():
    data = _api_request("GET", "/api/v1/models", timeout=10)
    return data.get("models", []) if isinstance(data, dict) else []


def _get_loaded_instance_ids(model_id):
    """Return loaded instance ids for a v1 model key."""
    try:
        for item in _get_models_v1():
            if not isinstance(item, dict) or item.get("key") != model_id:
                continue
            instances = item.get("loaded_instances") or []
            return [str(ins.get("id")) for ins in instances if isinstance(ins, dict) and ins.get("id")]
    except Exception as exc:
        print(f"[LMManager] v1加载状态读取失败，回退v0: {exc}", flush=True)
    return []


def get_all_models():
    """获取所有模型及其加载状态"""
    try:
        result = {}
        for item in _get_models_v1():
            if isinstance(item, dict):
                mid = item.get("key", "")
                instances = item.get("loaded_instances") or []
                result[mid] = "loaded" if instances else "not-loaded"
        if result:
            return result
    except Exception as exc:
        print(f"[LMManager] v1模型列表失败，回退v0: {exc}", flush=True)

    data = _api_request("GET", "/api/v0/models", timeout=10)
    items = data.get("data", data) if isinstance(data, dict) else data
    result = {}
    for item in items:
        if isinstance(item, dict):
            mid = item.get("id", "")
            state = item.get("state", item.get("instance", {}).get("state", "unknown"))
            result[mid] = state
    return result


def get_model_state(model_id):
    """获取指定模型状态: loaded / not-loaded / unknown"""
    states = get_all_models()
    return states.get(model_id, "unknown")


def is_loaded(model_id):
    return get_model_state(model_id) == "loaded"


def _model_cfg_by_id(model_id):
    for cfg in MODELS.values():
        if cfg["id"] == model_id:
            return cfg
    return {}


def _build_load_payload(cfg):
    if not cfg:
        return None
    context_length = int(cfg.get("context_length") or 0)
    eval_batch_size = int(cfg.get("eval_batch_size") or 0)
    max_concurrent = int(cfg.get("max_concurrent") or 1)
    kv_cache = bool(cfg.get("kv_cache", True))
    kv_cache_gpu = bool(cfg.get("kv_cache_gpu", True))
    payload = {
        "model": cfg["id"],
        "context_length": context_length,
        "eval_batch_size": eval_batch_size,
        "parallel": max_concurrent,
        "flash_attention": kv_cache,
        "offload_kv_cache_to_gpu": kv_cache_gpu,
        "ttl": IDLE_UNLOAD_SECONDS,
        "echo_load_config": True,
    }
    if cfg.get("expert_count"):
        payload["num_experts"] = int(cfg.get("expert_count"))
    return payload


def _build_legacy_load_payload(cfg):
    if not cfg:
        return None
    context_length = int(cfg.get("context_length") or 0)
    gpu_offload = int(cfg.get("gpu_offload") or 0)
    cpu_threads = int(cfg.get("cpu_threads") or 0)
    eval_batch_size = int(cfg.get("eval_batch_size") or 0)
    max_concurrent = int(cfg.get("max_concurrent") or 1)
    kv_cache = bool(cfg.get("kv_cache", True))
    kv_cache_gpu = bool(cfg.get("kv_cache_gpu", True))
    return {
        "contextLength": context_length,
        "n_ctx": context_length,
        "gpuOffload": gpu_offload,
        "n_gpu_layers": gpu_offload,
        "cpuThreads": cpu_threads,
        "n_threads": cpu_threads,
        "evalBatchSize": eval_batch_size,
        "n_batch": eval_batch_size,
        "maxConcurrency": max_concurrent,
        "n_parallel": max_concurrent,
        "kvCache": kv_cache,
        "flashAttention": kv_cache,
        "offloadKVCacheToGpu": kv_cache_gpu,
        "offloadKqv": kv_cache_gpu,
    }


def _post_load(model_id, payload, timeout=10):
    try:
        return _api_request("POST", "/api/v1/models/load", data=payload, timeout=timeout)
    except Exception as exc:
        print(f"[LMManager] v1加载失败，尝试v0兼容接口: {exc}", flush=True)
        quoted = urllib.parse.quote(model_id, safe="")
        cfg = _model_cfg_by_id(model_id)
        return _api_request("POST", f"/api/v0/models/{quoted}/load", data=_build_legacy_load_payload(cfg), timeout=timeout)


def load_model(model_id, timeout=None, role=None):
    """加载模型，等待直到加载完成（状态API + 推理探测fallback）"""
    if timeout is None:
        timeout = LOAD_TIMEOUT
    cfg = MODELS.get(role or "", {}) or _model_cfg_by_id(model_id)
    payload = _build_load_payload(cfg)
    print(f"[LMManager] 加载模型: {model_id} role={cfg.get('role', role or 'unknown')} config={payload}", flush=True)
    t0 = time.time()
    try:
        resp = _post_load(model_id, payload, timeout=timeout)
        if isinstance(resp, dict):
            print(f"[LMManager] 加载响应: {json.dumps(resp, ensure_ascii=False)[:1000]}", flush=True)
    except Exception as exc:
        print(f"[LMManager] 带参数加载失败，改用最小v1加载: {exc}", flush=True)
        _api_request("POST", "/api/v1/models/load", data={"model": model_id, "echo_load_config": True}, timeout=timeout)
    # 轮询等待加载完成
    check_interval = 2
    last_probe_time = 0
    while time.time() - t0 < timeout:
        time.sleep(check_interval)
        state = get_model_state(model_id)
        elapsed = time.time() - t0
        if state == "loaded":
            print(f"[LMManager] 模型加载完成: {model_id} ({elapsed:.1f}s)", flush=True)
            return True
        # 每10秒输出一次进度，避免刷屏
        if int(elapsed) % 10 < check_interval:
            print(f"[LMManager] 等待加载 {model_id}: state={state} ({elapsed:.0f}s)", flush=True)
        # 30秒后开始用推理探测作为fallback（状态API可能不更新）
        if elapsed > 30 and elapsed - last_probe_time > 15:
            last_probe_time = elapsed
            if _probe_model_responsive(model_id):
                print(f"[LMManager] 模型加载完成(推理探测): {model_id} ({elapsed:.1f}s)", flush=True)
                return True
    # 最后一次探测
    if _probe_model_responsive(model_id):
        print(f"[LMManager] 模型加载完成(最终探测): {model_id} ({(time.time()-t0):.1f}s)", flush=True)
        return True
    raise TimeoutError(f"模型 {model_id} 加载超时 ({timeout}s)")


def ensure_role_loaded(role, unload_others=False):
    cfg = MODELS[role]
    if unload_others:
        for other_role, other_cfg in MODELS.items():
            if other_role != role and is_loaded(other_cfg["id"]):
                print(f"[LMManager] 为加载{role}先卸载{other_role}", flush=True)
                unload_model(other_cfg["id"])
    if not is_loaded(cfg["id"]):
        load_model(cfg["id"], role=role)
    activity_touch()
    return cfg["id"]


def unload_role(role):
    cfg = MODELS[role]
    if is_loaded(cfg["id"]):
        return unload_model(cfg["id"])
    return True


def unload_all_managed():
    ok = True
    for role_name, cfg in MODELS.items():
        try:
            if is_loaded(cfg["id"]):
                unload_model(cfg["id"])
        except Exception as exc:
            ok = False
            print(f"[LMManager] 卸载{role_name}失败: {exc}", flush=True)
    return ok


def _probe_model_responsive(model_id):
    """通过直接推理探测模型是否可响应（状态API可能不准确）"""
    try:
        from openai import OpenAI
        client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=API_KEY, timeout=20)
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "OK"}],
            max_tokens=4,
            temperature=0.0,
        )
        return bool(resp.choices[0].message.content)
    except Exception:
        return False


def unload_model(model_id, timeout=None):
    """卸载模型（LM Studio卸载是异步的，不轮询状态）"""
    if timeout is None:
        timeout = UNLOAD_TIMEOUT
    print(f"[LMManager] 卸载模型: {model_id}", flush=True)
    instance_ids = _get_loaded_instance_ids(model_id) or [model_id]
    last_error = None
    for instance_id in instance_ids:
        try:
            _api_request("POST", "/api/v1/models/unload", data={"instance_id": instance_id}, timeout=timeout)
            last_error = None
        except Exception as exc:
            last_error = exc
            print(f"[LMManager] v1卸载失败(instance={instance_id})，尝试v0: {exc}", flush=True)
            try:
                _api_request("POST", f"/api/v0/models/{urllib.parse.quote(instance_id, safe='')}/unload", timeout=10)
                last_error = None
            except Exception as exc2:
                last_error = exc2
    if last_error:
        raise last_error
    time.sleep(1)
    print(f"[LMManager] 卸载指令已发送: {model_id}", flush=True)
    return True


def _capture_initial_state():
    """捕捉初始状态（只执行一次），记录用户手动加载的模型"""
    global _initial_state_snapshot
    if _initial_state_snapshot:
        return
    _initial_state_snapshot = True
    states = get_all_models()
    print(f"[LMManager] 初始模型状态: {json.dumps(states, ensure_ascii=False)}", flush=True)


def activity_touch():
    """标记有活动，重置闲时卸载计时器"""
    global _last_activity_time, _unload_timer
    with _lock:
        _last_activity_time = time.time()
    if _unload_timer:
        _unload_timer.cancel()
        _unload_timer = None


def _schedule_idle_unload():
    """调度闲时卸载（延迟执行）"""
    global _unload_timer
    if _unload_timer:
        _unload_timer.cancel()
    _unload_timer = threading.Timer(IDLE_UNLOAD_SECONDS, _idle_unload_all)
    _unload_timer.daemon = True
    _unload_timer.start()
    print(f"[LMManager] 已调度闲时卸载 ({IDLE_UNLOAD_SECONDS}s后)", flush=True)


def schedule_idle_unload():
    _schedule_idle_unload()


def _idle_unload_all():
    """闲时卸载所有模型"""
    global _unload_timer
    with _lock:
        if time.time() - _last_activity_time < IDLE_UNLOAD_SECONDS - 1:
            _schedule_idle_unload()
            return
    print("[LMManager] 闲时触发，卸载全部模型...", flush=True)
    unload_all_managed()
    _unload_timer = None


class LMPipeline:
    """
    智能流水线管理器
    YOLO检测 → VLM视觉分析 → VLM卸载 → LLM加载 → LLM报告生成 → 调度闲时卸载
    """

    def __init__(self):
        self.llm_id = MODELS["llm"]["id"]
        self.vlm_id = MODELS["vlm"]["id"]
        self.reranker_id = MODELS["reranker"]["id"]
        self.llm_name = MODELS["llm"]["name"]
        self.vlm_name = MODELS["vlm"]["name"]
        self.reranker_name = MODELS["reranker"]["name"]

    # ── VLM 相关 ──
    def _ensure_vlm_loaded(self):
        """确保VLM已加载，如果LLM占用显存则先卸载LLM"""
        activity_touch()
        # VLM必须在LLM前面 — 如果LLM已加载，先卸载它腾出显存
        ensure_role_loaded("vlm", unload_others=True)
        return True

    def vlm_analyze(self, image_base64, detections_summary, image_shape):
        """
        VLM视觉分析：将YOLO检测结果+原始图片传给VLM
        VLM用视觉能力进一步思考分析，输出结构化观察
        无论YOLO有没有检出，都会传给VLM
        """
        activity_touch()
        self._ensure_vlm_loaded()
        prompt = _build_vlm_prompt(detections_summary, image_shape)

        print(f"[VLM] 开始视觉分析 (model={self.vlm_id})", flush=True)
        sys.stdout.flush()

        t0 = time.time()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        raw_out, thinking = self._chat_completion(
            self.vlm_id,
            messages,
            max_tokens=int(MODELS["vlm"].get("max_tokens", 4096)),
            temperature=0.3,
        )
        elapsed = time.time() - t0

        print(f"[VLM] 视觉分析完成 ({elapsed:.1f}s), output={len(raw_out)}chars", flush=True)
        sys.stdout.flush()

        return raw_out, thinking

    # ── LLM 相关 ──
    def _ensure_llm_loaded(self):
        """确保LLM已加载，如果VLM占用显存则先卸载VLM"""
        activity_touch()
        ensure_role_loaded("llm", unload_others=True)
        return True

    def llm_generate_report(self, prompt, system_prompt=None):
        """LLM生成报告（使用现有prompt，严禁改动）"""
        activity_touch()
        self._ensure_llm_loaded()

        print(f"[LLM] 开始生成报告 (model={self.llm_id})", flush=True)
        sys.stdout.flush()

        if system_prompt is None:
            system_prompt = "你是一位拥有30年临床经验的放射科主任医师。请严格按照用户指令中的格式要求撰写完整医学报告。直接输出报告内容。"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        t0 = time.time()
        raw_out, thinking = self._chat_completion(
            self.llm_id, messages,
            max_tokens=int(MODELS["llm"].get("max_tokens", 80000)),
            temperature=0.5,
            top_p=0.92,
            extra_body={"expert_count": int(MODELS["llm"].get("expert_count", 8))},
        )
        elapsed = time.time() - t0

        out_tokens = len(raw_out) // 2
        print(f"[LLM] 报告生成完成 ({elapsed:.1f}s, ~{out_tokens}tok)", flush=True)
        sys.stdout.flush()

        return raw_out, thinking

    # ── Reranker 相关 ──
    def _ensure_reranker_loaded(self):
        activity_touch()
        ensure_role_loaded("reranker", unload_others=False)
        return True

    def rerank(self, query, documents, top_k=6):
        """使用Reranker对检索结果重排序"""
        activity_touch()
        self._ensure_reranker_loaded()
        from openai import OpenAI
        client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=API_KEY, timeout=120)
        pairs = [[query, doc] for doc in documents]
        try:
            resp = client.post("/rerank", json={"model": self.reranker_id, "query": query, "documents": documents})
            scores = [r.get("relevance_score", 0) for r in resp.get("results", [])]
            ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
            return [{"text": doc, "rerank_score": score} for doc, score in ranked[:top_k]]
        except Exception as e:
            print(f"[Reranker] 重排序失败: {e}", flush=True)
            return [{"text": d, "rerank_score": 0} for d in documents[:top_k]]

    # ── 核心流水线 ──
    def run_full_pipeline(self, image_base64, detections, patient_info, image_shape):
        """
        完整流水线：
        1. VLM视觉分析（不管有无检测结果都传）
        2. 卸载VLM → 加载LLM
        3. LLM生成最终报告（结合VLM分析结果）
        4. 调度闲时卸载
        """
        activity_touch()
        _capture_initial_state()

        # Step 1: 构建检测摘要
        det_summary = _build_detection_summary(detections, image_shape, patient_info)

        # Step 2: VLM视觉分析
        vlm_analysis = ""
        vlm_thinking = ""
        try:
            vlm_analysis, vlm_thinking = self.vlm_analyze(image_base64, det_summary, image_shape)
        except Exception as e:
            print(f"[Pipeline] VLM分析失败，跳过: {e}", flush=True)
            sys.stdout.flush()
            vlm_analysis = "（VLM视觉分析未完成，以下报告仅基于YOLO检测结果）"

        # Step 3: 卸载VLM → 加载LLM
        try:
            if is_loaded(self.vlm_id):
                unload_model(self.vlm_id)
        except Exception as e:
            print(f"[Pipeline] VLM卸载失败(非致命): {e}", flush=True)

        # Step 4: 构建融合了VLM分析的LLM prompt
        full_prompt, sorted_dets, rag_docs = _build_llm_prompt_with_vlm(
            detections, patient_info, image_shape, vlm_analysis
        )

        try:
            # Step 5: LLM生成报告
            llm_report, llm_thinking = self.llm_generate_report(full_prompt)
            return {
                "report": llm_report,
                "vlm_analysis": vlm_analysis,
                "vlm_thinking": vlm_thinking,
                "llm_thinking": llm_thinking,
                "sorted_dets": sorted_dets,
                "rag_docs": rag_docs,
            }
        finally:
            schedule_idle_unload()

    # ── 内部方法 ──
    def _chat_completion(self, model_id, messages, max_tokens=4096, temperature=0.5, top_p=0.92, extra_body=None):
        from openai import OpenAI
        client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=API_KEY, timeout=REQUEST_TIMEOUT)
        kwargs = dict(model=model_id, messages=messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
        if extra_body:
            kwargs["extra_body"] = extra_body
        resp = client.chat.completions.create(**kwargs)
        raw = resp.choices[0].message.content or ""
        thinking = ""
        tp = raw.find(" response")
        if tp > 0:
            thinking = raw[:tp].strip()
            raw = raw[tp:].strip()
        if raw.lower().startswith("response"):
            raw = raw[8:].strip()
        return raw, thinking

    def unload_idle_later(self):
        schedule_idle_unload()


# ============ Prompt 构建 ============


def _format_gate_info(patient_info):
    gate = patient_info.get("gate_info") if isinstance(patient_info, dict) else None
    if not gate:
        return ""
    if not gate.get("available", False):
        reason = gate.get("error") or gate.get("decision") or "未提供"
        return f"二分类门控：不可用或推理失败；说明：{reason}"
    try:
        abnormal_prob = float(gate.get("abnormal_prob", 0.0))
        normal_prob = float(gate.get("normal_prob", 0.0))
        threshold = float(gate.get("threshold", 0.45))
        top_conf = float(gate.get("top_confidence", 0.0))
    except Exception:
        abnormal_prob = normal_prob = top_conf = 0.0
        threshold = 0.45
    return (
        "二分类门控："
        f"abnormal概率={abnormal_prob:.3f}，"
        f"normal概率={normal_prob:.3f}，"
        f"阈值={threshold:.2f}，"
        f"Top1={gate.get('top_label', 'unknown')}({top_conf:.3f})，"
        f"结论={gate.get('decision', '未提供')}"
    )


def _build_detection_summary(detections, image_shape, patient_info=None):
    """构建YOLO检测摘要（传给VLM）"""
    img_w, img_h = image_shape[:2] if image_shape else (0, 0)
    gate_line = _format_gate_info(patient_info)
    if not detections:
        prefix = f"{gate_line}\n" if gate_line else ""
        return prefix + f"YOLO检测结果：未检出任何异常（0处病灶）。图像分辨率：{img_w}×{img_h}像素。请基于视觉分析判断这张胸片是否确实正常。"
    lines = [f"YOLO检测结果：共检出{len(detections)}处异常。图像分辨率：{img_w}×{img_h}像素。"]
    if gate_line:
        lines.insert(0, gate_line)
    for i, d in enumerate(sorted(detections, key=lambda x: x.get("confidence", 0), reverse=True)):
        cn = d.get("class_cn", "未知")
        en = d.get("class", "")
        cf = d.get("confidence", 0)
        bb = d.get("bbox", [0, 0, 0, 0])
        lines.append(f"  {i+1}. {cn}({en}) 置信度{cf*100:.1f}% 位置({bb[0]},{bb[1]})→({bb[2]},{bb[3]})")
    return "\n".join(lines)


def _build_vlm_prompt(detections_summary, image_shape):
    """为VLM编写详细提示词（视觉分析用）"""
    return f"""你是一位拥有20年临床经验的放射科医师，正在审阅一张胸部X线正位片。请基于你的视觉能力，仔细分析这张胸片的影像表现。

[你的任务]
1. 先用肉眼整体观察这张胸片，评估图像质量（曝光、体位、吸气程度、伪影等）
2. 逐一检查以下区域，描述你看到的任何异常（即使YOLO没有检出）：
   - 肺野（左右上中下肺野的透亮度、纹理、结节、浸润、实变）
   - 肺门（大小、密度、形态）
   - 心脏与纵隔（心影大小、纵隔宽度、主动脉轮廓）
   - 胸膜与胸壁（胸膜增厚、胸腔积液、气胸线）
   - 骨骼（肋骨、锁骨、胸椎、肩胛骨）
   - 膈肌与肋膈角（位置、形态、是否锐利）
   - 软组织与上腹部
3. 对照下方YOLO检测结果，用你的视觉判断验证每个检出是否可靠：
   - 如果YOLO检出的位置确实可见异常 → 描述其形态、边缘、密度、大小等细节
   - 如果YOLO检出的位置看起来正常 → 说明"此处视觉未见明显异常，可能为假阳性"
   - 如果YOLO未检出但你看到了异常 → 详细描述位置和特征

[YOLO检测参考]
{detections_summary}

[输出格式要求]
请按以下结构用中文输出你的视觉分析（不要编造不存在的发现）：

## 图像质量评估
- 总体评价：（一句话）
- 具体问题：（如有曝光不足、体位不正、伪影等，请列出）

## 分区视觉观察
### 肺野
- 描述各肺野所见

### 肺门
- 描述所见

### 心脏与纵隔
- 描述所见

### 胸膜与胸壁
- 描述所见

### 骨骼
- 描述所见

### 膈肌与肋膈角
- 描述所见

## YOLO检出验证
- 对每个YOLO检出，标注：✅确认 / ⚠️存疑 / ❌可能假阳性，并给出视觉依据

## 额外发现
- 列出YOLO未检出但你视觉观察到的任何异常（如有）

## 综合印象
- 用2-3句话总结你对这张胸片的总体判断

[重要约束]
- 严禁编造不存在的影像表现
- 如果某区域确实未见异常，直接写"未见明显异常"
- 不要给出最终诊断或治疗建议（那是后面LLM的任务）
- 你的角色是"视觉观察者"，不是"诊断者\""""


def _build_llm_prompt_with_vlm(detections, patient_info, image_shape, vlm_analysis):
    """
    构建融合了VLM分析的LLM prompt
    ⚠️ 严禁修改此函数中LLM prompt的核心部分
    """
    from datetime import datetime

    img_w, img_h = image_shape[:2] if image_shape else (0, 0)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sorted_dets = sorted(detections, key=lambda x: x.get("confidence", 0), reverse=True)

    # RAG检索
    rag_docs = _do_rag_retrieval_from_detections(sorted_dets)

    # 检测数据表格
    data_lines = [
        f"## 影像原始数据",
        f"- 图像分辨率: {img_w}×{img_h}像素",
        f"- 检测模型: YOLO11L胸部X线十四分类检测模型",
        f"- 检出异常总数: {len(sorted_dets)}处",
    ]
    gate_line = _format_gate_info(patient_info)
    if gate_line:
        data_lines.append(f"- {gate_line}")
    if sorted_dets:
        data_lines.append("\n| 序号 | 中文名称 | 英文名称 | 置信度 | 严重程度 | 位置 | 像素面积(px²) | bbox |")
        data_lines.append("|------|----------|----------|--------|----------|------|---------------|------|")
        for i, d in enumerate(sorted_dets):
            cn = d.get("class_cn", "未知")
            en = d.get("class", "未知")
            cf = d.get("confidence", 0)
            bb = d.get("bbox", [0, 0, 0, 0])
            pa = (bb[2] - bb[0]) * (bb[3] - bb[1])
            loc = _desc_location_static(bb[0], bb[1], bb[2], bb[3], img_w, img_h)
            sev = _assess_severity_static(cf, bb, img_w, img_h)
            data_lines.append(
                f"| {i+1} | {cn} | {en} | {cf*100:.1f}% | {sev} | {loc} | {int(pa)} | ({bb[0]},{bb[1]},{bb[2]},{bb[3]}) |"
            )

    # 知识库参考
    _LLM_DISEASE_KB = {
        "肺结节/肿块": {"imaging_terms": "圆形/类圆形密度增高影", "clinical_significance": "需结合大小/边缘/密度评估恶性风险",
                   "common_causes": ["良性肉芽肿", "原发性肺癌", "转移瘤"], "differential_diagnoses": [
                {"condition": "良性肉芽肿", "key": "钙化、边缘光滑"},
                {"condition": "原发性肺癌", "key": "分叶、毛刺、胸膜凹陷"}]},
        "胸腔积液": {"imaging_terms": "肋膈角变钝/消失，液性密度影", "clinical_significance": "可为心衰、感染或肿瘤所致",
                  "common_causes": ["心力衰竭", "感染", "恶性肿瘤"],
                  "differential_diagnoses": [{"condition": "心衰", "key": "双侧、伴心影增大"},
                                               {"condition": "结核性胸膜炎", "key": "单侧、青年"}]},
    }

    for i, d in enumerate(sorted_dets[:3]):
        cn = d.get("class_cn", "")
        kb = _LLM_DISEASE_KB.get(cn, {})
        if kb:
            lines = [
                f"**{cn}**: {kb.get('imaging_terms', '')} | {kb.get('clinical_significance', '')} | 病因: {'; '.join(kb.get('common_causes', [])[:2])}"]
            ddx = kb.get("differential_diagnoses", [])
            if ddx:
                lines.append(f"  鉴别: {'; '.join(dd['condition'] for dd in ddx[:2])}")
            data_lines.append("\n".join(lines))

    data_section = "\n".join(data_lines)

    # RAG文本
    rag_ctx = "（未检索到相关文献）"
    if rag_docs:
        rag_ctx = "### 检索文献\n\n"
        for i, d in enumerate(rag_docs[:6]):
            rs = d.get("rerank_score", d.get("hybrid_score", d.get("score", 0)))
            rag_ctx += f"{i+1}. [得分={rs:.3f}] {d['text'][:300]}\n\n"

    # VLM分析章节
    vlm_section = vlm_analysis if vlm_analysis else "（VLM视觉分析未完成）"

    # ⚠️ 以下prompt严禁修改（除非与用户确认）
    prompt = f"""你是一位拥有30年临床经验的放射科主任医师。请基于以下YOLO检测数据、VLM视觉分析结果和RAG知识库内容，撰写完整的胸部X线医学影像报告。最大限度生成报告，充分发挥你的所有能力

[核心原则]
1. 全部中文撰写，严格基于下方检测数据、患者临床信息和检索到的医学知识库内容，严禁编造不存在的信息
2. 阴性结果也必须详细描述，不得留空章节
3. 使用正式、客观、专业的医学语言风格，符合放射科临床报告规范
4. 直接输出完整报告，严禁输出"好的"、"以下是报告"等无关开场白
5. 本模型覆盖14类胸部病变：主动脉增宽、肺不张、钙化、心脏增大、肺实变、间质性肺病、浸润、肺阴影、结节/肿块、其他病变、胸腔积液、胸膜增厚、气胸、肺纤维化
6. 各章节内容可根据实际情况自由发挥，保证专业准确、符合医学逻辑即可，无需严格遵循固定条数限制，回答不得偏离胸部影像诊断主题

[患者信息]
姓名: {patient_info.get('name', '患者')} | 年龄: {patient_info.get('age', '')}岁 | 性别: {patient_info.get('gender', '')}
症状: {patient_info.get('symptoms', '')} | 持续: {patient_info.get('symptom_duration', '')} | 病史: {patient_info.get('medical_history', '')}

[VLM视觉分析结果]
{vlm_section}

{data_section}

[输出格式 — 严格按以下九章结构输出标准医学Markdown报告]
# 医学影像AI辅助分析报告
**报告时间：** {now_str} | **图像分辨率：** {img_w}×{img_h}像素
## 一、基础检查信息
患者基本信息：姓名：{patient_info.get('name', '患者')}，年龄：{patient_info.get('age', '未提供')}，性别：{patient_info.get('gender', '未提供')}
临床信息：主诉：{patient_info.get('symptoms', '未提供')}，症状持续时间：{patient_info.get('symptom_duration', '未提供')}，既往病史：{patient_info.get('medical_history', '未提供')}
检测信息：共检出异常{len(sorted_dets)}处，具体病灶位置与范围见下表：

| 序号 | 病变类型 | 置信度 | 位置(左上→右下) | 像素面积(px²) | 坐标(x1,y1,x2,y2) |
|------|----------|--------|-----------------|---------------|-------------------|
""" + "\n".join(
        [f"| {i+1} | {d.get('class_cn', '未知')} | {d.get('confidence', 0)*100:.1f}% | ({d.get('bbox', [0, 0, 0, 0])[0]},{d.get('bbox', [0, 0, 0, 0])[1]})→({d.get('bbox', [0, 0, 0, 0])[2]},{d.get('bbox', [0, 0, 0, 0])[3]}) | {int((d.get('bbox', [0, 0, 0, 0])[2]-d.get('bbox', [0, 0, 0, 0])[0])*(d.get('bbox', [0, 0, 0, 0])[3]-d.get('bbox', [0, 0, 0, 0])[1]))} | ({d.get('bbox', [0, 0, 0, 0])[0]},{d.get('bbox', [0, 0, 0, 0])[1]},{d.get('bbox', [0, 0, 0, 0])[2]},{d.get('bbox', [0, 0, 0, 0])[3]}) |"
         for i, d in enumerate(sorted_dets)
    ]) + f"""

## 二、影像学表现
先撰写总体影像概述，如检出异常，可从病变位置、形态、大小、密度、边界、周围组织改变等维度逐项描述；如未检出明显异常，可从肺部气道、心脏纵隔、胸膜胸壁、骨骼软组织等方向进行描述，也可根据实际影像表现增加其他相关内容，无需局限于上述方向
## 三、诊断结论
按严重程度优先级分点列出所有诊断，每条诊断需包含病变特征、位置、程度等关键信息，无需限制条数；如未检出异常，写明「本次胸部X线检查未见明显活动性病变」
## 四、鉴别诊断
针对每一项异常发现，按以下模板逐一编写：

**异常发现N: [病变名称]**
- **需要鉴别的疾病及可能性:**
  - [疾病A]（可能性：高/中/低）—— 支持点：... | 不支持点：...
  - [疾病B]（可能性：高/中/低）—— 支持点：... | 不支持点：...
- **鉴别要点小结:** [1-2句话总结关键鉴别要点]
## 五、临床关联分析
按以下维度逐项分析：

**症状-影像关联度:**
- [分析患者主诉与影像发现的匹配程度，说明哪些症状可用本次影像发现解释，哪些可能另有原因]

**危险因素与病因分析:**
- [结合年龄、性别、既往病史，分析本次影像发现可能的病因和危险因素]

**临床严重度评估:**
- [根据病变范围、类型、患者整体情况，评估当前病情的紧急程度和严重度]

**预后与随访建议:**
- [基于影像和临床信息，给出预后判断和随访周期建议]
## 六、诊疗建议
根据诊断结果和临床信息，给出专业、合理、可执行的诊疗建议，可包含紧急处理、进一步检查、随访、生活方式指导等方向，无需限制条数和分类
## 七、检查局限性说明
客观说明胸部X线检查的相关局限性，内容需专业准确，符合医学常识，无需限制条数
## 八、参考文献
{rag_ctx}
## 九、报告说明与免责声明
1. 本报告为AI辅助生成，仅供临床医师参考，不能替代专业医师的最终诊断
2. 报告结论仅对本次送检影像负责，如与临床不符，请结合其他检查综合判断

[输出完毕]"""

    return prompt, sorted_dets, rag_docs


# ============ 静态辅助函数（从app_streamlit.py移植） ============


def _desc_location_static(x1, y1, x2, y2, img_w, img_h):
    if img_w == 0 or img_h == 0:
        return "未知"
    cx = ((x1 + x2) / 2) / img_w
    cy = ((y1 + y2) / 2) / img_h
    if cx < 0.4 and cy < 0.4: return "左上肺野"
    if cx > 0.6 and cy < 0.4: return "右上肺野"
    if cx < 0.4 and cy > 0.6: return "左下肺野"
    if cx > 0.6 and cy > 0.6: return "右下肺野"
    if cx < 0.4: return "左中肺野"
    if cx > 0.6: return "右中肺野"
    if cy < 0.4: return "上中肺野"
    if cy > 0.6: return "下中肺野"
    return "中央肺野"


def _assess_severity_static(confidence, bbox, img_w, img_h):
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]) if len(bbox) >= 4 else 0
    img_area = img_w * img_h if img_w and img_h else 1
    ratio = area / img_area
    if confidence > 0.8 and ratio > 0.15: return "重度"
    if confidence > 0.7 or ratio > 0.08: return "中度"
    if confidence > 0.5: return "轻度"
    return "轻微"


def _do_rag_retrieval_from_detections(sorted_dets):
    """RAG知识检索（从检测结果中提取关键词检索）"""
    try:
        import numpy as np
        import faiss
        _PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

        kb_dir = _PROJECT_ROOT / "knowledge" / "faiss_index_v17b"
        if not kb_dir.exists():
            kb_dir = _PROJECT_ROOT / "knowledge" / "faiss_index_v17"
        index_path = kb_dir / "index.faiss"
        meta_path = kb_dir / "chunks.json"

        if not index_path.exists():
            print("[RAG] FAISS索引不存在，跳过检索", flush=True)
            return []

        index = faiss.read_index(str(index_path))
        with open(str(meta_path), "r", encoding="utf-8") as f:
            import json as _j
            chunks_meta = _j.load(f)

        queries = []
        for d in sorted_dets[:5]:
            cn = d.get("class_cn", "")
            en = d.get("class", "")
            if cn: queries.append(cn)
            if en and en != cn: queries.append(en)

        if not queries:
            queries = ["胸部X线 影像表现"]

        all_docs = []
        for q in queries[:8]:
            try:
                from openai import OpenAI
                ensure_role_loaded("embedding", unload_others=False)
                client = OpenAI(base_url=f"{BASE_URL}/v1", api_key=API_KEY, timeout=30)
                emb_resp = client.embeddings.create(
                    model="text-embedding-qwen3-embedding-8b", input=[q]
                )
                q_vec = np.array(emb_resp.data[0].embedding, dtype=np.float32).reshape(1, -1)
                D, I = index.search(q_vec, 3)
                for j, idx in enumerate(I[0]):
                    if 0 <= idx < len(chunks_meta):
                        all_docs.append({"text": str(chunks_meta[idx])[:600], "score": float(D[0][j])})
            except Exception as e:
                print(f"[RAG] 查询'{q}'失败: {e}", flush=True)

        seen = set()
        unique = []
        for d in sorted(all_docs, key=lambda x: x["score"], reverse=True):
            h = d["text"][:80]
            if h not in seen:
                seen.add(h)
                unique.append(d)
        return unique[:6]
    except Exception as e:
        print(f"[RAG] 检索异常: {e}", flush=True)
        return []
