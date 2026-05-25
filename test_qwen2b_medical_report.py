"""
独立测试脚本: Qwen3.5-2B 医学报告生成能力评估
- 加载 E:\Qwen3.5-2B 到 GPU0
- 用2个典型胸片描述生成报告, 对比优秀医学报告标准
- 运行2轮测试, 评估稳定性
- 仅使用项目 venv, 不依赖 Streamlit 或其他模块
"""
import torch, os, time, gc, json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = r"E:\Qwen3.5-2B"
REF_DIR = Path(r"E:\biyesheji\docs\misc")
ROUNDS = 2

CHEST_CASE_1 = """患者男性68岁, 正位胸片(PA):
双肺弥漫性斑片状浸润影, 中下肺野为著;
部分区域呈磨玻璃样改变(ground-glass opacity);
心影大小正常, 纵隔无明显移位;
颈部可见气管插管, 右侧锁骨下静脉置管;
患者已入住ICU, 血氧饱和度88%, 发热39.2度5天。"""

CHEST_CASE_2 = """患儿8个月大男婴, 正位胸片(PA):
双肺对称性毛玻璃样密度增高影, 从肺门向周围延伸;
肺纹理被掩盖, 肺野透亮度普遍下降;
心影相对较小, 胸廓呈桶状;
右侧锁骨下可见鼻胃管影;
患儿有喘息、三凹征, 发热2天, 鼻咽拭子RSV抗原待查。"""


def load_report(filepath: Path) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def build_prompt(case_desc: str) -> str:
    return (
        "你是一位资深放射科医生。请根据以下胸部X光片描述, 撰写一份结构完整的医学影像报告。\n\n"
        "报告必须包含以下栏目:\n"
        "1. 🔍 主要异常发现\n"
        "2. 🩺 鉴别诊断(至少列出3个, 按可能性排序)\n"
        "3. ⚠️ 临床警示\n"
        "4. ✅ 建议下一步处理\n"
        "5. 📌 总结\n\n"
        "请用中文, 专业但清晰, 每条要点分行列出。\n\n"
        f"胸片描述:\n{case_desc}\n\n"
        "报告:"
    )


def load_model():
    print(f"[加载模型] {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    )
    model.eval()
    vram_used = torch.cuda.memory_allocated(0) // (1024**2)
    total = torch.cuda.get_device_properties(0).total_memory // (1024**3)
    print(f"[GPU] VRAM使用: {vram_used}MB / {total}GB")
    return model, tokenizer


def generate_report(model, tokenizer, case_desc: str, round_idx: int) -> str:
    prompt = build_prompt(case_desc)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    n_tokens = inputs.input_ids.shape[1]
    print(f"  prompt长度: {n_tokens} tokens")

    t0 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1200,
            temperature=0.15,
            top_p=0.85,
            do_sample=True,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.time() - t0
    generated = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    gen_tokens = outputs.shape[1] - n_tokens
    print(f"  生成: {gen_tokens} tokens, 耗时: {elapsed:.1f}s, 速度: {gen_tokens/elapsed:.1f} tok/s")
    return generated.strip()


def check_quality(report: str, case_label: str) -> dict:
    sections = {
        "异常发现": any(kw in report for kw in ["异常", "发现", "表现", "可见", "显示"]),
        "鉴别诊断": any(kw in report for kw in ["诊断", "鉴别", "可能", "考虑"]),
        "临床警示": any(kw in report for kw in ["注意", "警示", "重症", "风险", "紧急"]),
        "处理建议": any(kw in report for kw in ["建议", "处理", "检查", "治疗", "下一步"]),
        "总结": any(kw in report for kw in ["总结", "综上所述", "综上", "重要"]),
    }
    has_enough_chars = len(report) >= 400
    return {
        "case": case_label,
        "length": len(report),
        "length_ok": has_enough_chars,
        "sections_found": {k: v for k, v in sections.items() if v},
        "missing_sections": [k for k, v in sections.items() if not v],
        "coverage": sum(sections.values()) / len(sections),
    }


def main():
    print("=" * 70)
    print(" Qwen3.5-2B 医学报告生成能力独立测试")
    print("=" * 70)

    ref1 = load_report(REF_DIR / "优秀医疗报告1.txt")
    ref2 = load_report(REF_DIR / "优秀医疗报告2.txt")
    print(f"[参考标准] 报告1: {len(ref1)}字 | 报告2: {len(ref2)}字")

    model, tokenizer = load_model()
    all_results = []

    for rnd in range(1, ROUNDS + 1):
        print(f"\n{'─'*60}")
        print(f" 第 {rnd}/{ROUNDS} 轮测试")
        print(f"{'─'*60}")

        for case_idx, (case_desc, case_name) in enumerate([
            (CHEST_CASE_1, "病例1: 成人重症肺炎"),
            (CHEST_CASE_2, "病例2: 婴儿毛细支气管炎"),
        ], 1):
            print(f"\n--- {case_name} ---")
            report = generate_report(model, tokenizer, case_desc, rnd)
            quality = check_quality(report, f"R{rnd}_{case_name}")

            all_results.append(quality)

            print(f"\n[质量检查] 长度: {quality['length']}字 {'✓' if quality['length_ok'] else '✗(不足)'}")
            print(f"  覆盖栏目: {list(quality['sections_found'].keys())}")
            if quality['missing_sections']:
                print(f"  缺失栏目: {quality['missing_sections']}")
            print(f"  栏目覆盖率: {quality['coverage']*100:.0f}%")

            print(f"\n[生成的报告]:")
            print("─" * 40)
            print(report[:2000])
            if len(report) > 2000:
                print(f"\n... (截断, 共 {len(report)} 字)")
            print("─" * 40)

        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f" 综合评估 (共 {len(all_results)} 次生成)")
    avg_len = sum(r['length'] for r in all_results) / len(all_results)
    avg_cov = sum(r['coverage'] for r in all_results) / len(all_results)
    all_ok = all(r['length_ok'] for r in all_results)
    print(f"  平均长度: {avg_len:.0f}字")
    print(f"  平均栏目覆盖率: {avg_cov*100:.0f}%")
    print(f"  全部长度达标: {'✓' if all_ok else '✗'}")

    qualified = sum(1 for r in all_results if r['coverage'] >= 0.6 and r['length_ok'])
    print(f"  合格生成数(覆盖率>=60%且长度达标): {qualified}/{len(all_results)}")

    print(f"\n[参考标准对比]")
    print(f"  优秀报告1(成人): {len(ref1)}字, 结构: 异常发现|诊断|警示|建议|总结")
    print(f"  优秀报告2(婴儿): {len(ref2)}字, 结构: 异常发现|诊断|警示|建议|总结")

    print(f"\n{'='*60}")
    if qualified >= len(all_results) * 0.75:
        print(" ✓ 模型质量达标, 可用于医学报告生成")
    else:
        print(" ✗ 模型质量不达标, 建议评估其他模型")
    print(f"{'='*60}")

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print("[完成] 模型已释放")


if __name__ == "__main__":
    main()