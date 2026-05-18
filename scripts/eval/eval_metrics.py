import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from nltk.translate.bleu_score import sentence_bleu
from rouge_chinese import Rouge
import jieba

def main():
    base_model_path = r"E:\Qwen3.5-2B"
    lora_path = r"E:\biyesheji\knowledge\qwen35_2b_lora_output\final"
    test_file = r"E:\biyesheji\knowledge\medical_sft_data.jsonl"
    
    print("加载模型中...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    
    # 1. 先测试 Base 模型 (微调前)
    print("\n--- 正在测试 Base 模型 (微调前) ---")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path, device_map=device, torch_dtype=dtype
    )
    base_model.eval()

    # 取前 5 条测试数据
    test_data = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 5: break
            test_data.append(json.loads(line))

    results = []
    rouge = Rouge()

    for item in test_data:
        prompt = f"<|im_start|>user\n{item['instruction']}\n{item['input']}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(prompt, return_tensors="pt").to(base_model.device)
        
        with torch.no_grad():
            out_ids = base_model.generate(**inputs, max_new_tokens=100, do_sample=False)
        base_ans = tokenizer.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        results.append({
            "instruction": item['instruction'],
            "reference": item['output'],
            "base_ans": base_ans
        })

    # 释放显存加载 LoRA
    del base_model
    torch.cuda.empty_cache()

    # 2. 测试 LoRA 模型 (微调后)
    print("\n--- 正在测试 LoRA 模型 (微调后) ---")
    base_model_for_lora = AutoModelForCausalLM.from_pretrained(
        base_model_path, device_map=device, torch_dtype=dtype
    )
    lora_model = PeftModel.from_pretrained(base_model_for_lora, lora_path)
    lora_model.eval()

    for i, item in enumerate(test_data):
        prompt = f"<|im_start|>user\n{item['instruction']}\n{item['input']}<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(prompt, return_tensors="pt").to(lora_model.device)
        
        with torch.no_grad():
            out_ids = lora_model.generate(**inputs, max_new_tokens=100, do_sample=False)
        lora_ans = tokenizer.decode(out_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        results[i]["lora_ans"] = lora_ans

    print("\n================== 评估结果 (BLEU & ROUGE) ==================")
    for idx, res in enumerate(results):
        print(f"\n【测试题 {idx+1}】: {res['instruction']}")
        print(f"标准答案 (Reference): {res['reference'][:50]}...")
        print(f"微调前 (Base)      : {res['base_ans'][:50]}...")
        print(f"微调后 (LoRA)      : {res['lora_ans'][:50]}...")
        
        # 计算指标
        ref_tokens = list(jieba.cut(res['reference']))
        base_tokens = list(jieba.cut(res['base_ans']))
        lora_tokens = list(jieba.cut(res['lora_ans']))
        
        # 为了防止空字符串导致 rouge 报错
        b_ans = res['base_ans'] if res['base_ans'].strip() else "无"
        l_ans = res['lora_ans'] if res['lora_ans'].strip() else "无"
        r_ans = res['reference'] if res['reference'].strip() else "无"
        
        base_rouge = rouge.get_scores(" ".join(list(b_ans)), " ".join(list(r_ans)))[0]
        lora_rouge = rouge.get_scores(" ".join(list(l_ans)), " ".join(list(r_ans)))[0]
        
        print(f"  -> 微调前 ROUGE-L-f: {base_rouge['rouge-l']['f']:.4f}")
        print(f"  -> 微调后 ROUGE-L-f: {lora_rouge['rouge-l']['f']:.4f}")

    print("\n============================================================")
    print("LLM-as-a-Judge 评估素材 (你可以复制以下内容去问 GPT-4 / Kimi):")
    print("============================================================")
    
    for idx, res in enumerate(results[:2]): # 挑前2题生成 Prompt
        print(f"【题目 {idx+1}】")
        print(f"用户提问：{res['instruction']}")
        print(f"模型 A（微调前）回答：{res['base_ans']}")
        print(f"模型 B（微调后）回答：{res['lora_ans']}")
        print("请作为医疗专家裁判，评价模型 A 和模型 B 哪个回答得更好、更专业、更符合医疗规范，并给出理由。\n")

if __name__ == "__main__":
    main()
