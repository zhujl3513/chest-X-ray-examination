# Knowledge Base Organization 知识库结构
# Updated: 2026-05-22 by pipeline test

## 主RAG索引（AI报告生成实际使用）
📁 unified_pneumonia_rag_v2_20260522_0026/
  - manifest.json → 2517篇肺炎相关医学文献
  - index.faiss → FAISS向量索引(768维, BGE embeddings)
  - index.pkl → 文档元数据+文本内容
  - rag_corpus.jsonl → 原始语料

## 论文文献（PDF原文，部分已入RAG）
📁 论文/ → 70+篇ArXiv胸部影像/肺炎检测论文PDF
📁 papers_200/ → 最新论文补充（2025-2026年）

## 知识库构建工具/记录
- generate_pneumonia_qa.ps1 → 知识库生成脚本
- download_arxiv_1000.ps1 → 论文下载脚本
- papers_list_*.md → 论文清单

## Qwen LoRA微调输出（医学报告生成微调）
📁 qwen_lora_output/
  - final/ → 最终adapter权重
  - checkpoint-730/740/750 → 中间checkpoints

## MedGemma微调记录
📁 medgemma_report_lora_smoke_gpu1_16g_r5/ → 训练指标+配置

## SFT/QA数据集
- nv_reason_cxr_large.jsonl / nv_reason_cxr_lora_dataset_nlmcxr_400.jsonl
- pneumonia_chinese_report_kb_20260502/sft_pneumonia_scope_report_zh.jsonl
- pneumonia_literature_kb_*\/sft_seed_qa.jsonl