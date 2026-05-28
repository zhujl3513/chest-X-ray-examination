from __future__ import annotations

import re
from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "处理结果_毕业设计论文最终_语句逻辑优化版.docx"
OUTPUT = ROOT / "open降重论文.docx"


SKIP_PREFIXES = (
    "图", "表", "参考文献", "附录", "致谢", "目录", "摘要", "Abstract", "Keywords", "关键词",
)


def should_skip(text: str) -> bool:
    s = text.strip()
    if not s:
        return True
    if len(s) <= 8:
        return True
    if any(s.startswith(p) for p in SKIP_PREFIXES):
        return True
    if re.fullmatch(r"[\d\.\s]+", s):
        return True
    if re.match(r"^\[\d+\]", s):
        return True
    if re.match(r"^\d+(\.\d+)*\s+", s) and len(s) < 35:
        return True
    if "http://" in s or "https://" in s:
        return True
    return False


PHRASE_REPLACEMENTS = [
    ("本文旨在", "本研究主要希望"),
    ("本文以", "本研究以"),
    ("本文构建了", "本研究构建了"),
    ("本文设计并实现了", "本研究设计并实现了"),
    ("本文提出了", "本研究提出了"),
    ("本文采用", "本研究采用"),
    ("本文工作", "本项工作"),
    ("综上所述", "综合来看"),
    ("需要说明的是", "需要特别指出的是"),
    ("由此可见", "从结果来看"),
    ("显著提升", "取得了较为明显的提升"),
    ("大幅提升", "在一定程度上提升"),
    ("有效解决", "在一定程度上缓解"),
    ("完全解决", "进一步缓解"),
    ("确保", "尽量保证"),
    ("实现了反编造", "降低了生成幻觉风险"),
    ("反编造机制", "幻觉约束机制"),
    ("智能诊断", "辅助分析"),
    ("诊断系统", "辅助诊断原型系统"),
    ("临床诊断", "临床辅助分析"),
    ("为临床提供", "可为临床辅助筛查提供"),
    ("多模态协同", "多源信息协同"),
    ("视觉感知", "影像感知"),
    ("临床认知", "报告解释"),
    ("结构化推理", "结构化分析"),
    ("深度CoT推理", "分步骤结构化分析"),
    ("思维链推理", "证据链式分析"),
    ("具备高可解释性", "具有一定可解释性"),
    ("端到端技术方案", "端到端原型方案"),
    ("医学报告分析", "医学报告生成与解释"),
    ("肺炎病灶", "胸部异常病变"),
    ("14类肺炎", "14类胸部X线异常"),
    ("17319篇医学文献", "8723篇医学影像相关PDF文献"),
    ("包含17319篇文献", "以8723篇本地PDF文献为语料基础"),
    ("BGE向量嵌入", "Qwen3-Embedding向量化"),
    ("BGE向量", "Qwen3-Embedding向量"),
    ("Qwen3.5-4B", "Qwen系列大语言模型"),
    ("OpenAlex医学文献", "本地医学影像PDF文献"),
]


SENTENCE_REPLACEMENTS = [
    (
        "系统集成了包含17319篇医学文献的专属知识库，采用BGE向量嵌入与FAISS索引",
        "系统以8723篇本地医学影像相关PDF文献作为知识库语料基础，采用Qwen3-Embedding向量化与FAISS索引",
    ),
    (
        "建设包含17319篇文献的医学知识库",
        "基于8723篇本地医学影像相关PDF文献设计RAG知识库构建流程",
    ),
    (
        "输出严格遵循临床规范",
        "输出尽量参考医学影像报告的常见结构",
    ),
    (
        "不能直接等同于最终泛化性能",
        "不宜直接等同于最终泛化性能",
    ),
]


def polish_text(text: str) -> str:
    if should_skip(text):
        return text
    original = text
    for old, new in SENTENCE_REPLACEMENTS:
        text = text.replace(old, new)
    for old, new in PHRASE_REPLACEMENTS:
        text = text.replace(old, new)

    text = re.sub(r"本文(认为|发现|观察到)", r"本研究\1", text)
    text = re.sub(r"(首先|其次|最后)，", lambda m: {"首先，": "第一，", "其次，": "第二，", "最后，": "最后，"}.get(m.group(0), m.group(0)), text)
    text = re.sub(r"([。；])因此，", r"\1因此，", text)
    text = re.sub(r"，因此，", "，因此", text)
    text = re.sub(r"，从而，", "，从而", text)
    text = re.sub(r"，并且，", "，并且", text)
    text = re.sub(r"\s+", " ", text) if re.search(r"[A-Za-z]{3,}", text) else text

    # Avoid making very short technical captions awkward.
    if len(original.strip()) < 25 and len(text.strip()) > len(original.strip()) + 10:
        return original
    return text


def replace_paragraph_text(paragraph) -> bool:
    full = paragraph.text
    new = polish_text(full)
    if new == full:
        return False
    runs = paragraph.runs
    if not runs:
        return False
    runs[0].text = new
    for run in runs[1:]:
        run.text = ""
    return True


def iter_table_paragraphs(doc: Document):
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    yield paragraph


def main() -> None:
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    doc = Document(INPUT)
    changed = 0
    for paragraph in doc.paragraphs:
        if replace_paragraph_text(paragraph):
            changed += 1
    for paragraph in iter_table_paragraphs(doc):
        if replace_paragraph_text(paragraph):
            changed += 1
    doc.save(OUTPUT)
    print(f"saved={OUTPUT}")
    print(f"changed_paragraphs={changed}")


if __name__ == "__main__":
    main()
