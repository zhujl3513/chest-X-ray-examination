"""
PDF解析模块: PyMuPDF提取 + 段落级语义切分 + 元数据保留
处理15,641个PDF的批量解析, 还原阅读顺序, 按段落+标题层级切块
"""
import fitz
import re, sys, os, json, hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

PDF_DIRS = [
    Path(r"E:\biyesheji\丰富各类文本知识库数据"),
    Path(r"E:\biyesheji\论文pdf"),
]
OUTPUT_CHUNKS_DIR = Path(r"E:\biyesheji\knowledge\graphrag_chunks")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MIN_CHUNK_LEN = 60
MIN_CN_CHARS = 3
MAX_WORKERS = 8
MAX_PAGES_PER_PDF = 60


@dataclass
class Chunk:
    text: str
    source_file: str
    source_dir: str
    page_num: int
    total_pages: int
    title_path: str = ""
    chunk_idx: int = 0


_TITLE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r'^第[一二三四五六七八九十\d]+章',
        r'^\d+[\.\s]+\S',
        r'^[一二三四五六七八九十]+[、．.]',
        r'^(Abstract|Introduction|Methods|Results|Discussion|Conclusion|References|Related Work|Experiment|Evaluation|Appendix)',
        r'^(摘要|引言|方法|结果|讨论|结论|参考文献|综述|背景|前言|致谢|附录)',
    ]
]


def _is_title(text: str) -> bool:
    if not text or len(text) > 80:
        return False
    for pat in _TITLE_PATTERNS:
        if pat.match(text.strip()):
            return True
    return False


def _extract_title_path(blocks: list) -> str:
    titles = []
    for b in blocks:
        text = b.get("text", "").strip()
        if _is_title(text):
            titles.append(text[:60])
    return " > ".join(titles) if titles else ""


def _split_paragraphs(text: str) -> List[str]:
    """按段落/句子边界切分, 避免拦腰截断"""
    text = re.sub(r'\s+', ' ', text).strip()
    raw_paras = re.split(r'(?<=[。！？.!?\n])\s*', text)
    paragraphs = []
    for p in raw_paras:
        p = p.strip()
        if p and len(p) >= 5:
            paragraphs.append(p)
    if not paragraphs and len(text) >= MIN_CHUNK_LEN:
        paragraphs = [text]
    return paragraphs


def _merge_paragraphs_into_chunks(paragraphs: List[str], chunk_size: int = CHUNK_SIZE,
                                   overlap: int = CHUNK_OVERLAP) -> List[str]:
    """将段落合并成chunk, 相邻chunk间保留overlap"""
    chunks = []
    i = 0
    n = len(paragraphs)
    while i < n:
        chunk = paragraphs[i]
        j = i + 1
        while j < n and len(chunk) + len(paragraphs[j]) + 1 <= chunk_size:
            chunk += " " + paragraphs[j]
            j += 1
        chunks.append(chunk[:chunk_size + overlap])

        if j == i + 1:
            i = j
        else:
            next_start = max(i + 1, j - max(1, (j - i) // 3))
            i = next_start
    return chunks


def parse_single_pdf(pdf_path: Path) -> List[Chunk]:
    chunks: List[Chunk] = []
    try:
        doc = fitz.open(str(pdf_path))
    except Exception:
        return chunks

    source_name = pdf_path.name
    source_dir_name = pdf_path.parent.name
    total_pages = len(doc)
    doc_title_stack = []

    pages_to_process = min(total_pages, MAX_PAGES_PER_PDF)

    for page_idx in range(pages_to_process):
        try:
            page = doc[page_idx]
            text = page.get_text("text", sort=True)
            if not text or len(text.strip()) < MIN_CHUNK_LEN:
                continue

            text = re.sub(r'\s+', ' ', text).strip()
            if len(text) < MIN_CHUNK_LEN:
                continue

            cn_count = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
            if cn_count < MIN_CN_CHARS:
                en_count = sum(1 for c in text if c.isalpha())
                if en_count < 20:
                    continue

            blocks = page.get_text("dict", sort=True).get("blocks", [])

            for b in blocks:
                btext = b.get("text", "").strip()
                if _is_title(btext):
                    if btext not in doc_title_stack:
                        doc_title_stack.append(btext)

            page_title_path = " > ".join(doc_title_stack[-4:]) if doc_title_stack else ""

            paragraphs = _split_paragraphs(text)
            merged = _merge_paragraphs_into_chunks(paragraphs)

            for chunk_i, chunk_text in enumerate(merged):
                if len(chunk_text) >= MIN_CHUNK_LEN:
                    chunks.append(Chunk(
                        text=chunk_text,
                        source_file=source_name,
                        source_dir=source_dir_name,
                        page_num=page_idx + 1,
                        total_pages=total_pages,
                        title_path=page_title_path,
                        chunk_idx=chunk_i,
                    ))
        except Exception:
            continue

    doc.close()
    return chunks


def parse_all_pdfs_batch(pdf_paths: List[Path], output_path: Path) -> List[dict]:
    os.makedirs(output_path, exist_ok=True)
    output_file = output_path / "all_chunks.jsonl"
    all_chunks: List[dict] = []

    with open(output_file, "w", encoding="utf-8") as f:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(parse_single_pdf, p): p for p in pdf_paths}
            pbar = tqdm(as_completed(futures), total=len(pdf_paths), desc="解析PDF")
            for future in pbar:
                try:
                    chunks = future.result()
                    for c in chunks:
                        rec = {
                            "text": c.text,
                            "source_file": c.source_file,
                            "source_dir": c.source_dir,
                            "page_num": c.page_num,
                            "total_pages": c.total_pages,
                            "title_path": c.title_path,
                            "chunk_idx": c.chunk_idx,
                        }
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        all_chunks.append(rec)
                except Exception as e:
                    pbar.set_postfix_str(f"err:{str(e)[:30]}")

    print(f"[解析完成] 总chunk数: {len(all_chunks)} → {output_file}")
    return all_chunks


def get_all_pdf_paths() -> List[Path]:
    paths = []
    for d in PDF_DIRS:
        if d.exists():
            paths.extend(sorted(d.glob("*.pdf")))
    return paths


if __name__ == "__main__":
    pdfs = get_all_pdf_paths()
    print(f"[PDF解析] 找到 {len(pdfs)} 个PDF文件")
    parse_all_pdfs_batch(pdfs, OUTPUT_CHUNKS_DIR)