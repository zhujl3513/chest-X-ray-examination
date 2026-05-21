"""Complete the RAG KB: write JSONL + manifest + test."""
import json, pickle
from pathlib import Path
from datetime import datetime, timezone
from sentence_transformers import SentenceTransformer
import faiss, numpy as np

kb = Path(r'E:\biyesheji\knowledge\unified_pneumonia_rag_v2_20260522_0026')
model = SentenceTransformer(r'E:\bge-base-zh-v1.5')

index = faiss.read_index(str(kb / 'index.faiss'))
data = pickle.load(open(kb / 'index.pkl', 'rb'))
docs = data['docs']
texts = data['texts']
print(f'Loaded: {len(docs)} docs, {index.ntotal} vectors')

with open(kb / 'rag_corpus.jsonl', 'w', encoding='utf-8') as f:
    for i, d in enumerate(docs):
        rec = {'doc_id': i, 'title': d.get('title',''), 'content': d.get('text',''),
               'source': d.get('source',''), 'arxiv_id': d.get('arxiv_id',''),
               'doi': d.get('doi',''), 'year': d.get('year',''),
               'url': d.get('url','')}
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')

jsonl_size = (kb / 'rag_corpus.jsonl').stat().st_size / 1024 / 1024
print(f'JSONL: {jsonl_size:.1f} MB')

manifest = {
    'created_at': datetime.now(timezone.utc).isoformat(),
    'total_documents': len(docs),
    'embedding_model': r'E:\bge-base-zh-v1.5',
    'embedding_dim': index.d,
    'faiss_index_type': 'IndexFlatIP',
}
with open(kb / 'manifest.json', 'w', encoding='utf-8') as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print()
print('=' * 60)
print('RETRIEVAL TEST')
print('=' * 60)

queries = [
    '肺炎检测的深度学习方法',
    '胸部X光片中肺结节的自动识别',
    '胸腔积液在X光中的特征表现',
    'YOLO模型在医学影像中的应用',
    'chest X-ray pneumonia detection using CNN',
    '肺不张的放射学表现',
    'covid-19 chest radiograph deep learning',
]

for q in queries:
    qvec = model.encode([q], normalize_embeddings=True)
    D, I = index.search(qvec.astype(np.float32), k=3)
    print(f'\n🔍  {q}')
    for rank, (dist, idx) in enumerate(zip(D[0], I[0]), 1):
        d = docs[idx]
        title = d.get('title', '')[:90] or '(no title)'
        src = d.get('source', '?')
        yr = d.get('year', '?')
        print(f'  {rank}. [{dist:.4f}] {title}')
        print(f'      source={src}  year={yr}')

print()
print('=' * 60)
print(f'✅ KB ready: {kb}')
print(f'   {len(docs)} docs, {index.d}d')
print(f'   Files: index.faiss + index.pkl + rag_corpus.jsonl + manifest.json')
print('=' * 60)