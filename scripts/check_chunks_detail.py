import pickle, sys
from pathlib import Path
chunks = pickle.load(open(Path('E:/biyesheji/knowledge/Qwen3-Embedding-4B_combined_v17/chunks.pkl'),'rb'))
print(f'Total: {len(chunks)}')
print(f'Type: {type(chunks[0])}')
s = chunks[0]
if isinstance(s, dict):
    print(f'Keys: {list(s.keys())}')
    print(f'First text: {s.get("text","")[:300]}')
else:
    print(f'First: {str(s)[:300]}')

n = min(5000, len(chunks))
cn = 0
for c in chunks[:n]:
    text = c.get("text", str(c)) if isinstance(c, dict) else str(c)
    if any('\u4e00' <= ch <= '\u9fff' for ch in text):
        cn += 1
print(f'Chinese in first {n}: {cn} ({100*cn/n:.1f}%)')

# Also check a range in middle
mid_start = len(chunks)//2
cn2 = 0
for c in chunks[mid_start:mid_start+5000]:
    text = c.get("text", str(c)) if isinstance(c, dict) else str(c)
    if any('\u4e00' <= ch <= '\u9fff' for ch in text):
        cn2 += 1
print(f'Chinese in mid 5000: {cn2} ({100*cn2/5000:.1f}%)')

# Show some Chinese examples
found = 0
for i, c in enumerate(chunks):
    text = c.get("text", str(c)) if isinstance(c, dict) else str(c)
    if any('\u4e00' <= ch <= '\u9fff' for ch in text):
        print(f'\nChinese example #{found+1} (idx={i}):')
        src = c.get('source','N/A') if isinstance(c,dict) else 'N/A'
        print(f'  Source: {src[:80]}')
        print(f'  Text: {text[:200]}')
        found += 1
        if found >= 3:
            break

if found == 0:
    print('\nNo Chinese chunks found in scan!')