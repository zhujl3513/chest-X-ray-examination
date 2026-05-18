from docx import Document
import re

doc = Document(r'E:\biyesheji\3-2-2-毕业设计（论文）next.docx')

with open(r'E:\biyesheji\_tmp_thesis_full.txt', 'w', encoding='utf-8') as f:
    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if text:
            style = para.style.name if para.style else 'Normal'
            f.write(f'[P{i}|{style}] {text}\n')
    
    f.write('\n\n========== TABLES ==========\n\n')
    for ti, table in enumerate(doc.tables):
        f.write(f'\n--- Table {ti} ---\n')
        for ri, row in enumerate(table.rows):
            cells = [cell.text.strip() for cell in row.cells]
            f.write(' | '.join(cells) + '\n')

print('Done. Written to _tmp_thesis_full.txt')