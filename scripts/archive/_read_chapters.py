import win32com.client

word = win32com.client.Dispatch('Word.Application')
word.Visible = False

doc_path = r'E:\biyesheji\3-2-2-毕业设计（论文）.doc'
doc = word.Documents.Open(doc_path)

paragraphs = doc.Paragraphs

current = '前置'
chapter_paras = {}
for i in range(1, paragraphs.Count + 1):
    text = paragraphs.Item(i).Range.Text.strip()
    if not text:
        continue
    
    # Detect chapter boundaries
    markers = {
        '第一章': '第一章',
        '第二章': '第二章', 
        '第三章': '第三章',
        '第四章': '第四章',
        '第五章': '第五章',
        '第六章': '第六章',
        '参考文献': '参考文献',
        '致谢': '致谢',
    }
    
    for kw, label in markers.items():
        if text.startswith(kw) or (kw in text and len(text) < 30 and any(x in text for x in ['绪论','相关技术','算法','实验','系统','总结'])):
            current = label
            break
    
    if current not in chapter_paras:
        chapter_paras[current] = []
    chapter_paras[current].append((i, text))

# Write each chapter to a separate section, outputting full text
for ch_name in ['第一章', '第二章', '第三章', '第四章', '第五章', '第六章', '参考文献', '致谢']:
    if ch_name in chapter_paras:
        items = chapter_paras[ch_name]
        print(f'\n{"#"*70}')
        print(f'# CHAPTER: {ch_name}  ({len(items)} paragraphs)')
        print(f'{"#"*70}')
        for pi, txt in items:
            print(f'[P{pi}] {txt}')
            print()

doc.Close()
word.Quit()