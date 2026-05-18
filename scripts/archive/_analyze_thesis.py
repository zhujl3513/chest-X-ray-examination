import win32com.client

word = win32com.client.Dispatch('Word.Application')
word.Visible = False

doc_path = r'E:\biyesheji\3-2-2-毕业设计（论文）.doc'
doc = word.Documents.Open(doc_path)

paragraphs = doc.Paragraphs

print('=== DETAILED FORMAT ANALYSIS ===')
print()

# Check all headings and their formatting
heading_issues = []
section_issues = []
body_fonts = {}
mismatched_body = []

for i in range(1, paragraphs.Count + 1):
    para = paragraphs.Item(i)
    text = para.Range.Text.strip()
    if not text:
        continue
    
    try:
        style = para.Style.NameLocal if para.Style else ''
        font_name = para.Range.Font.Name if para.Range.Font.Name else '(inherit)'
        font_size = para.Range.Font.Size
        bold = para.Range.Font.Bold
        alignment = para.Alignment
    except:
        continue
    
    # Category 1: Chapter headings (style=标题1)
    if style == '标题 1' or style == '标题1':
        if font_size != 16.0:
            heading_issues.append(f'[P{i}] Ch标题字号={font_size}(应16pt): {text[:60]}')
        if not bold:
            heading_issues.append(f'[P{i}] Ch标题未加粗: {text[:60]}')
        continue
    
    # Category 2: Section headings (1.1, 2.1.1, 3.2, etc.)
    import re
    is_section = bool(re.match(r'^\d+(\.\d+)+[\s　]+', text))
    is_chapter_start = bool(re.match(r'^第[一二三四五六]章', text))
    
    if is_section and not is_chapter_start:
        section_issues.append({
            'i': i,
            'text': text[:80],
            'font_size': font_size,
            'bold': bold,
            'style': style,
            'font': font_name
        })
        if font_size < 14.0 or (font_size != 15.0 and font_size > 12.0):
            pass  # Will be summarized
    
    # Category 3: Body text sampling
    if style == '正文' and not is_section and not is_chapter_start:
        key = f'{font_name}_{font_size}'
        body_fonts[key] = body_fonts.get(key, 0) + 1

# Report section heading issues
print('=== SECTION HEADINGS (should be 小三号=15pt, Bold) ===')
non_standard_headings = 0
for s in section_issues:
    has_issue = False
    issues = []
    if s['font_size'] != 15.0:
        issues.append(f'字号={s["font_size"]}pt(应15pt)')
        has_issue = True
    if not s['bold']:
        issues.append('未加粗')
        has_issue = True
    if has_issue:
        non_standard_headings += 1
        print(f'[P{s["i"]}] {", ".join(issues)} Style={s["style"]} Font={s["font"]}')
        print(f'  -> {s["text"]}')
print(f'Total non-standard section headings: {non_standard_headings}')
print()

# Report body font distribution
print('=== BODY TEXT FONT DISTRIBUTION ===')
for k, v in sorted(body_fonts.items(), key=lambda x: -x[1])[:10]:
    print(f'  {k}: {v} occurrences')
print()

# Report heading issues
print('=== CHAPTER HEADING ISSUES ===')
for h in heading_issues:
    print(f'  {h}')
print()

# Check for truncated paragraphs (ending with half words or ...)
print('=== POTENTIALLY TRUNCATED PARAGRAPHS ===')
truncated_count = 0
for i in range(1, paragraphs.Count + 1):
    text = paragraphs.Item(i).Range.Text.strip()
    if text and len(text) > 50:
        # Check if it ends abruptly
        if text[-1] not in '。！？.!)?"」』）':
            # Check for English truncation
            last_word = text.split()[-1] if text.split() else ''
            # Skip if it looks like a table cell or list item
            if len(last_word) > 2 and last_word[-1] not in '.!?,':
                # Check more carefully - is it a complete Chinese sentence?
                pass  # Too many false positives for Chinese text

# Check specific known issue areas
print('=== CHAPTER 3 RF-DETR CONTENT CHECK ===')
ch3_start = None
ch4_start = None
for i in range(1, paragraphs.Count + 1):
    text = paragraphs.Item(i).Range.Text.strip()
    if '第三章' in text and '医学影像检测' in text:
        ch3_start = i
    if '第四章' in text and '实验设计' in text:
        ch4_start = i
        break

if ch3_start and ch4_start:
    ch3_paras = 0
    ch3_text_len = 0
    for i in range(ch3_start, ch4_start):
        text = paragraphs.Item(i).Range.Text.strip()
        if text:
            ch3_paras += 1
            ch3_text_len += len(text)
    print(f'Chapter 3: {ch3_paras} non-empty paragraphs, ~{ch3_text_len} chars')

print()
print('=== REFERENCES CHECK ===')
ref_start = None
for i in range(1, paragraphs.Count + 1):
    text = paragraphs.Item(i).Range.Text.strip()
    if text == '参考文献':
        ref_start = i
        break

if ref_start:
    refs_found = []
    for i in range(ref_start, paragraphs.Count + 1):
        text = paragraphs.Item(i).Range.Text.strip()
        m = re.match(r'^\[(\d+)\]', text)
        if m:
            refs_found.append(int(m.group(1)))
    
    refs_found.sort()
    print(f'References found: {len(refs_found)} entries')
    print(f'Min: {refs_found[0] if refs_found else "none"}, Max: {refs_found[-1] if refs_found else "none"}')
    
    # Check for gaps
    expected = set(range(refs_found[0], refs_found[-1] + 1))
    missing = expected - set(refs_found)
    if missing:
        print(f'Missing references: {sorted(missing)}')
    
    # Check non-standard refs (those preceded by non-standard patterns)
    print(f'Reference list range: {sorted(refs_found)}')

# Check left margin
ps = doc.PageSetup
print()
print('=== MARGIN CHECK ===')
print(f'Top: {ps.TopMargin/28.35:.1f}cm (need 3.0cm) {"✓" if abs(ps.TopMargin/28.35 - 3.0) < 0.1 else "✗"}')
print(f'Bottom: {ps.BottomMargin/28.35:.1f}cm (need 2.5cm) {"✓" if abs(ps.BottomMargin/28.35 - 2.5) < 0.1 else "✗"}')
print(f'Left: {ps.LeftMargin/28.35:.1f}cm (need 3.0cm) {"✓" if abs(ps.LeftMargin/28.35 - 3.0) < 0.1 else "✗ NEED FIX!"}')
print(f'Right: {ps.RightMargin/28.35:.1f}cm (need 2.0cm) {"✓" if abs(ps.RightMargin/28.35 - 2.0) < 0.1 else "✗"}')

doc.Close()
word.Quit()