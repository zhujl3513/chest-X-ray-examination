with open("E:/biyesheji/scripts/utils/app_streamlit.py", "r", encoding="utf-8") as f:
    content = f.read()

ok = 0
fail = 0

tests = [
    ("cascade_mode default True", 'st.session_state.cascade_mode = True' in content),
    ("cascade checkbox hidden", 'st.checkbox(' not in content.split('history = st.text_area')[1].split('submit = st.form_submit_button')[0] if 'st.checkbox(' in content else True),
    ("cascade card hidden", 'cross_joint_0 cascade_joint_2' not in content),  
    ("duplicate title removed", 'st.header("' + chr(21307) + chr(23398) + chr(24433) + chr(20687) + 'AI' not in content.replace('st.header(u"', 'st.header("')),
    ("image resolution in prompt", '\\u56fe\\u50cf\\u5206\\u8fa8\\u7387' in repr(content.split('\\u8f93\\u51fa\\u683c\\u5f0f')[1].split('\\u4e8c')[0]) if '\\u8f93\\u51fa\\u683c\\u5f0f' in repr(content) else False),
    ("bbox coordinates in prompt", 'bbox' in content.split('[\\u8f93\\u51fa\\u683c\\u5f0f')[1].split('[\\u8f93\\u51fa\\u5b8c\\u6bd5]')[0] if '[\\u8f93\\u51fa\\u683c\\u5f0f' in content else False),
    ("fu jian removed", 'fu_jian' not in content.split('[\\u8f93\\u51fa\\u5b8c\\u6bd5]')[0] if '[\\u8f93\\u51fa\\u5b8c\\u6bd5]' in content else True),
    ("fallback report has bbox table", 'bbox' in content.split('_build_fallback_report')[1].split('def _generate_llm_report')[0]),
    ("no zheng wei pian in prompt", 'zheng wei' not in content.split('he xin yuan ze')[1].split('huan zhe xin xi')[0] if 'he xin yuan ze' in content else True),
]

for name, result in tests:
    if result:
        print(f"PASS: {name}")
        ok += 1
    else:
        print(f"FAIL: {name}")
        fail += 1

print(f"\n{ok} passed, {fail} failed")

# Simple direct checks
print("\n--- Direct keyword checks ---")
kw_checks = [
    ("cascade_mode True", "cascade_mode = True"),
    ("image resolution xx", "xx image resolution"),
    ("bbox coords", "bbox"),
    ("no fu jian", "fu jian"),
    ("RAG fallback kb refs", "kb_refs"),
]
for name, kw in kw_checks:
    if kw in content:
        print(f"  FOUND: {name}")
    else:
        print(f"  MISSING: {name}")