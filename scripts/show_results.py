import json
with open(r'E:\biyesheji\runs\llm_test_results\summary_20260526_030005.json', 'r', encoding='utf-8') as f:
    data = json.load(f)
for r in data['results']:
    print(f"\n=== {r['test_id']} ===")
    print(f"状态: {r['status']}")
    filename = r['image'].replace('\\', '/').split('/')[-1]
    print(f"图片: {filename}")
    print(f"患者: {r['patient']['name']}")
    print(f"报告字数: {r.get('report_length', 0)}")
    print(f"YOLO: {r['time'].get('yolo',0):.0f}s | LLM: {r['time'].get('llm',0):.0f}s | 总计: {r['time'].get('total',0):.0f}s")
    qa = r.get('quality_assessment', '')
    if qa:
        print(f"\n--- 质量评估 ---")
        print(qa[:800])
    rp = r.get('report_preview', '')
    if rp:
        print(f"\n--- 报告前600字 ---")
        print(rp[:600])