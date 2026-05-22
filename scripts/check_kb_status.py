import os

kb = r"E:\biyesheji\knowledge"
prefixes = [
    "papers_8537_pdf_faiss_bge-base-zh-v1.5",
    "papers_8537_pdf_faiss_m3e-base",
    "papers_8537_pdf_faiss_Bio_ClinicalBERT",
    "papers_8537_pdf_faiss_nlp_corom_chinese-base",
]
for p in prefixes:
    path = os.path.join(kb, p)
    if os.path.isdir(path):
        faiss_path = os.path.join(path, "index.faiss")
        pkl_path = os.path.join(path, "index.pkl")
        manifest_path = os.path.join(path, "manifest.json")
        faiss_size = os.path.getsize(faiss_path) // 1048576 if os.path.exists(faiss_path) else 0
        pkl_ok = os.path.exists(pkl_path)
        print(f"{p}: FAISS={faiss_size}MB, PKL={'OK' if pkl_ok else 'MISSING'}")
        if os.path.exists(manifest_path):
            import json
            m = json.load(open(manifest_path, encoding="utf-8"))
            print(f"  chunks={m.get('total_chunks','?')}, build_time={m.get('build_time','?')}")
    else:
        print(f"{p}: NOT BUILT YET")

# Check extraction checkpoint
extracted_path = os.path.join(kb, "extracted_chunks.json")
if os.path.exists(extracted_path):
    size = os.path.getsize(extracted_path) // 1048576
    print(f"\nextracted_chunks.json: {size}MB")
    import json
    with open(extracted_path, encoding="utf-8") as f:
        d = json.load(f)
    print(f"  texts={len(d.get('texts', []))}, processed={d.get('processed', '?')}")

scan_path = os.path.join(kb, "scan_result.json")
if os.path.exists(scan_path):
    size = os.path.getsize(scan_path) // 1024
    import json
    d = json.load(open(scan_path, encoding="utf-8"))
    print(f"\nscan_result.json: {size}KB, scanned={d.get('total_count','?')}, relevant={d.get('relevant_count','?')}")