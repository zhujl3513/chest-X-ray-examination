import importlib,sys,torch
pkgs = ['qdrant_client','neo4j','llama_index','pymupdf','fitz','pdfplumber','PyPDF2','docling','torch','transformers','sentence_transformers','tqdm','rich','pydantic','PIL','numpy','cv2','json','re','os','multiprocessing','concurrent','pathlib']
for p in pkgs:
    try:
        m = importlib.import_module(p)
        ver = getattr(m, '__version__', '?')
        print(f'  {p}: {ver}')
    except Exception as e:
        print(f'  {p}: MISSING ({str(e)[:50]})')
print(f'\nGPU: {torch.cuda.device_count()}x {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}')
print(f'VRAM per GPU: {torch.cuda.get_device_properties(0).total_mem//(1024**3)}GB' if torch.cuda.is_available() else '')
print(f'\nPyTorch: {torch.__version__}')