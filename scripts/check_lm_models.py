from openai import OpenAI
c = OpenAI(base_url='http://localhost:1234/v1', api_key='sk-lm-kGfhifba:L7CKBDTgfyutLfz7mBkY', timeout=10)
models = c.models.list()
print('Loaded models:')
for m in models:
    print(f'  {m.id}')
print()
for model_name in ['text-embedding-qwen3-embedding-4b', 'text-embedding-qwen3-embedding-8b', 'text-embedding-nomic-embed-text-v1.5']:
    try:
        resp = c.embeddings.create(model=model_name, input=['test'], encoding_format='float')
        print(f'{model_name}: dim={len(resp.data[0].embedding)}')
    except Exception as e:
        print(f'{model_name}: ERROR - {e}')