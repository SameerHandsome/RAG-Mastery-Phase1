import requests
import os
from dotenv import load_dotenv

load_dotenv()

url = "https://sameer-handsome173-coder-model-space.hf.space/v1/generate"

test_formats = [
    {"prompt": "Hello, what is AI?"},
    {"text": "Hello, what is AI?"},
    {"inputs": "Hello, what is AI?"},
    {"query": "Hello, what is AI?"},
    {"messages": [{"role": "user", "content": "Hello, what is AI?"}]}
]

for i, payload in enumerate(test_formats, 1):
    print(f"\n🧪 Test {i}: {list(payload.keys())[0]}")
    print(f"Payload: {payload}")
    
    response = requests.post(url, json=payload, timeout=90)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        print(f"✅ SUCCESS!")
        print(f"Response: {response.json()}")
        break
    else:
        print(f"❌ Failed: {response.text[:200]}")