
from ollama import Client

client = Client(
    host="http://127.0.0.1:11435",
    timeout=120.0
)

print("Sending request to Predator AI...", flush=True)

output = client.chat(
    model="qwen3:8b",
    messages=[
        {
            "role": "user",
            "content": "What is the capital of Norway?"
        }
    ],
    stream=False,
    think=False,
    options={
        "temperature": 0.0,
        "num_predict": 200
    }
)

print(output.message.content)
