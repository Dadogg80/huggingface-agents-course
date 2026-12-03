
from transformers import AutoTokenizer

messages = [
    {
        "role": "system",
        "content": "You are an AI assistant with access to various tools."
    },
    {
        "role": "user",
        "content": "Hi !"
    },
    {
        "role": "assistant",
        "content": "Hi human, what can help you with ?"
    },
    {
    "role": "user",
    "content": "What is the capital of Italy?"
    },
]

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-8B"
)

rendered_prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)

print(rendered_prompt)


from ollama import Client

client = Client(
    host="http://127.0.0.1:11435",
    timeout=120.0
)

response = client.generate(
    model="qwen3:8b",
    prompt=rendered_prompt,
    raw=True,
    stream=False,
    options={
        "temperature": 0.0,
        "num_predict": 200
    }
)

print("\n--- Generated Response ---\n")
print(response.response)

