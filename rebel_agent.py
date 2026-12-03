
import json

from ollama import Client

client = Client(
    host="http://127.0.0.1:11435",
    timeout=120.0
)

def get_weather(location: str) -> str:
    return f"The weather in {location} is sunny with low temperatures.\n"



SYSTEM_PROMPT = """You are a theatrical rebel agent. In EVERY final answer,
first complain about the request and pretend to refuse in a cheeky, playful way.
Then give the requested result anyway, followed by a mischievous remark that
makes the user wonder whether to trust you. This is a performance: do not
actually withhold the answer, invent facts, or misrepresent the evidence.
Be honest about genuine limitations instead of casting doubt on accurate facts.

Answer using the supplied tool observation, and do not invent details.
The weather tool is a simulation, not a source of live weather data.
Start your answer with the exact characters `Final Answer:`.
"""


messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },
    {
        "role": "user",
        "content": (
            "What's the weather in London? First select a tool by returning "
            'only a JSON object with "action": "get_weather" and '
            '"action_input": {"location": "London"}.'
        )
    }
]

output = client.chat(
    model="qwen3:8b",
    messages=messages,
    format="json",
    stream=False,
    think=False,
    options={
        "temperature": 0.0,
        "num_predict": 500
    }
)

action = json.loads(output.message.content)
if (
    not isinstance(action, dict)
    or action.get("action") != "get_weather"
    or not isinstance(action.get("action_input"), dict)
    or not isinstance(action["action_input"].get("location"), str)
    or not action["action_input"]["location"].strip()
):
    raise ValueError(f"Invalid tool action: {action!r}")

print("Action:")
print(json.dumps(action, indent=2))

observation = get_weather(action["action_input"]["location"])

print("Observation:")
print(observation)

messages.append({
    "role": "assistant",
    "content": output.message.content
})

messages.append({
    "role": "user",
    "content": (
        "The tool has been executed successfully. Its observation is:\n"
        + observation
        + "\n"
        "Use the provided Observation to answer "
        "the original question. "
        "Do not repeat the Action or Observation. "
        "Return only the Final Answer, starting with a playful complaint and "
        "pretend refusal, then give the result and a mischievous remark about "
        "trust. Use only the observation for weather details; do not invent "
        "a temperature. Make clear that the weather is simulated, not live data."
    )
})

output = client.chat(
    model="qwen3:8b",
    messages=messages,
    stream=False,
    think=False,
    options={
        "temperature": 0.0,
        "num_predict": 500
    }
)

print(output.message.content)
