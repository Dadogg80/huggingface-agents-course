
from ollama import Client

client = Client(
    host="http://127.0.0.1:11435",
    timeout=120.0
)

def get_weather(location: str) -> str:
    return f"The weather in {location} is sunny with low temperatures.\n"



# This system prompt is a bit more complex and actually
# contains the function description already appended.
# Here we suppose that the textual description of the
# tools has already been appended.

SYSTEM_PROMPT = """Answer the following questions as best you can.

You have access to the following tools:

get_weather: Get the current weather in a given location

The way you use the tools is by specifying a json blob.
Specifically, this json should have an `action` key
(with the name of the tool to use) and an `action_input`
key (with the input to the tool going here).

The only values that should be in the "action" field are:

get_weather: Get the current weather in a given location,
args: {"location": {"type": "string"}}

example use:

{{
  "action": "get_weather",
  "action_input": {{"location": "New York"}}
}}

ALWAYS use the following format:

Question: the input question you must answer
Thought: you should always think about one action to take.
Only one action at a time in this format:
Action:
$JSON_BLOB (inside markdown cell)

Observation: the result of the action.
This Observation is unique, complete, and the source of truth.

...
(this Thought/Action/Observation can repeat N times,
you should take several steps when needed.
The $JSON_BLOB must be formatted as markdown and only
use a SINGLE action at a time.)

You must always end your output with the following format:

Thought: I now know the final answer
Final Answer: the final answer to the original input question

Now begin!
Reminder to ALWAYS use the exact characters `Final Answer:`
when you provide a definitive answer.
"""


messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },
    {
        "role": "user",
        "content": "What's the weather in London?"
    }
]

output = client.chat(
    model="qwen3:8b",
    messages=messages,
    stream=False,
    think=False,
    options={
        "temperature": 0.0,
        "num_predict": 500,
        "stop": ["Observation:"]
    }
)

print(output.message.content)

observation = get_weather("London")

print("Observation:")
print(observation)


messages.append({
    "role": "assistant",
    "content": (
        output.message.content
        + "\nObservation:\n"
        + observation
    )
})

messages.append({
    "role": "user",
    "content": (
        "The tool has been executed successfully. "
        "Use the provided Observation to answer "
        "the original question. "
        "Do not repeat the Action or Observation. "
        "Return only the Final Answer."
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
