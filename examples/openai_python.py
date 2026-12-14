"""The official OpenAI Python client against mouli-serve (pip install openai).

    BASE=http://127.0.0.1:8080 KEY=sk-... MODEL=Llama-3.2-1B-Instruct-Q4_K_M python openai_python.py
"""
import json
import os

from openai import OpenAI

client = OpenAI(base_url=os.environ.get("BASE", "http://127.0.0.1:8080") + "/v1", api_key=os.environ["KEY"])
model = os.environ["MODEL"]

# A plain answer.
r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Name the capital of France in one word."}], max_tokens=16, temperature=0)
print("answer:", r.choices[0].message.content, "| tokens:", r.usage.total_tokens)

# Streaming.
print("stream: ", end="")
for chunk in client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Name three fruits."}], max_tokens=40, stream=True):
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()

# JSON mode: the reply is always one valid JSON object (leave max_tokens room to finish it).
r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Describe a fictional person: name and age."}], response_format={"type": "json_object"}, max_tokens=120, temperature=0)
print("json:", json.loads(r.choices[0].message.content))

# A function call and its result. Calls are made in the prompt, so how well a model does varies.
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "What is the weather in Pune right now?"}]
r = client.chat.completions.create(model=model, messages=messages, tools=tools, max_tokens=64, temperature=0)
msg = r.choices[0].message
if msg.tool_calls:
    call = msg.tool_calls[0]
    print("the model wants:", call.function.name, call.function.arguments)
    messages += [{"role": "assistant", "content": None, "tool_calls": [{"id": call.id, "type": "function", "function": {"name": call.function.name, "arguments": call.function.arguments}}]},
                 {"role": "tool", "tool_call_id": call.id, "content": "31 C and sunny"}]
    r = client.chat.completions.create(model=model, messages=messages, tools=tools, max_tokens=64, temperature=0)
    print("final answer:", r.choices[0].message.content)
else:
    print("no call this time; the model said:", msg.content)
