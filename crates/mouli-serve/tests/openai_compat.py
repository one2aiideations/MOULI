"""Checks that the official OpenAI Python client works against mouli-serve.

usage: python openai_compat.py BASE_URL API_KEY MODEL
Needs `pip install openai` and a running server with that model. Exit code 0 = all checks passed.
"""
import sys
import openai

base, key, model = sys.argv[1:4]
c = openai.OpenAI(base_url=base.rstrip("/") + "/v1", api_key=key, max_retries=0, timeout=300)
fails = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))
    if not ok:
        fails.append(name)


ids = [m.id for m in c.models.list().data]
check("models.list shows the model", model in ids, ids)

r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is 12 times 12? Answer with the number only."}], max_tokens=16, temperature=0)
check("chat returns text", bool(r.choices[0].message.content), r)
check("chat answer is right", "144" in r.choices[0].message.content, r.choices[0].message.content)
check("usage is counted", r.usage is not None and r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens, r.usage)
check("finish_reason is set", r.choices[0].finish_reason in ("stop", "length"), r.choices[0].finish_reason)

parts, finish = [], None
for ch in c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Name the capital of France in one word."}], max_tokens=16, temperature=0, stream=True):
    if ch.choices:
        parts.append(ch.choices[0].delta.content or "")
        finish = ch.choices[0].finish_reason or finish
check("stream yields several chunks", len(parts) > 1, parts)
check("stream text is right", "Paris" in "".join(parts), "".join(parts))
check("stream ends with a finish_reason", finish in ("stop", "length"), finish)

m = c.models.retrieve(model)
check("models.retrieve finds the model", m.id == model, m)

r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": [{"type": "text", "text": "What is 12 times 12? Answer with the number only."}]}], max_tokens=16, temperature=0)
check("message content given as parts works", "144" in (r.choices[0].message.content or ""), r.choices[0].message.content)

r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Count from 1 to 10, separated by spaces, nothing else."}], max_tokens=40, temperature=0, stop=["5"])
txt = r.choices[0].message.content or ""
check("stop sequence cuts the answer", "5" not in txt and "4" in txt and r.choices[0].finish_reason == "stop", (txt, r.choices[0].finish_reason))

chunks = list(c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say hi."}], max_tokens=8, temperature=0, stream=True, stream_options={"include_usage": True}))
check("stream_options include_usage ends with usage", chunks[-1].usage is not None and chunks[-1].usage.total_tokens > 0, chunks[-1])

tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is the weather in Pune right now?"}], tools=tools, max_tokens=64, temperature=0)
ch = r.choices[0]
# A small model may answer in words; either is a well-formed reply. If it called, the call must be well-formed.
if ch.message.tool_calls:
    import json
    call = ch.message.tool_calls[0]
    check("tool call is well formed", ch.finish_reason == "tool_calls" and call.function.name == "get_weather" and isinstance(json.loads(call.function.arguments), dict), call)
else:
    check("no tool call: plain text reply", bool(ch.message.content), ch)
r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "What is the weather in Pune right now?"}, {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Pune\"}"}}]}, {"role": "tool", "tool_call_id": "call_1", "content": "31 C and sunny"}], tools=tools, max_tokens=48, temperature=0)
check("a tool result is accepted and answered", bool(r.choices[0].message.content or r.choices[0].message.tool_calls), r)

import json as _json
r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Describe a fictional person with a name and an age."}], response_format={"type": "json_object"}, max_tokens=120, temperature=0)
txt = r.choices[0].message.content or ""
try:
    ok_json = isinstance(_json.loads(txt), dict)
except ValueError:
    ok_json = False
check("json_object answer is a valid JSON object", ok_json, txt)
r = c.chat.completions.create(model=model, messages=[{"role": "user", "content": "Give three colours as a list."}], response_format={"type": "json_object"}, max_tokens=120, temperature=0.8, seed=3)
txt = r.choices[0].message.content or ""
try:
    ok_json = isinstance(_json.loads(txt), dict)
except ValueError:
    ok_json = False
check("json_object also holds when sampling", ok_json, txt)

try:
    c.chat.completions.create(model="no-such-model", messages=[{"role": "user", "content": "hi"}])
    check("unknown model is an error", False)
except openai.APIStatusError as e:
    check("unknown model is a 4xx error", 400 <= e.status_code < 500, e.status_code)

t = c.completions.create(model=model, prompt="The capital of France is", max_tokens=8, temperature=0)
check("text completion continues the prompt", "Paris" in t.choices[0].text, t.choices[0].text)
check("text completion counts tokens", t.usage.completion_tokens > 0, t.usage)
tparts = [x.choices[0].text for x in c.completions.create(model=model, prompt="1, 2, 3,", max_tokens=8, temperature=0, stream=True) if x.choices]
check("text completion streams", len(tparts) > 1, tparts)

bad = openai.OpenAI(base_url=base.rstrip("/") + "/v1", api_key="wrong", max_retries=0)
try:
    bad.models.list()
    check("wrong key is refused", False)
except openai.AuthenticationError:
    check("wrong key is refused (401)", True)

try:
    c.chat.completions.create(model=model, messages=[])
    check("empty messages is an error", False)
except openai.APIStatusError as e:
    check("empty messages is a 4xx error", 400 <= e.status_code < 500, e.status_code)

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
