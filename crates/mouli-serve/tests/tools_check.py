"""Function-calling check against a running server with a real model (standard library only).

usage: python3 -I tools_check.py PORT MODEL   (the server may run with --no-auth)
"""
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
fails = []
def check(n, ok, d=""):
    print(("ok   " if ok else "FAIL ") + n + ("" if ok else f"  [{d}]"))
    if not ok: fails.append(n)
ok_calls = 0
for city in ["Pune", "Paris", "Tokyo"]:
    r = post({"model": model, "messages": [{"role": "user", "content": f"What is the weather in {city} right now?"}], "tools": tools, "temperature": 0, "max_tokens": 80})
    c = r["choices"][0]
    tc = c["message"].get("tool_calls")
    good = bool(tc) and tc[0]["function"]["name"] == "get_weather" and city.lower() in json.loads(tc[0]["function"]["arguments"]).get("city", "").lower()
    ok_calls += good
    print(city, c["finish_reason"], json.dumps(tc)[:150] if tc else c["message"]["content"][:100])
check("at least 2 of 3 weather questions became a correct call", ok_calls >= 2, ok_calls)
r = post({"model": model, "messages": [{"role": "user", "content": "Weather in Pune?"}], "tools": tools, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "temperature": 0, "max_tokens": 80})
tc = r["choices"][0]["message"].get("tool_calls")
check("forced tool_choice gives a call", bool(tc) and r["choices"][0]["finish_reason"] == "tool_calls", r["choices"][0])
if tc:
    r2 = post({"model": model, "tools": tools, "max_tokens": 60, "temperature": 0, "messages": [{"role": "user", "content": "Weather in Pune?"}, {"role": "assistant", "content": None, "tool_calls": tc}, {"role": "tool", "tool_call_id": tc[0]["id"], "content": "31 C and sunny"}]})
    t = r2["choices"][0]["message"]["content"] or ""
    print("after result:", t[:120])
    check("answer uses the tool result", "31" in t, t)
r = post({"model": model, "messages": [{"role": "user", "content": "Say hi."}], "tools": tools, "tool_choice": "none", "max_tokens": 20, "temperature": 0})
check("tool_choice none gives text", not r["choices"][0]["message"].get("tool_calls"), r["choices"][0])
print("FAILS:", fails); sys.exit(1 if fails else 0)
