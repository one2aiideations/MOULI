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

try:
    c.chat.completions.create(model="no-such-model", messages=[{"role": "user", "content": "hi"}])
    check("unknown model is an error", False)
except openai.APIStatusError as e:
    check("unknown model is a 4xx error", 400 <= e.status_code < 500, e.status_code)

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
