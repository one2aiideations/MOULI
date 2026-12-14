#!/usr/bin/env python3
"""Measure a model server the same way whichever server it is.

    python3 bench/run.py --server mouli  --bin target/release/mouli-serve --model M.gguf
    python3 bench/run.py --server llama  --bin /path/to/llama-server       --model M.gguf

It starts the server itself (one model, one process, localhost), waits until it answers, then
measures through the OpenAI-style chat API, so both servers are asked exactly the same thing:

  load      seconds from start to the first answer
  prefill   seconds for a ~450-token prompt with one token generated (prompt is made unique each
            run so a prompt cache cannot help)
  decode    tokens per second after the first token, short prompt, 64 tokens, temperature 0
  memory    the server's peak resident memory (VmHWM) after the runs, in MiB, with the same
            context size (--context, default 4096) and one slot for both servers

Each figure is the median of --runs (default 3). Output is one JSON line plus a Markdown row.
Stdlib only. Run it on an otherwise idle machine and say what the machine is when you quote it.
"""
import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

LONG = ("The quick brown fox jumps over the lazy dog. " * 45) + " Summarise the text above in one sentence."
SHORT = "Explain in detail how a hash table works."


def post(port, key, body, stream=False):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})},
    )
    return urllib.request.urlopen(req, timeout=900)


def ask(port, key, model, prompt, n):
    prompt = f"[{random.randrange(10**9)}] " + prompt
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0}
    t0 = time.time()
    d = json.load(post(port, key, body))
    return time.time() - t0, d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"]


def decode_rate(port, key, model, n):
    prompt = f"[{random.randrange(10**9)}] " + SHORT
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0, "stream": True}
    t0, first, last, chunks = time.time(), None, None, 0
    for raw in post(port, key, body):
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        ch = json.loads(line[5:]).get("choices") or []
        if ch and ch[0].get("delta", {}).get("content"):
            now = time.time()
            first = first or now
            last, chunks = now, chunks + 1
    if chunks < 3 or last <= first:
        return None
    return (chunks - 1) / (last - first)


def peak_rss_mib(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmHWM:"):
                return int(re.findall(r"\d+", line)[0]) / 1024
    except OSError:
        return None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--server", choices=["mouli", "llama"], required=True)
    a.add_argument("--bin", required=True)
    a.add_argument("--model", required=True, help="a .gguf file")
    a.add_argument("--threads", type=int, default=os.cpu_count())
    a.add_argument("--context", type=int, default=4096, help="tokens of conversation memory, the same for both servers")
    a.add_argument("--runs", type=int, default=3)
    a.add_argument("--port", type=int, default=18099)
    a.add_argument("--label", default="")
    a = a.parse_args()
    work = tempfile.mkdtemp(prefix="mouli-bench-")
    key, name = "", os.path.splitext(os.path.basename(a.model))[0]
    if a.server == "mouli":
        keys = os.path.join(work, "keys.txt")
        key = subprocess.run([a.bin, "keygen", "bench", keys], capture_output=True, text=True, check=True).stdout.strip()
        models = os.path.join(work, "models")
        os.mkdir(models)
        os.symlink(os.path.abspath(a.model), os.path.join(models, name + ".gguf"))
        cmd = [a.bin, "serve", "--models", models, "--keys", keys, "--bind", f"127.0.0.1:{a.port}", "--context", str(a.context)]
    else:
        cmd = [a.bin, "-m", a.model, "--port", str(a.port), "-t", str(a.threads), "--host", "127.0.0.1", "-c", str(a.context), "-np", "1"]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 600
        while True:
            try:
                ask(a.port, key, name, "hi", 1)
                break
            except Exception:
                if p.poll() is not None or time.time() > deadline:
                    sys.exit("the server did not start")
                time.sleep(0.5)
        load = time.time() - t0
        ask(a.port, key, name, "hi", 4)
        pre, ptoks = [], 0
        for _ in range(a.runs):
            t, ptoks, _ = ask(a.port, key, name, LONG, 1)
            pre.append(t)
        dec = [r for r in (decode_rate(a.port, key, name, 64) for _ in range(a.runs)) if r]
        res = {
            "label": a.label or a.server,
            "model": name,
            "threads": a.threads,
            "context": a.context,
            "load_s": round(load, 1),
            "prefill_prompt_tokens": ptoks,
            "prefill_s": round(statistics.median(pre), 2),
            "decode_tok_s": round(statistics.median(dec), 1) if dec else None,
            "peak_rss_mib": round(peak_rss_mib(p.pid) or 0),
        }
        print(json.dumps(res))
        print(f"| {res['label']} | {res['load_s']} s | {res['prefill_s']} s ({ptoks} tokens) | {res['decode_tok_s']} tok/s | {res['peak_rss_mib']} MiB |")
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()


main()
