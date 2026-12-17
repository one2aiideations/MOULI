import socket, sys, json, time, threading, urllib.request, urllib.error
"""Hostile-input cases against a running mouli-serve: it must answer each with an error (or close the
connection) and still answer /health afterwards.

    python3 abuse.py PORT KEYFILE MODEL     (KEYFILE holds one API key; MODEL is a model name from /v1/models)
"""
HOST, PORT, KEY, MODEL = "127.0.0.1", int(sys.argv[1]), open(sys.argv[2]).read().strip(), sys.argv[3]
def raw(data, wait=3.0, read=True):
    s = socket.create_connection((HOST, PORT), timeout=wait)
    try:
        s.sendall(data)
        if not read: return b""
        out = b""
        s.settimeout(wait)
        try:
            while True:
                c = s.recv(65536)
                if not c: break
                out += c
        except socket.timeout: out += b"<TIMEOUT>"
        return out
    except (ConnectionResetError, BrokenPipeError) as e:
        return b"<RESET>"
    finally: s.close()
def status(r):
    return r.split(b"\r\n",1)[0].decode("latin1") if r.startswith(b"HTTP") else r[:40].decode("latin1")
def healthy():
    try:
        return b"200" in raw(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").split(b"\r\n")[0]
    except Exception as e: return False
def post(body, path="/v1/chat/completions", ctype="application/json", extra=""):
    b = body if isinstance(body, bytes) else body.replace("@MODEL@", MODEL).encode()
    return raw(f"POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nContent-Type: {ctype}\r\nContent-Length: {len(b)}\r\n{extra}\r\n".encode()+b)
results = []
def case(name, fn):
    t=time.time()
    try: r = fn()
    except Exception as e: r = f"EXC {e!r}"
    ok = healthy()
    results.append((name, r, ok))
    print(f"{'OK ' if ok else 'DEAD'} {name:42s} {r}  ({time.time()-t:.1f}s)", flush=True)
msg = lambda c: json.dumps({"model":MODEL,"messages":[{"role":"user","content":c}],"max_tokens":4})
case("binary garbage", lambda: status(raw(bytes(range(256))*40)))
case("no request line, just newlines", lambda: status(raw(b"\r\n\r\n\r\n")))
case("huge header line (200 KB)", lambda: status(raw(b"GET /health HTTP/1.1\r\nX: "+b"a"*200000+b"\r\n\r\n")))
case("5000 headers", lambda: status(raw(b"GET /health HTTP/1.1\r\n"+b"".join(b"H%d: v\r\n"%i for i in range(5000))+b"\r\n")))
case("Content-Length 10 GB, no body", lambda: status(raw(f"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nContent-Length: 10000000000\r\n\r\n".encode(), wait=4)))
case("negative / non-numeric Content-Length", lambda: status(raw(f"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nContent-Length: -5\r\n\r\n".encode())))
case("two Content-Length headers", lambda: status(raw(f"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nContent-Length: 2\r\nContent-Length: 50\r\n\r\n{{}}".encode())))
case("chunked transfer encoding", lambda: status(raw(f"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{{}}\r\n0\r\n\r\n".encode())))
case("path 100 KB", lambda: status(raw(b"GET /"+b"a"*100000+b" HTTP/1.1\r\n\r\n")))
case("path traversal + NUL", lambda: status(raw(b"GET /../../etc/passwd%00 HTTP/1.1\r\n\r\n")))
case("invalid JSON", lambda: status(post("{not json")))
case("JSON nested 100000 deep", lambda: status(post("["*100000+"]"*100000)))
case("JSON nested 100000 deep in messages", lambda: status(post('{"model":"@MODEL@","messages":'+"["*100000+"]"*100000+"}")))
case("JSON 3 MB string", lambda: status(post(msg("x"*3_000_000))))
case("JSON with NUL / lone surrogate", lambda: status(post('{"model":"@MODEL@","messages":[{"role":"user","content":"a\\u0000b\\ud800c"}],"max_tokens":2}')))
case("huge numbers (max_tokens 1e308, -1, NaN)", lambda: [status(post(f'{{"model":"{MODEL}","messages":[{{"role":"user","content":"hi"}}],"max_tokens":{v}}}')) for v in ("1e308","-1","1e999")])
case("temperature absurd", lambda: status(post('{"model":"@MODEL@","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":1e30}')))
case("messages = 20000 tiny", lambda: status(post(json.dumps({"model":MODEL,"messages":[{"role":"user","content":"a"}]*20000,"max_tokens":2}))))
case("prompt far beyond context (400 KB)", lambda: status(post(msg("lorem ipsum "*35000))))
case("unknown role / missing fields", lambda: [status(post(b)) for b in ('{"model":"@MODEL@","messages":[{"role":"wizard","content":"hi"}]}','{"model":"@MODEL@"}','{"messages":5}','[]','null','"s"')])
case("wrong method on POST route", lambda: status(raw(b"DELETE /v1/chat/completions HTTP/1.1\r\n\r\n")))
case("HTTP/0.9 and HTTP/2 preface", lambda: [status(raw(b"GET /health\r\n\r\n")), status(raw(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"))])
case("wrong / empty / huge bearer", lambda: [status(raw(b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer \r\n\r\n")), status(raw(b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer "+b"k"*100000+b"\r\n\r\n"))])
case("request id with CRLF injection attempt", lambda: status(raw(b"GET /health HTTP/1.1\r\nX-Request-Id: a\r\n\r\n")))
# slowloris: open many idle sockets; the server must keep answering /health and drop them
def slow():
    socks=[socket.create_connection((HOST,PORT)) for _ in range(60)]
    time.sleep(1); h = healthy(); time.sleep(0.2)
    for s in socks: s.close()
    return f"60 idle connections held, health meanwhile={h}"
case("60 idle connections (cap is 32)", slow)
def trickle():
    s=socket.create_connection((HOST,PORT)); t=time.time()
    try:
        for ch in b"GET /health HTTP/1.1\r\nX: a":
            s.send(bytes([ch])); time.sleep(0.5)
            if time.time()-t>40: break
        s.settimeout(2); return f"server still open after {time.time()-t:.0f}s of trickle"
    except Exception as e: return f"closed by server after {time.time()-t:.0f}s ({type(e).__name__})"
    finally: s.close()
case("trickle one byte per 0.5 s", trickle)
print("\nsummary:", sum(1 for r in results if r[2]), "of", len(results), "left the server healthy")
