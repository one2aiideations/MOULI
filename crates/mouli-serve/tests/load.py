import sys, json, time, threading, urllib.request, urllib.error, collections
"""Steady load: N clients ask short questions for T seconds; prints status codes, tokens/s and latency.

    python3 load.py PORT KEYFILE CLIENTS SECONDS MODEL
"""
PORT, KEY, N, T, MODEL = int(sys.argv[1]), open(sys.argv[2]).read().strip(), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
stop = time.time()+T; codes = collections.Counter(); lat=[]; lock=threading.Lock(); toks=[0]
def worker(i):
    while time.time()<stop:
        body=json.dumps({"model":MODEL,"messages":[{"role":"user","content":f"Say a short fact about the number {i}."}],"max_tokens":24}).encode()
        req=urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",body,{"Authorization":"Bearer "+KEY,"Content-Type":"application/json"})
        t=time.time()
        try:
            with urllib.request.urlopen(req,timeout=120) as r:
                d=json.load(r); c=r.status; n=d.get("usage",{}).get("completion_tokens",0)
        except urllib.error.HTTPError as e: c=e.code; n=0
        except Exception as e: c=type(e).__name__; n=0
        with lock: codes[c]+=1; lat.append(time.time()-t); toks[0]+=n
ths=[threading.Thread(target=worker,args=(i,)) for i in range(N)]
[t.start() for t in ths]; [t.join() for t in ths]
lat.sort(); n=len(lat)
print(f"{N} clients for {T:.0f}s: {n} requests, codes {dict(codes)}, {toks[0]} tokens, {toks[0]/T:.1f} tok/s overall")
if n: print(f"latency p50 {lat[n//2]:.1f}s  p95 {lat[int(n*.95)]:.1f}s  max {lat[-1]:.1f}s")
