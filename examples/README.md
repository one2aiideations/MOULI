# Examples

Small scripts that talk to a running `mouli-serve`. Each reads the same three settings:

```
export BASE=http://127.0.0.1:8080     # where the server listens
export KEY=sk-...                     # a key from `mouli-serve keygen`
export MODEL=Llama-3.2-1B-Instruct-Q4_K_M   # a file name (without .gguf) from your models folder
```

| File | Shows |
|---|---|
| `curl.sh` | health, models, a chat answer, a streamed answer, JSON mode, `stop` |
| `openai_python.py` | the official OpenAI Python client: chat, streaming, JSON mode, a function call and its result |
| `openai_node.mjs` | the same API from Node 18+ with plain `fetch` (no packages) |
| `agent.sh` | the governed agent: open a session, call a capability, chat, see an approval wait for a second person |
| `governed.sh` | a self-contained demo: two people, a delete that waits for the second person, a refused self-approval, and a tampered audit log that stops the server from starting. Needs `MODEL=file.gguf` (it is only listed, never asked) |

The server has a chat page of its own: open `$BASE/` in a browser. Examples that call a model were run against Llama-3.2-1B Q4_K_M; a small model sometimes answers in words where a larger one would call a function.
