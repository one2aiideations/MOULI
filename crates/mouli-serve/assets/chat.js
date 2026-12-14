"use strict";
const $ = (id) => document.getElementById(id);
const log = $("log"), box = $("box"), keyIn = $("key"), modelSel = $("model"), status = $("status");
let history = [], busy = false, abort = null;

keyIn.value = sessionStorage.getItem("mouli-key") || "";

function bubble(role, text) {
  const d = document.createElement("div");
  d.className = "msg " + role;
  const who = document.createElement("b");
  who.textContent = role === "user" ? "You" : "Model";
  const body = document.createElement("div");
  body.className = "text";
  body.textContent = text; // text only: model output is never parsed as HTML
  d.append(who, body);
  log.append(d);
  log.scrollTop = log.scrollHeight;
  return body;
}

function note(text) {
  status.textContent = text;
}

async function api(path, init) {
  const key = keyIn.value.trim();
  const r = await fetch(path, Object.assign({ headers: { Authorization: "Bearer " + key, "Content-Type": "application/json" } }, init));
  if (!r.ok) {
    let m = r.status + " " + r.statusText;
    try { m = (await r.json()).error.message || m; } catch (_) {}
    throw new Error(m);
  }
  return r;
}

async function loadModels() {
  sessionStorage.setItem("mouli-key", keyIn.value.trim());
  modelSel.textContent = "";
  try {
    const list = (await (await api("/v1/models")).json()).data;
    for (const m of list) {
      const o = document.createElement("option");
      o.value = o.textContent = m.id;
      modelSel.append(o);
    }
    note(list.length ? "Connected." : "No model is loaded on the server.");
  } catch (e) {
    note("Could not list models: " + e.message);
  }
}

async function send() {
  const text = box.value.trim();
  if (!text || busy) return;
  box.value = "";
  history.push({ role: "user", content: text });
  bubble("user", text);
  const out = bubble("assistant", "");
  busy = true;
  $("send").textContent = "Stop";
  abort = new AbortController();
  let answer = "";
  try {
    const r = await api("/v1/chat/completions", {
      method: "POST",
      signal: abort.signal,
      body: JSON.stringify({ model: modelSel.value || undefined, messages: history, stream: true, stream_options: { include_usage: true }, max_tokens: Number($("max").value) || 256, temperature: Number($("temp").value) }),
    });
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 2);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") continue;
        const j = JSON.parse(data);
        if (j.error) throw new Error(j.error.message);
        if (j.usage) note(j.usage.prompt_tokens + " tokens in, " + j.usage.completion_tokens + " out");
        const delta = j.choices && j.choices[0] && j.choices[0].delta;
        if (delta && delta.content) {
          answer += delta.content;
          out.textContent = answer;
          log.scrollTop = log.scrollHeight;
        }
      }
    }
  } catch (e) {
    if (e.name !== "AbortError") note("Error: " + e.message);
  }
  if (answer) history.push({ role: "assistant", content: answer });
  else history.pop(); // nothing came back: let the question be asked again
  busy = false;
  abort = null;
  $("send").textContent = "Send";
}

$("send").onclick = () => (busy ? abort && abort.abort() : send());
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!busy) send(); }
});
$("connect").onclick = loadModels;
$("clear").onclick = () => { history = []; log.textContent = ""; note(""); };
loadModels(); // with --no-auth no key is needed
