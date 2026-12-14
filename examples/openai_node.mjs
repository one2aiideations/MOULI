// The OpenAI-style API from Node 18+ with plain fetch (no packages).
//   BASE=http://127.0.0.1:8080 KEY=sk-... MODEL=Llama-3.2-1B-Instruct-Q4_K_M node openai_node.mjs
const base = process.env.BASE ?? "http://127.0.0.1:8080";
const headers = { Authorization: `Bearer ${process.env.KEY}`, "Content-Type": "application/json" };
const model = process.env.MODEL;

const answer = await (await fetch(`${base}/v1/chat/completions`, {
  method: "POST", headers,
  body: JSON.stringify({ model, messages: [{ role: "user", content: "Name the capital of France in one word." }], max_tokens: 16, temperature: 0 }),
})).json();
console.log("answer:", answer.choices[0].message.content, "| tokens:", answer.usage.total_tokens);

// Streaming: server-sent events, one "data: {...}" line per piece, ending with "data: [DONE]".
const res = await fetch(`${base}/v1/chat/completions`, {
  method: "POST", headers,
  body: JSON.stringify({ model, stream: true, messages: [{ role: "user", content: "Name three fruits." }], max_tokens: 40 }),
});
const dec = new TextDecoder();
let buf = "";
process.stdout.write("stream: ");
for await (const part of res.body) {
  buf += dec.decode(part, { stream: true });
  let i;
  while ((i = buf.indexOf("\n\n")) >= 0) {
    const line = buf.slice(0, i).trim();
    buf = buf.slice(i + 2);
    if (!line.startsWith("data:") || line.includes("[DONE]")) continue;
    process.stdout.write(JSON.parse(line.slice(5)).choices?.[0]?.delta?.content ?? "");
  }
}
console.log();
