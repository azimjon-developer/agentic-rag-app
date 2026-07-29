"use client";

import { useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const STEP_COLORS = {
  retrieve: "#3b82f6",
  grade_documents: "#a855f7",
  web_search: "#f59e0b",
  generate: "#22c55e",
  grade_generation: "#ec4899",
};

function stepColor(step) {
  const key = Object.keys(STEP_COLORS).find((k) => step.startsWith(k));
  return STEP_COLORS[key] || "#64748b";
}

function Pill({ text }) {
  return (
    <span
      style={{
        display: "inline-block",
        margin: "2px 6px 2px 0",
        padding: "3px 10px",
        borderRadius: 999,
        fontSize: 12,
        background: stepColor(text) + "22",
        border: `1px solid ${stepColor(text)}`,
        color: stepColor(text),
      }}
    >
      {text}
    </span>
  );
}

export default function Home() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [ingestStatus, setIngestStatus] = useState("");
  const fileRef = useRef(null);

  async function ingest() {
    const files = fileRef.current?.files;
    if (!files?.length) return;
    setIngestStatus("Ingesting…");
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    try {
      const r = await fetch(`${API}/ingest`, { method: "POST", body: fd });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || r.statusText);
      setIngestStatus(
        `Ingested ${data.chunks} chunks from ${data.files.join(", ")}` +
          (data.image_captions ? ` (${data.image_captions} image captions)` : "")
      );
    } catch (e) {
      setIngestStatus(`Ingest failed: ${e.message}`);
    }
  }

  async function ask(e) {
    e.preventDefault();
    const q = question.trim();
    if (!q || busy) return;
    setQuestion("");
    setBusy(true);
    setMessages((m) => [...m, { role: "user", text: q }]);
    try {
      const r = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail || r.statusText);
      setMessages((m) => [
        ...m,
        { role: "assistant", text: data.answer, steps: data.steps, sources: data.sources },
      ]);
    } catch (err) {
      setMessages((m) => [...m, { role: "assistant", text: `Error: ${err.message}` }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main style={{ maxWidth: 780, margin: "0 auto", padding: "24px 16px 120px" }}>
      <h1 style={{ fontSize: 22 }}>
        Adaptive Agentic RAG <span style={{ color: "#64748b", fontWeight: 400 }}>· LangGraph + Qdrant</span>
      </h1>

      <div style={{ background: "#161b22", borderRadius: 12, padding: 14, marginBottom: 20 }}>
        <input ref={fileRef} type="file" multiple accept=".pdf,.txt,.md" style={{ color: "#e6e6e6" }} />
        <button onClick={ingest} style={btn}>Ingest</button>
        <div style={{ fontSize: 13, color: "#94a3b8", marginTop: 6 }}>{ingestStatus}</div>
      </div>

      {messages.map((m, i) => (
        <div key={i} style={{ marginBottom: 18 }}>
          <div style={{ fontSize: 12, color: "#64748b", marginBottom: 4 }}>
            {m.role === "user" ? "You" : "Agent"}
          </div>
          {m.steps && (
            <div style={{ marginBottom: 6 }}>
              {m.steps.map((s, j) => <Pill key={j} text={s} />)}
            </div>
          )}
          <div
            style={{
              background: m.role === "user" ? "#1e2a3a" : "#161b22",
              borderRadius: 12,
              padding: "10px 14px",
              whiteSpace: "pre-wrap",
              lineHeight: 1.55,
            }}
          >
            {m.text}
          </div>
          {m.sources?.length > 0 && (
            <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 6 }}>
              Sources: {m.sources.join(" · ")}
            </div>
          )}
        </div>
      ))}
      {busy && <div style={{ color: "#64748b" }}>Agent is thinking… (retrieve → grade → generate)</div>}

      <form
        onSubmit={ask}
        style={{
          position: "fixed", bottom: 0, left: 0, right: 0,
          background: "#0e1117", borderTop: "1px solid #1f2937", padding: 12,
        }}
      >
        <div style={{ maxWidth: 780, margin: "0 auto", display: "flex", gap: 8 }}>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask about your documents…"
            style={{
              flex: 1, padding: "10px 14px", borderRadius: 10,
              border: "1px solid #1f2937", background: "#161b22", color: "#e6e6e6",
            }}
          />
          <button type="submit" disabled={busy} style={btn}>Ask</button>
        </div>
      </form>
    </main>
  );
}

const btn = {
  marginLeft: 8,
  padding: "8px 18px",
  borderRadius: 10,
  border: "none",
  background: "#2563eb",
  color: "white",
  cursor: "pointer",
};
