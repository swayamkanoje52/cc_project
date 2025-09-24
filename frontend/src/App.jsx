import React from "react";
import { createRoot } from "react-dom/client";
import { useEffect, useMemo, useState } from "react";

const getStored = (k, d = "") => window.localStorage.getItem(k) ?? d;
const setStored = (k, v) => window.localStorage.setItem(k, v);

function App() {
  const [apiBase, setApiBase] = useState(getStored("API_BASE", ""));
  const [mode, setMode] = useState(getStored("MODE", "sentiment")); // sentiment | summarize | image | caption
  const [health, setHealth] = useState(null);

  // Sentiment
  const [text, setText] = useState("I love this project but the docs are confusing.");
  const [explain, setExplain] = useState(true);
  const [sentResult, setSentResult] = useState(null);

  // Summarize
  const [sumText, setSumText] = useState("Serverless APIs with HF Inference make demos fast and cost-safe. This paragraph will be summarized.");
  const [maxLen, setMaxLen] = useState(160);
  const [minLen, setMinLen] = useState(40);
  const [sumResult, setSumResult] = useState(null);

  // Image classify
  const [imgFile, setImgFile] = useState(null);
  const [imgPreview, setImgPreview] = useState("");
  const [imgTop, setImgTop] = useState(null);

  // Image caption
  const [capFile, setCapFile] = useState(null);
  const [capPreview, setCapPreview] = useState("");
  const [capResult, setCapResult] = useState(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => setStored("API_BASE", apiBase), [apiBase]);
  useEffect(() => setStored("MODE", mode), [mode]);

  const api = useMemo(() => apiBase?.replace(/\/$/, "") || "", [apiBase]);

  async function ping() {
    setError(""); setHealth(null);
    try {
      const r = await fetch(`${api}/health`);
      setHealth(await r.json());
    } catch (e) { setError(String(e)); }
  }

  async function analyzeSentiment() {
    if (!api) return setError("Set API Base URL first");
    setBusy(true); setError(""); setSentResult(null);
    try {
      const r = await fetch(`${api}/v1/predict/sentiment`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, explain }),
      });
      setSentResult(await r.json());
    } catch (e) { setError(String(e)); } finally { setBusy(false); }
  }

  async function doSummarize() {
    if (!api) return setError("Set API Base URL first");
    setBusy(true); setError(""); setSumResult(null);
    try {
      const r = await fetch(`${api}/v1/predict/summarize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: sumText, max_len: Number(maxLen), min_len: Number(minLen) }),
      });
      setSumResult(await r.json());
    } catch (e) { setError(String(e)); } finally { setBusy(false); }
  }

  function onPickImage(e) {
    const f = e.target.files?.[0];
    setImgFile(f || null);
    setImgTop(null);
    if (f) {
      const fr = new FileReader();
      fr.onload = () => setImgPreview(fr.result); // data URL
      fr.readAsDataURL(f);
    } else {
      setImgPreview("");
    }
  }

  async function classifyImage() {
    if (!api) return setError("Set API Base URL first");
    if (!imgPreview) return setError("Choose an image first");
    setBusy(true); setError(""); setImgTop(null);
    try {
      const r = await fetch(`${api}/v1/predict/image`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_base64: imgPreview, top_k: 3 }),
      });
      setImgTop(await r.json());
    } catch (e) { setError(String(e)); } finally { setBusy(false); }
  }

  function onPickCaption(e) {
    const f = e.target.files?.[0];
    setCapFile(f || null);
    setCapResult(null);
    if (f) {
      const fr = new FileReader();
      fr.onload = () => setCapPreview(fr.result);
      fr.readAsDataURL(f);
    } else {
      setCapPreview("");
    }
  }

  async function doCaption() {
    if (!api) return setError("Set API Base URL first");
    if (!capPreview) return setError("Choose an image first");
    setBusy(true); setError(""); setCapResult(null);
    try {
      const r = await fetch(`${api}/v1/predict/caption`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_base64: capPreview }),
      });
      setCapResult(await r.json());
    } catch (e) { setError(String(e)); } finally { setBusy(false); }
  }

  const tabBtn = (id, label) => (
    <button
      onClick={() => setMode(id)}
      style={{
        padding: "10px 14px",
        borderRadius: 999,
        border: mode === id ? "0" : "1px solid #cbd5e1",
        background: mode === id ? "#0ea5b7" : "white",
        color: mode === id ? "white" : "#0f172a",
        cursor: "pointer",
      }}
    >{label}</button>
  );

  return (
    <div style={{ fontFamily: "ui-sans-serif, system-ui, Arial", maxWidth: 900, margin: "40px auto", padding: "0 16px" }}>
      <h1 style={{ margin: 0 }}>AI Model Hosting — Demo</h1>
      <p style={{ color: "#475569" }}>Health check + Sentiment / Summarize / Image / Caption via HF Inference.</p>

      <label style={{ display: "block", marginTop: 16, fontWeight: 600 }}>API Base URL</label>
      <input
        placeholder="https://<api-id>.execute-api.us-east-1.amazonaws.com"
        value={apiBase}
        onChange={(e) => setApiBase(e.target.value)}
        style={{ width: "100%", padding: 10, border: "1px solid #cbd5e1", borderRadius: 8 }}
      />
      <div style={{ display: "flex", gap: 8, marginTop: 10, flexWrap: "wrap" }}>
        <button onClick={ping} style={{ padding: "10px 14px", borderRadius: 8, border: "1px solid #0ea5b7", background: "white", cursor: "pointer" }}>
          Ping /health
        </button>
        {tabBtn("sentiment", "Sentiment")}
        {tabBtn("summarize", "Summarize")}
        {tabBtn("image", "Image")}
        {tabBtn("caption", "Caption")}
      </div>

      {health && (
        <pre style={{ background: "#f8fafc", padding: 12, borderRadius: 8, marginTop: 10, overflow: "auto" }}>
{JSON.stringify(health, null, 2)}
        </pre>
      )}

      {mode === "sentiment" && (
        <section style={{ marginTop: 24 }}>
          <label style={{ display: "block", fontWeight: 600 }}>Text</label>
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={5}
            style={{ width: "100%", padding: 10, border: "1px solid #cbd5e1", borderRadius: 8 }} />
          <label style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 8 }}>
            <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
            Include top-word explanations (slower)
          </label>
          <button disabled={busy} onClick={analyzeSentiment}
            style={{ marginTop: 12, padding: "10px 14px", borderRadius: 8, border: 0, background: busy ? "#94a3b8" : "#0ea5b7", color: "white", cursor: busy ? "default" : "pointer" }}>
            {busy ? "Analyzing…" : "Analyze Sentiment"}
          </button>

          {sentResult && (
            <div style={{ marginTop: 16 }}>
              <h3 style={{ marginBottom: 6 }}>Result</h3>
              <pre style={{ background: "#f8fafc", padding: 12, borderRadius: 8, overflow: "auto" }}>
{JSON.stringify(sentResult, null, 2)}
              </pre>
            </div>
          )}
        </section>
      )}

      {mode === "summarize" && (
        <section style={{ marginTop: 24 }}>
          <label style={{ display: "block", fontWeight: 600 }}>Text to Summarize</label>
          <textarea value={sumText} onChange={(e) => setSumText(e.target.value)} rows={8}
            style={{ width: "100%", padding: 10, border: "1px solid #cbd5e1", borderRadius: 8 }} />
          <div style={{ display: "flex", gap: 12, marginTop: 8 }}>
            <label>max_len <input type="number" min={50} max={400} value={maxLen} onChange={(e)=>setMaxLen(e.target.value)} style={{ width: 90, marginLeft: 6 }}/></label>
            <label>min_len <input type="number" min={10} max={200} value={minLen} onChange={(e)=>setMinLen(e.target.value)} style={{ width: 90, marginLeft: 6 }}/></label>
          </div>
          <button disabled={busy} onClick={doSummarize}
            style={{ marginTop: 12, padding: "10px 14px", borderRadius: 8, border: 0, background: busy ? "#94a3b8" : "#0ea5b7", color: "white", cursor: busy ? "default" : "pointer" }}>
            {busy ? "Summarizing…" : "Summarize"}
          </button>

          {sumResult && (
            <div style={{ marginTop: 16 }}>
              <h3 style={{ marginBottom: 6 }}>Summary</h3>
              <pre style={{ background: "#f8fafc", padding: 12, borderRadius: 8, overflow: "auto" }}>
{JSON.stringify(sumResult, null, 2)}
              </pre>
            </div>
          )}
        </section>
      )}

      {mode === "image" && (
        <section style={{ marginTop: 24 }}>
          <label style={{ display: "block", fontWeight: 600 }}>Choose an image</label>
          <input type="file" accept="image/*" onChange={onPickImage} />
          {imgPreview && (
            <div style={{ marginTop: 12, display: "flex", gap: 16, alignItems: "center" }}>
              <img src={imgPreview} alt="preview" style={{ maxWidth: 240, borderRadius: 8, border: "1px solid #e5e7eb" }} />
              <button disabled={busy} onClick={classifyImage}
                style={{ padding: "10px 14px", borderRadius: 8, border: 0, background: busy ? "#94a3b8" : "#0ea5b7", color: "white", cursor: busy ? "default" : "pointer" }}>
                {busy ? "Classifying…" : "Classify Image"}
              </button>
            </div>
          )}
          {imgTop && (
            <div style={{ marginTop: 16 }}>
              <h3 style={{ marginBottom: 6 }}>Top predictions</h3>
              {imgTop?.top?.[0]?.score < 0.5 ? (
                <div style={{ padding: 12, background: "#fff7ed", border: "1px solid #fed7aa", borderRadius: 8, marginBottom: 8 }}>
                  The model is unsure (top score {imgTop.top[0].score}). Cartoons or abstract images can confuse ImageNet classifiers.
                </div>
              ) : null}
              <pre style={{ background: "#f8fafc", padding: 12, borderRadius: 8, overflow: "auto" }}>
{JSON.stringify(imgTop, null, 2)}
              </pre>
            </div>
          )}
        </section>
      )}

      {mode === "caption" && (
        <section style={{ marginTop: 24 }}>
          <label style={{ display: "block", fontWeight: 600 }}>Choose an image</label>
          <input type="file" accept="image/*" onChange={onPickCaption} />
          {capPreview && (
            <div style={{ marginTop: 12, display: "flex", gap: 16, alignItems: "center" }}>
              <img src={capPreview} alt="preview" style={{ maxWidth: 240, borderRadius: 8, border: "1px solid #e5e7eb" }} />
              <button disabled={busy} onClick={doCaption}
                style={{ padding: "10px 14px", borderRadius: 8, border: 0, background: busy ? "#94a3b8" : "#0ea5b7", color: "white", cursor: busy ? "default" : "pointer" }}>
                {busy ? "Captioning…" : "Generate Caption"}
              </button>
            </div>
          )}
          {capResult && (
            <div style={{ marginTop: 16 }}>
              <h3 style={{ marginBottom: 6 }}>Caption</h3>
              <pre style={{ background: "#f8fafc", padding: 12, borderRadius: 8, overflow: "auto" }}>
{JSON.stringify(capResult, null, 2)}
              </pre>
            </div>
          )}
        </section>
      )}

      {error && <div style={{ marginTop: 12, color: "#b91c1c" }}>{error}</div>}

      <footer style={{ marginTop: 32, fontSize: 12, color: "#64748b" }}>
        Tip: Save the API base; it persists in localStorage.
      </footer>
    </div>
  );
}

const root = createRoot(document.getElementById("root"));
root.render(<App />);
