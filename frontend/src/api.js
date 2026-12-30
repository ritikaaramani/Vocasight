// Contract: docs/api.md
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const TIMEOUT_MS = 60_000; // model inference is ~6-8 s; leave room for a cold start

/** Error with the API's `code` (docs/api.md) or "network" / "timeout" / "server". */
export class ApiError extends Error {
  constructor(code, message, status = 0) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

/** POST /transcribe. Resolves to { raw, nbest, corrected, time_taken }. Throws ApiError. */
export async function transcribeClip(blob, history = []) {
  const form = new FormData();
  const ext = blob.type.includes("mp4") ? "mp4" : "webm";
  form.append("video", blob, `clip.${ext}`);
  form.append("history", JSON.stringify(history));

  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  let res;
  try {
    res = await fetch(`${API_BASE_URL}/transcribe`, { method: "POST", body: form, signal: ctrl.signal });
  } catch (e) {
    if (e.name === "AbortError") throw new ApiError("timeout", "The server took too long to answer.");
    throw new ApiError("network", `Cannot reach ${API_BASE_URL}`);
  } finally {
    clearTimeout(timer);
  }

  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const err = data?.error;
    throw new ApiError(err?.code || "server", err?.message || `Request failed (${res.status})`, res.status);
  }
  return { ...data, nbest: Array.isArray(data.nbest) && data.nbest.length ? data.nbest : [data.raw] };
}

/** GET /health -> { status, mock } or null if the backend is unreachable. */
export async function health() {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, { signal: AbortSignal.timeout(3000) });
    return res.ok ? await res.json() : null;
  } catch {
    return null;
  }
}

/** POST /chat. messages: [{ role: "user" | "assistant", content }]. Resolves to the reply text. Throws ApiError. */
export async function askAi(messages, signal) {
  let res;
  try {
    res = await fetch(`${API_BASE_URL}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages }),
      signal: AbortSignal.any([signal, AbortSignal.timeout(30_000)]),
    });
  } catch (e) {
    if (e.name === "TimeoutError") throw new ApiError("ai_timeout", "The AI took too long to answer.");
    throw new ApiError("network", `Cannot reach ${API_BASE_URL}`);
  }
  const data = await res.json().catch(() => null);
  if (!res.ok || !data?.reply) {
    throw new ApiError(data?.error?.code || "server", data?.error?.message || `Request failed (${res.status})`, res.status);
  }
  return data.reply;
}
