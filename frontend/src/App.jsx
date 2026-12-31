import { useEffect, useRef, useState } from "react";
import { API_BASE_URL, ApiError, health, transcribeClip } from "./api.js";
import Metrics from "./Metrics.jsx";
import HowItWorks from "./HowItWorks.jsx";
import { AiEmpty, AiStatus, Composer, useAiReply } from "./AiChat.jsx";
import { AudioLines, CircleAlert, Ear, MessageSquare, Mic, MoveHorizontal, Pencil, ScanFace, Smile, Square, Sun, X } from "lucide-react";

const MAX_SECONDS = 15;
// The backend rejects clips over 15.0 s (measured after conversion) and MediaRecorder adds a
// little on stop, so stop slightly early. The timer still counts toward 15 s.
const AUTO_STOP_SECONDS = 14.5;
const MIN_SECONDS = 0.5;
const HISTORY_SIZE = 5;
// Small or heavily compressed video costs a lot of lip-reading accuracy.
const VIDEO_BITS_PER_SECOND = 8_000_000;

const SpeechRecognition =
  typeof window !== "undefined" && (window.SpeechRecognition || window.webkitSpeechRecognition);

const TIPS = [
  [ScanFace, "Face the camera", "Keep your whole face in the frame."],
  [Sun, "Light in front", "A lamp or window in front of you, not behind."],
  [MoveHorizontal, "Arm's length", "About 50–70 cm from the camera."],
  [Smile, "Natural lip movement", "Speak normally, one short sentence at a time."],
];

const ERRORS = {
  no_face: ["I couldn't see your face", "Face the camera with your whole face in the frame and light in front of you, then try again."],
  bad_clip: ["That clip was too short or too long", `Record one sentence between ${MIN_SECONDS} and ${MAX_SECONDS} seconds.`],
  bad_video: ["The video couldn't be read", "Please record again. If it keeps happening, reload the page."],
  empty_video: ["Nothing was recorded", "Wait a moment after pressing Record before you start speaking."],
  model_not_ready: ["The lip-reading model isn't ready", "The backend is starting or the model is missing. Wait a few seconds and try again; if it persists, restart run_backend.ps1."],
  transcribe_failed: ["Something went wrong while reading your lips", "Please try again."],
  network: ["Can't reach the backend", `Make sure run_backend.ps1 is running and reachable at ${API_BASE_URL}.`],
  timeout: ["The backend took too long", "It may still be loading the model. Try again in a few seconds."],
  bad_history: ["Something went wrong sending the chat context", "Please try again."],
};

function friendlyError(e) {
  const code = e instanceof ApiError ? e.code : "server";
  const [title, hint] = ERRORS[code] || ["Something went wrong", "Please try again."];
  return { code, title, hint, detail: e.message };
}

function pickMimeType() {
  const types = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
  return types.find((t) => window.MediaRecorder?.isTypeSupported(t)) || "";
}

const norm = (s) => s.toLowerCase().replace(/[^a-z0-9' ]+/g, " ").replace(/\s+/g, " ").trim();

const QUESTION_START = /^(how|what|where|when|why|who|which|can|could|would|will|shall|should|do|does|did|is|are|am|was|were|have|has|may)\b/;

/** "can i have some water" -> "Can I have some water?" (for n-best guesses picked by hand). */
function toSentence(guess) {
  let s = norm(guess).replace(/\bi\b/g, "I").replace(/\bi'(m|ll|d|ve)\b/g, "I'$1");
  if (!s) return guess;
  s = s[0].toUpperCase() + s.slice(1);
  return s + (QUESTION_START.test(norm(guess)) ? "?" : ".");
}

const fmt = (s) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

let nextId = 1;

export default function App() {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const recognitionRef = useRef(null);
  const messagesRef = useRef([]);
  const chatEndRef = useRef(null);
  const startedAtRef = useRef(0);

  const [tab, setTab] = useState("live"); // "live" | "metrics" | "how"
  const [camError, setCamError] = useState("");
  const [phase, setPhase] = useState("idle"); // idle | recording | reading
  const [elapsed, setElapsed] = useState(0);
  const [listening, setListening] = useState(false);
  const [interim, setInterim] = useState("");
  // Two separate conversations. Lip reading adds to whichever one is open; switching is
  // locked while recording, reading or listening so a sentence can't land in the wrong one.
  const [chatWith, setChatWith] = useState("person"); // person | ai
  const [personMessages, setPersonMessages] = useState([]);
  const [aiMessages, setAiMessages] = useState([]);
  const withAi = chatWith === "ai";
  const messages = withAi ? aiMessages : personMessages;
  const setMessages = withAi ? setAiMessages : setPersonMessages;
  const ai = useAiReply(aiMessages, setAiMessages, () => nextId++);
  const [undone, setUndone] = useState(null); // last message taken back with Edit
  const [error, setError] = useState(null); // {code,title,hint,detail}
  const [backend, setBackend] = useState("checking"); // checking | real | mock | offline

  messagesRef.current = messages;

  // Camera
  useEffect(() => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError("This browser can't use the camera. Use Chrome or Edge.");
      return;
    }
    navigator.mediaDevices
      .getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false })
      .then((stream) => {
        streamRef.current = stream;
        if (videoRef.current) videoRef.current.srcObject = stream;
      })
      .catch((e) =>
        setCamError(
          e.name === "NotAllowedError"
            ? "Camera access is blocked. Allow the camera in the address bar, then reload."
            : e.name === "NotFoundError"
              ? "No camera found. Plug one in and reload."
              : `Camera unavailable: ${e.message}`
        )
      );
    return () => streamRef.current?.getTracks().forEach((t) => t.stop());
  }, []);

  // Backend status pill
  useEffect(() => {
    let alive = true;
    const check = async () => {
      const h = await health();
      if (alive) setBackend(!h ? "offline" : h.mock ? "mock" : "real");
    };
    check();
    const id = setInterval(check, 10_000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  // Timer for recording (with auto-stop) and for the "Reading lips..." wait
  useEffect(() => {
    if (phase === "idle") return;
    startedAtRef.current = performance.now();
    setElapsed(0);
    const id = setInterval(() => {
      const s = (performance.now() - startedAtRef.current) / 1000;
      setElapsed(s);
      if (phase === "recording" && s >= AUTO_STOP_SECONDS) stopRecording();
    }, 100);
    return () => clearInterval(id);
  }, [phase]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, phase, interim, ai.thinking, ai.error]);

  function history() {
    return messagesRef.current.slice(-HISTORY_SIZE).map((m) => m.text);
  }

  function startRecording() {
    if (!streamRef.current || phase !== "idle") return;
    setError(null);
    chunksRef.current = [];
    const mimeType = pickMimeType();
    // The stream itself is not mirrored; only the <video> preview is (CSS). The backend gets real orientation.
    const rec = new MediaRecorder(streamRef.current, { ...(mimeType && { mimeType }), videoBitsPerSecond: VIDEO_BITS_PER_SECOND });
    rec.ondataavailable = (e) => e.data.size && chunksRef.current.push(e.data);
    rec.onstop = () => {
      const seconds = (performance.now() - rec.startedAt) / 1000;
      const blob = new Blob(chunksRef.current, { type: rec.mimeType || "video/webm" });
      if (seconds < MIN_SECONDS) {
        setPhase("idle");
        setError({ code: "bad_clip", title: "That was too short", hint: "Hold Record for the whole sentence (at least half a second).", detail: `${seconds.toFixed(2)} s` });
        return;
      }
      send(blob);
    };
    rec.startedAt = performance.now();
    rec.start();
    recorderRef.current = rec;
    setPhase("recording");
  }

  function stopRecording() {
    const rec = recorderRef.current;
    if (rec && rec.state === "recording") {
      setPhase("reading");
      rec.stop();
    }
  }

  async function send(blob) {
    setPhase("reading");
    const t0 = performance.now();
    try {
      const r = await transcribeClip(blob, history());
      // corrected === raw means the LLM step was skipped or failed (backend falls back to
      // nbest[0]); still show it as a proper sentence.
      const corrected = r.corrected === r.raw ? toSentence(r.raw) : r.corrected;
      const msg = {
        id: nextId++,
        from: "me",
        text: corrected,
        corrected,
        raw: r.raw,
        nbest: r.nbest,
        modelTime: r.time_taken,
        totalTime: (performance.now() - t0) / 1000,
      };
      setMessages((m) => [...m, msg]);
    } catch (e) {
      setError(friendlyError(e));
    } finally {
      setPhase("idle");
    }
  }

  function pickGuess(id, sentence) {
    setMessages((ms) => ms.map((m) => (m.id === id ? { ...m, text: sentence } : m)));
  }

  // Correcting a sentence in the AI chat makes the AI answer the corrected one instead.
  function pickAiGuess(id, sentence) {
    setAiMessages((ms) => {
      const i = ms.findIndex((m) => m.id === id);
      return i < 0 ? ms : [...ms.slice(0, i), { ...ms[i], text: sentence }];
    });
  }

  // Edit: take my latest message back so it can be recorded (or typed) again. In the AI chat its
  // answer goes too; in the Person chat what the other person said stays.
  function undoLast(m) {
    const i = messages.indexOf(m);
    const rest = withAi ? messages.slice(0, i) : messages.filter((x) => x !== m);
    setError(null);
    setUndone({ id: m.id, text: m.text, before: messages, rest });
    setMessages(rest);
  }

  function toggleListen() {
    if (!SpeechRecognition) return;
    if (listening) {
      recognitionRef.current?.stop();
      return;
    }
    setError(null);
    const rec = new SpeechRecognition();
    rec.lang = "en-US";
    rec.interimResults = true;
    rec.continuous = false;
    rec.onresult = (e) => {
      let finalText = "";
      let interimText = "";
      for (const r of e.results) (r.isFinal ? (finalText += r[0].transcript) : (interimText += r[0].transcript));
      setInterim(interimText);
      finalText = finalText.trim();
      if (finalText) {
        const text = finalText[0].toUpperCase() + finalText.slice(1);
        setMessages((m) => [...m, { id: nextId++, from: "them", text }]);
        setInterim("");
      }
    };
    rec.onerror = (e) => {
      const hints = {
        "no-speech": "I didn't hear anything. Press Listen and speak.",
        "not-allowed": "Microphone access is blocked. Allow the microphone in the address bar.",
        "audio-capture": "No microphone found.",
        network: "Speech recognition needs an internet connection.",
      };
      if (e.error !== "aborted") {
        setError({ code: "listen", title: "Listening failed", hint: hints[e.error] || "Please try again.", detail: e.error });
      }
    };
    rec.onend = () => {
      setListening(false);
      setInterim("");
    };
    rec.start();
    recognitionRef.current = rec;
    setListening(true);
  }

  const recording = phase === "recording";
  const reading = phase === "reading";
  const busy = phase !== "idle" || listening;
  const lastMine = messages.findLast((m) => m.from === "me")?.id;
  // Only while this conversation is exactly as Edit left it; any new message ends it.
  const redo = undone?.rest === messages ? undone : null;

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span className="brand-mark" aria-hidden="true"><AudioLines /></span>
          <h1>VocaSight</h1>
          <span className="tagline">Lip reading → text → speech</span>
        </div>
        <span className={`pill ${backend}`} title={API_BASE_URL}>
          <span className="pill-dot" aria-hidden="true" />
          {{ checking: "Connecting…", real: "Lip-reading model online", mock: "Mock backend", offline: "Backend offline" }[backend]}
        </span>
      </header>

      <nav className="tabs" role="tablist" aria-label="View">
        <button role="tab" id="tab-live" aria-selected={tab === "live"} aria-controls="panel-live" className={tab === "live" ? "active" : ""} onClick={() => setTab("live")}>Lip reading</button>
        <button role="tab" id="tab-metrics" aria-selected={tab === "metrics"} aria-controls="panel-metrics" className={tab === "metrics" ? "active" : ""} onClick={() => setTab("metrics")}>Metrics &amp; comparison</button>
        <button role="tab" id="tab-how" aria-selected={tab === "how"} aria-controls="panel-how" className={tab === "how" ? "active" : ""} onClick={() => setTab("how")}>How it works</button>
      </nav>

      {tab === "metrics" && <div id="panel-metrics" role="tabpanel" aria-labelledby="tab-metrics"><Metrics /></div>}
      {tab === "how" && <div id="panel-how" role="tabpanel" aria-labelledby="tab-how"><HowItWorks /></div>}

      {/* Kept mounted while hidden so the camera stream and chat survive a tab switch. */}
      <main id="panel-live" role="tabpanel" aria-labelledby="tab-live" hidden={tab !== "live"}>
        <section className="left">
          <div className={`camera ${recording ? "is-recording" : ""}`}>
            {camError ? (
              <div className="cam-error">{camError}</div>
            ) : (
              <video ref={videoRef} autoPlay playsInline muted />
            )}
            {recording && (
              <div className="rec-badge">
                <span className="dot" /> REC {fmt(elapsed)} / {fmt(MAX_SECONDS)}
              </div>
            )}
            {recording && (
              <div className="progress">
                <div style={{ width: `${Math.min(100, (elapsed / MAX_SECONDS) * 100)}%` }} />
              </div>
            )}
            {reading && (
              <div className="reading-overlay">
                <div className="spinner" />
                <div className="reading-title">Reading lips…</div>
                <div className="reading-sub">{elapsed.toFixed(0)} s · usually about 8 s</div>
              </div>
            )}
          </div>

          <div className="controls">
            <button
              className={`record ${recording ? "stop" : ""}`}
              onClick={recording ? stopRecording : startRecording}
              disabled={!!camError || reading}
            >
              {recording ? <Square aria-hidden="true" /> : <Mic aria-hidden="true" />}
              {recording ? "Stop" : reading ? "Reading lips…" : "Record"}
            </button>
            <button
              className={`listen ${listening ? "on" : ""}`}
              onClick={toggleListen}
              disabled={!SpeechRecognition || recording || withAi}
              title={withAi ? "Listen is for talking with a person" : SpeechRecognition ? "The other person speaks; their words appear in the chat" : "Speech recognition needs Chrome or Edge"}
            >
              <Ear aria-hidden="true" />
              {listening ? "Listening… (tap to stop)" : "Listen"}
            </button>
          </div>

          {error && (
            <div className="error" role="alert">
              <CircleAlert className="error-icon" aria-hidden="true" />
              <div className="error-body">
                <strong>{error.title}</strong>
                <p>{error.hint}</p>
                {error.detail && <small>{error.detail}</small>}
              </div>
              <button className="close" onClick={() => setError(null)} aria-label="Dismiss"><X aria-hidden="true" /></button>
            </div>
          )}

          <ul className="tips">
            {TIPS.map(([Icon, title, text]) => (
              <li key={title}>
                <span className="icon"><Icon aria-hidden="true" /></span>
                <span><strong>{title}.</strong> {text}</span>
              </li>
            ))}
          </ul>
        </section>

        <section className="chat" aria-live="polite">
          <div className="chat-head">
            <h2 className="chat-title">Conversation</h2>
            {withAi && messages.length > 0 && (
              <button className="chat-clear" onClick={() => setAiMessages([])} disabled={busy}>New chat</button>
            )}
            <div className="chat-switch" role="group" aria-label="Talk with">
              {[["person", "Person"], ["ai", "AI"]].map(([key, label]) => (
                <button key={key} aria-pressed={chatWith === key} onClick={() => setChatWith(key)} disabled={busy}>{label}</button>
              ))}
            </div>
          </div>
          {withAi && messages.length === 0 && !reading && !redo && <AiEmpty />}
          {!withAi && messages.length === 0 && !reading && !interim && !redo && (
            <div className="empty">
              <MessageSquare className="empty-icon" aria-hidden="true" />
              <p><strong>Press Record</strong>, say one short sentence, then press Stop.</p>
              <p>The other person can press <strong>Listen</strong> to reply by voice.</p>
            </div>
          )}

          {messages.map((m) =>
            m.from === "me" ? (
              // AI chat: only the latest sentence can be corrected, so earlier answers stay valid.
              <div key={m.id} className="mine">
                {m.typed ? (
                  <div className="msg me"><div className="text">{m.text}</div></div>
                ) : (
                  <MyMessage m={withAi && m.id !== lastMine ? { ...m, corrected: m.text, nbest: [] } : m} onPick={withAi ? pickAiGuess : pickGuess} />
                )}
                {m.id === lastMine && (
                  <button className="edit-btn" onClick={() => undoLast(m)} disabled={busy} title="Take this back and record it again">
                    <Pencil aria-hidden="true" /> Edit
                  </button>
                )}
              </div>
            ) : (
              <div key={m.id} className="msg them">
                <div className="who">{m.from === "ai" ? "AI" : "Heard"}</div>
                <div className="text">{m.text}</div>
              </div>
            )
          )}

          {interim && (
            <div className="msg them pending">
              <div className="who">Listening…</div>
              <div className="text">{interim}</div>
            </div>
          )}
          {reading && (
            <div className="msg me pending">
              <div className="typing"><span /><span /><span /></div>
              <div className="raw">Reading lips…</div>
            </div>
          )}
          {withAi && !reading && <AiStatus ai={ai} />}
          {redo && !reading && (
            <div className="redo">
              <span><strong>Press Record</strong> to say it again, or fix the text below.</span>
              <button className="chip" onClick={() => setMessages(redo.before)} disabled={busy}>Put it back</button>
            </div>
          )}
          <Composer
            key={`${chatWith}-${redo?.id ?? ""}`}
            initialText={redo?.text}
            disabled={busy || (withAi && ai.thinking)}
            onSend={(text) => setMessages((ms) => [...ms, { id: nextId++, from: "me", typed: true, text }])}
          />
          <div ref={chatEndRef} />
        </section>
      </main>
    </div>
  );
}

function MyMessage({ m, onPick }) {
  // Alternatives: the LLM's sentence plus every n-best guess, minus what's shown now.
  const seen = new Set([norm(m.text)]);
  const options = [];
  for (const [label, sentence] of [[m.corrected, m.corrected], ...m.nbest.map((g) => [g, toSentence(g)])]) {
    const key = norm(sentence);
    if (key && !seen.has(key)) {
      seen.add(key);
      options.push([label, sentence]);
    }
  }
  return (
    <div className="msg me">
      <div className="text big">{m.text}</div>
      <div className="raw">lip-read: “{m.raw}”</div>
      {options.length > 0 && (
        <div className="chips">
          <span className="chips-label">Did you mean:</span>
          {options.map(([label, sentence]) => (
            <button key={label} className="chip" onClick={() => onPick(m.id, sentence)} title="Use this instead">
              {label}
            </button>
          ))}
        </div>
      )}
      <div className="meta">
        <span>model {m.modelTime.toFixed(1)} s · total {m.totalTime.toFixed(1)} s</span>
      </div>
    </div>
  );
}
