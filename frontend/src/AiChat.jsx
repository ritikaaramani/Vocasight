import { useEffect, useState } from "react";
import { CircleAlert, SendHorizontal, Sparkles } from "lucide-react";
import { ApiError, askAi } from "./api.js";

const CONTEXT_SIZE = 20; // messages sent with each question

const AI_ERRORS = {
  ai_not_configured: "The AI isn't set up. Add a valid LLM_API_KEY to the .env file and restart the backend.",
  ai_busy: "The AI has reached its usage limit. Wait a minute and try again.",
  ai_timeout: "The AI took too long to answer.",
  network: "Can't reach the backend. Check that it's running.",
};

/**
 * Answers the AI conversation: whenever its last message is from the user, ask the AI and
 * append the reply. It only looks at the finished text, not at how it was entered.
 */
export function useAiReply(messages, setMessages, makeId) {
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const last = messages[messages.length - 1];
  const waiting = last?.from === "me";

  useEffect(() => {
    setError("");
    if (!waiting) return;
    const ctrl = new AbortController();
    // Deferred so React StrictMode's double mount in dev doesn't send two requests.
    const timer = setTimeout(async () => {
      try {
        const reply = await askAi(
          messages.slice(-CONTEXT_SIZE).map((m) => ({ role: m.from === "me" ? "user" : "assistant", content: m.text })),
          ctrl.signal
        );
        if (!ctrl.signal.aborted) setMessages((ms) => [...ms, { id: makeId(), from: "ai", text: reply }]);
      } catch (e) {
        if (!ctrl.signal.aborted) setError((e instanceof ApiError && AI_ERRORS[e.code]) || "The AI couldn't answer.");
      }
    }, 0);
    return () => {
      clearTimeout(timer);
      ctrl.abort(); // sentence changed, chat cleared, or a new message: drop the old answer
    };
  }, [last?.id, last?.text, waiting, attempt]);

  return { thinking: waiting && !error, error, retry: () => setAttempt((n) => n + 1) };
}

export function AiEmpty() {
  return (
    <div className="empty">
      <Sparkles className="empty-icon" aria-hidden="true" />
      <p><strong>Chat with an AI using your lips.</strong></p>
      <p>Press <strong>Record</strong>, say one short sentence, then press Stop. The AI answers here.</p>
    </div>
  );
}

export function AiStatus({ ai }) {
  if (ai.error) {
    return (
      <div className="ai-error" role="alert">
        <CircleAlert aria-hidden="true" />
        <span>{ai.error}</span>
        <button className="chip" onClick={ai.retry}>Try again</button>
      </div>
    );
  }
  if (!ai.thinking) return null;
  return (
    <div className="msg them pending">
      <div className="who">AI</div>
      <div className="typing" role="img" aria-label="The AI is thinking"><span /><span /><span /></div>
    </div>
  );
}

/** Typing box, used in both conversations. */
export function Composer({ onSend, disabled, initialText = "" }) {
  const [text, setText] = useState(initialText);
  function submit(e) {
    e.preventDefault();
    const t = text.trim();
    if (!t || disabled) return;
    onSend(t);
    setText("");
  }
  return (
    <form className="composer" onSubmit={submit}>
      <input value={text} onChange={(e) => setText(e.target.value)} maxLength={1000} placeholder="Or type a message" aria-label="Type a message" />
      <button type="submit" disabled={disabled || !text.trim()} aria-label="Send"><SendHorizontal aria-hidden="true" /></button>
    </form>
  );
}
