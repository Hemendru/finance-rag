import { useEffect, useRef, useState } from "react";
import { BookOpen, Calculator, CheckCheck, CircleAlert, CornerDownLeft, Loader2 } from "lucide-react";

const STARTERS = [
  "What was total revenue last fiscal year?",
  "How did operating margin change year over year?",
  "Summarise the main risk factors.",
];

function Calc({ c }) {
  const val = c.result == null ? "n/a" : Number(c.result).toLocaleString(undefined, { maximumFractionDigits: 2 });
  return (
    <li className="flex items-start gap-2 text-sm">
      {c.verified ? <CheckCheck size={15} className="mt-0.5 text-pen" aria-label="Inputs found in evidence" />
                  : <CircleAlert size={15} className="mt-0.5 text-amber-700" aria-label="Inputs not matched to evidence" />}
      <span><b className="font-semibold">{c.name.replaceAll("_", " ")}</b> = {val} {c.unit}
        <span className="block text-xs text-mute">{c.expression}</span></span>
    </li>
  );
}

function Assistant({ m, focus, setFocus }) {
  if (m.error) return <p className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-800">Something went wrong: {m.error}</p>;
  return (
    <div>
      <p className="font-serif text-[1.35rem] leading-snug">{m.answer}</p>
      {m.explanation && <p className="mt-3 max-w-prose text-[15px] leading-relaxed text-mute">{m.explanation}</p>}
      {m.key_points?.length > 0 && (
        <div className="mt-4 rounded border border-rule bg-sheet p-3">
          <p className="mb-2 text-sm font-medium">Key takeaways</p>
          <ol className="list-decimal space-y-1 pl-5 text-[15px] leading-relaxed">
            {m.key_points.map((point, i) => <li key={i}>{point}</li>)}
          </ol>
        </div>
      )}
      {m.calculations?.length > 0 && (
        <div className="mt-4 rounded border border-rule bg-sheet p-3">
          <p className="mb-2 flex items-center gap-1.5 text-sm font-medium"><Calculator size={15} /> Calculated with Python, not by the model</p>
          <ul className="space-y-2">{m.calculations.map((c, i) => <Calc key={i} c={c} />)}</ul>
        </div>
      )}
      {m.evidence?.length > 0 && (
        <div className="mt-4">
          <p className="mb-1.5 text-sm text-mute">Sources — pages {m.pages.join(", ")}</p>
          <div className="flex flex-wrap gap-2">
            {m.evidence.map((e) => (
              <button key={e.id} onClick={() => setFocus(e)}
                      title={`${e.filename} — page ${e.page}${e.section ? ` — ${e.section}` : ""}`}
                      className={`flex max-w-full items-center gap-1.5 rounded border px-2 py-1 text-sm ${focus?.id === e.id ? "border-pen bg-hl/50" : "border-rule bg-white hover:border-pen"}`}>
                <BookOpen size={13} />
                <span className="max-w-44 truncate">{e.filename}</span>
                <span className="shrink-0 text-mute">p.{e.page} · {e.type}</span>
              </button>
            ))}
          </div>
        </div>
      )}
      {m.token_usage?.total_tokens > 0 && (
        <p className="mt-3 text-xs text-mute">
          Answer tokens: {m.token_usage.total_tokens.toLocaleString()} (prompt {m.token_usage.prompt_tokens.toLocaleString()}, response {m.token_usage.completion_tokens.toLocaleString()})
        </p>
      )}
    </div>
  );
}

export default function Chat({ messages, busy, onAsk, focus, setFocus, hasReady }) {
  const [text, setText] = useState("");
  const end = useRef(null);
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);

  const submit = (e) => {
    e?.preventDefault();
    const q = text.trim();
    if (!q || busy) return;
    setText(""); onAsk(q);
  };

  return (
    <main className="flex min-h-0 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto px-6 py-8 lg:px-12">
        <div className="mx-auto max-w-2xl space-y-9">
          {messages.length === 0 && (
            <div className="pt-10">
              <h2 className="font-serif text-3xl font-semibold tracking-tight">
                {hasReady ? "What do you want to know?" : "Start by uploading a filing"}
              </h2>
              <p className="mt-2 text-mute">Every answer comes with the page it was found on.</p>
              {hasReady && (
                <div className="mt-6 flex flex-col items-start gap-2">
                  {STARTERS.map((s) => (
                    <button key={s} onClick={() => onAsk(s)} className="rounded border border-rule bg-sheet px-3 py-2 text-left text-sm hover:border-pen">{s}</button>
                  ))}
                </div>
              )}
            </div>
          )}
          {messages.map((m, i) => m.role === "user"
            ? <p key={i} className="ml-auto w-fit max-w-[85%] rounded bg-ink px-4 py-2.5 text-[15px] text-white">{m.text}</p>
            : <Assistant key={i} m={m} focus={focus} setFocus={setFocus} />)}
          {busy && <p className="flex items-center gap-2 text-sm text-mute"><Loader2 size={15} className="animate-spin" /> Searching the filing and checking the numbers…</p>}
          <div ref={end} />
        </div>
      </div>
      <form onSubmit={submit} className="border-t border-rule bg-sheet px-6 py-4 lg:px-12">
        <div className="mx-auto flex max-w-2xl items-end gap-2">
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={2} placeholder="Ask about revenue, margins, risks, a table or a chart…"
                    onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) submit(e); }}
                    className="min-w-0 flex-1 resize-none rounded border border-rule bg-white px-3 py-2 text-[15px]" />
          <button type="submit" disabled={busy || !text.trim()}
                  className="flex h-10 items-center gap-1.5 rounded bg-pen px-4 text-sm font-medium text-white disabled:opacity-50">
            Ask <CornerDownLeft size={15} />
          </button>
        </div>
      </form>
    </main>
  );
}
