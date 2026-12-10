import { useRef, useState } from "react";
import { FileText, Loader2, Trash2, Upload, AlertTriangle } from "lucide-react";

export default function Sidebar({ docs, scope, setScope, onUpload, onDelete, pageLimit, setPageLimit }) {
  const input = useRef(null);
  const [company, setCompany] = useState("");
  const [year, setYear] = useState("");
  const [err, setErr] = useState("");
  const [sending, setSending] = useState(false);

  const pick = async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setErr(""); setSending(true);
    try { await onUpload(f, company.trim(), year.trim()); setCompany(""); setYear(""); }
    catch (x) { setErr(x.message); }
    finally { setSending(false); e.target.value = ""; }
  };
  const toggle = (id) => setScope(scope.includes(id) ? scope.filter((x) => x !== id) : [...scope, id]);

  return (
    <aside className="flex min-h-0 flex-col border-r border-rule bg-sheet">
      <div className="px-5 pt-6 pb-4">
        <h1 className="font-serif text-2xl font-semibold tracking-tight">FinSearchAI</h1>
        <p className="mt-1 text-sm text-mute">Ask questions across your financial reports, 10-Ks and earnings documents.</p>
      </div>

      <div className="space-y-2 px-5 pb-4">
        <div className="flex gap-2">
          <input value={company} onChange={(e) => setCompany(e.target.value)} placeholder="Company (optional)"
                 className="min-w-0 flex-1 rounded border border-rule bg-white px-2 py-1.5 text-sm" />
          <input value={year} onChange={(e) => setYear(e.target.value.replace(/\D/g, "").slice(0, 4))} placeholder="Year"
                 className="w-16 rounded border border-rule bg-white px-2 py-1.5 text-sm" />
          <input value={pageLimit} onChange={(e) => setPageLimit(e.target.value.replace(/\D/g, "").slice(0, 4))}
                 placeholder="Pages" title="Optional quick-test page limit"
                 className="w-16 rounded border border-rule bg-white px-2 py-1.5 text-sm" />
        </div>
        <button onClick={() => input.current.click()} disabled={sending}
                className="flex w-full items-center justify-center gap-2 rounded bg-pen px-3 py-2 text-sm font-medium text-white hover:brightness-110 disabled:opacity-60">
          {sending ? <Loader2 size={16} className="animate-spin" /> : <Upload size={16} />} Upload PDF
        </button>
        <input ref={input} type="file" accept="application/pdf" hidden onChange={pick} />
        {err && <p className="text-sm text-red-700">{err}</p>}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto border-t border-rule px-3 py-3">
        {docs.length === 0 && <p className="px-2 text-sm text-mute">No documents yet. Upload a PDF to start asking questions.</p>}
        {docs.length > 0 && <p className="px-2 pb-2 text-xs text-mute">{scope.length ? `Searching ${scope.length} selected` : "Searching all documents"}</p>}
        <ul className="space-y-1">
          {docs.map((d) => (
            <li key={d.id} className={`group rounded px-2 py-2 ${scope.includes(d.id) ? "bg-hl/40" : "hover:bg-paper"}`}>
              <div className="flex items-start gap-2">
                <button onClick={() => d.status === "ready" && toggle(d.id)} className="flex min-w-0 flex-1 items-start gap-2 text-left" title="Limit questions to this document">
                  <FileText size={16} className="mt-0.5 shrink-0 text-pen" />
                  <span className="min-w-0">
                    <span className="block truncate text-sm font-medium">{d.company || d.filename}</span>
                    <span className="block truncate text-xs text-mute">
                      {d.year ? `${d.year} · ` : ""}{d.status === "ready" ? `${d.pages} pages, ${d.num_chunks} passages` : d.filename}
                    </span>
                  </span>
                </button>
                {d.status === "processing" && <Loader2 size={15} className="mt-0.5 animate-spin text-mute" aria-label="Processing" />}
                {d.status === "failed" && <AlertTriangle size={15} className="mt-0.5 text-red-700" aria-label="Failed" />}
                <button onClick={() => onDelete(d.id)} aria-label={`Delete ${d.filename}`}
                        className="opacity-0 group-hover:opacity-100 focus-visible:opacity-100 text-mute hover:text-red-700"><Trash2 size={15} /></button>
              </div>
              {d.status === "failed" && <p className="mt-1 pl-6 text-xs text-red-700">{d.error}</p>}
              {d.status === "processing" && (
                <div className="mt-2 pl-6">
                  <p className="mb-1 text-xs text-mute">{d.stage || "Reading pages, tables and charts…"} · {d.progress || 0}%</p>
                  <div className="h-1.5 overflow-hidden rounded bg-paper">
                    <div className="h-full bg-pen transition-all" style={{ width: `${d.progress || 0}%` }} />
                  </div>
                </div>
              )}
            </li>
          ))}
        </ul>
      </div>
    </aside>
  );
}
