import { Table2, BarChart3, AlignLeft } from "lucide-react";
import { pdfUrl } from "../api";

// Minimal markdown-table -> HTML so extracted tables stay readable.
function MdTable({ md }) {
  const rows = md.split("\n").filter((l) => l.trim().startsWith("|") && !/^\|?\s*:?-{2,}/.test(l.trim().replace(/\s/g, "")))
    .map((l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
  if (rows.length < 2) return <pre className="whitespace-pre-wrap text-sm">{md}</pre>;
  return (
    <div className="md-table overflow-x-auto">
      <table><thead><tr>{rows[0].map((c, i) => <th key={i}>{c}</th>)}</tr></thead>
        <tbody>{rows.slice(1).map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody></table>
    </div>
  );
}

const ICON = { table: Table2, chart: BarChart3, text: AlignLeft };

export default function Evidence({ focus }) {
  if (!focus) {
    return (
      <aside className="hidden min-h-0 border-l border-rule bg-sheet p-8 lg:block">
        <p className="font-serif text-xl">Evidence</p>
        <p className="mt-2 text-sm text-mute">Pick a source under any answer to see the original page and the exact passage.</p>
      </aside>
    );
  }
  const Icon = ICON[focus.type] || AlignLeft;
  return (
    <aside className="flex min-h-0 flex-col border-t border-rule bg-sheet lg:border-t-0 lg:border-l">
      <header className="flex items-center gap-2 border-b border-rule px-5 py-3">
        <Icon size={16} className="text-pen" />
        <div className="min-w-0">
          <p className="truncate text-sm font-medium">{focus.filename}</p>
          <p className="truncate text-xs text-mute">Page {focus.page}{focus.section ? ` · ${focus.section}` : ""}</p>
        </div>
      </header>
      <iframe key={`${focus.doc_id}-${focus.page}`} title="Source page" src={pdfUrl(focus.doc_id, focus.page)}
              className="h-[55%] w-full border-b border-rule bg-white" />
      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        <p className="mb-2 text-xs text-mute">Passage used</p>
        {focus.type === "table" ? <MdTable md={focus.text} />
          : <p className="font-serif text-[15px] leading-relaxed"><span className="marked">{focus.text}</span></p>}
      </div>
    </aside>
  );
}
