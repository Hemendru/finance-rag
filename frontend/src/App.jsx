import { useCallback, useEffect, useState } from "react";
import { ask, deleteDoc, listDocs, uploadDoc } from "./api";
import Sidebar from "./components/Sidebar";
import Chat from "./components/Chat";
import Evidence from "./components/Evidence";

export default function App() {
  const [docs, setDocs] = useState([]);
  const [scope, setScope] = useState([]);          // selected doc ids ([] = all)
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [focus, setFocus] = useState(null);        // evidence shown in the right pane
  const [pageLimit, setPageLimit] = useState("");

  const refresh = useCallback(() => listDocs().then(setDocs).catch(() => {}), []);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {                                // poll while a PDF is being processed
    if (!docs.some((d) => d.status === "processing")) return;
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, [docs, refresh]);

  const onUpload = async (file, company, year) => {
    await uploadDoc(file, company, year, pageLimit);
    refresh();
  };
  const onDelete = async (id) => {
    await deleteDoc(id);
    setScope((s) => s.filter((x) => x !== id));
    refresh();
  };

  const onAsk = async (question) => {
    setMessages((m) => [...m, { role: "user", text: question }]);
    setBusy(true);
    try {
      const r = await ask(question, scope);
      setMessages((m) => [...m, { role: "assistant", ...r, text: r.answer }]);
      const first = r.evidence.find((e) => r.pages.includes(e.page)) || r.evidence[0];
      setFocus(first || null);
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", error: e.message }]);
    } finally { setBusy(false); }
  };

  return (
    <div className="grid h-full grid-cols-1 lg:grid-cols-[17rem_minmax(0,1fr)_31rem]">
      <Sidebar docs={docs} scope={scope} setScope={setScope} onUpload={onUpload} onDelete={onDelete}
               pageLimit={pageLimit} setPageLimit={setPageLimit} />
      <Chat messages={messages} busy={busy} onAsk={onAsk} focus={focus} setFocus={setFocus}
            hasReady={docs.some((d) => d.status === "ready")} />
      <Evidence focus={focus} />
    </div>
  );
}
