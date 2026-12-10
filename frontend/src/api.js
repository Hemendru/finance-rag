const BASE = "/api";

async function json(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }
  return res.json();
}

export const listDocs = () => fetch(`${BASE}/documents`).then(json);
export const deleteDoc = (id) => fetch(`${BASE}/documents/${id}`, { method: "DELETE" }).then(json);

export function uploadDoc(file, company, year, pageLimit) {
  const fd = new FormData();
  fd.append("file", file);
  if (company) fd.append("company", company);
  if (year) fd.append("year", year);
  if (pageLimit) fd.append("page_limit", pageLimit);
  return fetch(`${BASE}/upload`, { method: "POST", body: fd }).then(json);
}

export const ask = (question, docIds) =>
  fetch(`${BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, doc_ids: docIds?.length ? docIds : null }),
  }).then(json);

export const pdfUrl = (docId, page) => `${BASE}/documents/${docId}/file#page=${page}&toolbar=0&navpanes=0`;
