const state = {
  retrieved: [],
};

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || response.statusText);
  }
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    return response.json();
  }
  return response.text();
}

function setStatus(ready) {
  const pills = $("statusPills");
  pills.innerHTML = "";
  const items = [
    ready.backend,
    ready.embedding_provider,
    ready.llm_provider,
    `${ready.documents} docs`,
    ready.status,
  ];
  for (const item of items) {
    const span = document.createElement("span");
    span.className = "pill";
    span.textContent = item;
    pills.appendChild(span);
  }
}

async function loadReady() {
  const ready = await api("/ready");
  setStatus(ready);
}

async function loadDocuments() {
  const payload = await api("/api/documents");
  const list = $("docList");
  list.innerHTML = "";
  for (const doc of payload.documents) {
    const card = document.createElement("article");
    card.className = "doc";
    card.innerHTML = `
      <header>
        <strong>${escapeHtml(doc.title)}</strong>
        <button class="ghost" data-delete="${doc.id}" type="button">Delete</button>
      </header>
      <p>${escapeHtml(doc.source)} · ${doc.chunk_count} chunks</p>
      <p>${escapeHtml(doc.preview)}</p>
    `;
    list.appendChild(card);
  }
  list.querySelectorAll("[data-delete]").forEach((button) => {
    button.addEventListener("click", async () => {
      await api(`/api/documents/${button.dataset.delete}`, { method: "DELETE" });
      await Promise.all([loadDocuments(), loadReady()]);
    });
  });
}

function renderAnswer(result) {
  const card = $("answerCard");
  card.classList.remove("empty");
  const cited = highlightCitations(result.answer || "");
  const verification = result.citation_verification || {};
  const hallucinated = (verification.hallucinated_indices || []).length
    ? `<p class="danger">Hallucinated citations: ${verification.hallucinated_indices.join(", ")}</p>`
    : `<p class="muted">Citation check ${verification.ok ? "passed" : "incomplete"} · groundedness ${score(result.groundedness, 2)} · ${Number(result.latency_ms || 0).toFixed(1)} ms</p>`;
  card.innerHTML = `<p>${cited}</p>${hallucinated}`;
  card.querySelectorAll(".cite").forEach((node) => {
    node.addEventListener("click", () => focusChunk(Number(node.dataset.cite)));
  });
}

function highlightCitations(answer) {
  return escapeHtml(answer).replace(/\[(\d+)\]/g, (_, index) => {
    return `<button class="cite" data-cite="${index}" type="button">[${index}]</button>`;
  });
}

function renderChunks(chunks) {
  state.retrieved = chunks || [];
  const list = $("chunkList");
  $("retrievalMeta").textContent = `${state.retrieved.length} hits`;
  list.innerHTML = "";
  const maxBm25 = Math.max(...state.retrieved.map((chunk) => chunk.bm25_score), 0.0001);
  const maxVector = Math.max(...state.retrieved.map((chunk) => Math.abs(chunk.vector_score)), 0.0001);
  const maxRrf = Math.max(...state.retrieved.map((chunk) => chunk.rrf_score), 0.0001);
  state.retrieved.forEach((chunk, index) => {
    const card = document.createElement("article");
    card.className = "chunk";
    card.id = `chunk-${index + 1}`;
    card.innerHTML = `
      <header>
        <strong>[${index + 1}] ${escapeHtml(chunk.title)}</strong>
        <span class="muted">${escapeHtml(chunk.source)}${chunk.metadata?.outdated ? " · superseded" : ""}</span>
      </header>
      <p class="chunk-text collapsed">${escapeHtml(cleanChunkText(chunk.text))}</p>
      <button class="ghost expand" type="button">Expand chunk</button>
      <div class="scores">
        ${scoreBar("bm25", chunk.bm25_score, maxBm25)}
        ${scoreBar("vector", chunk.vector_score, maxVector)}
        ${scoreBar("rrf", chunk.rrf_score, maxRrf)}
      </div>
    `;
    list.appendChild(card);
  });
  list.querySelectorAll(".expand").forEach((button) => {
    button.addEventListener("click", () => {
      const text = button.previousElementSibling;
      const collapsed = text.classList.toggle("collapsed");
      button.textContent = collapsed ? "Expand chunk" : "Collapse chunk";
    });
  });
}

function scoreBar(kind, value, max) {
  const width = Math.max(4, Math.min(100, (Math.abs(value) / max) * 100));
  return `
    <div class="score-row">
      <span>${kind}</span>
      <div class="bar ${kind}"><span style="width:${width}%"></span></div>
      <span>${Number(value).toFixed(3)}</span>
    </div>
  `;
}

function focusChunk(index) {
  document.querySelectorAll(".chunk").forEach((node) => node.classList.remove("highlight"));
  const target = document.getElementById(`chunk-${index}`);
  if (target) {
    target.classList.add("highlight");
    const text = target.querySelector(".chunk-text");
    const button = target.querySelector(".expand");
    if (text) text.classList.remove("collapsed");
    if (button) button.textContent = "Collapse chunk";
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

// Retrieval scores do not exist for questions that have no answer in the documents.
function score(value, digits) {
  return value === null || value === undefined ? "–" : Number(value).toFixed(digits);
}

function renderScorecard(report) {
  const gate = report.gate || { checks: {} };
  const metrics = [
    ["Recall@K", report.recall_at_k, gate.checks?.recall_at_k],
    ["MRR", report.mrr, gate.checks?.mrr],
    ["NDCG@K", report.ndcg_at_k, gate.checks?.ndcg_at_k],
    ["Answers correct", report.answer_accuracy, gate.checks?.answer_accuracy],
    ["Refusals when no answer", report.refusal_rate, gate.checks?.refusal_rate],
    ["Wrong replies", report.wrong_reply_rate, null],
    ["Groundedness", report.groundedness, gate.checks?.groundedness],
    ["P95 latency", report.latency_p95_ms, null],
  ];
  $("scorecard").innerHTML = metrics
    .map(([label, value, check]) => {
      const klass = check ? (check.passed ? "pass" : "fail") : "";
      const formatted = label.includes("latency") ? `${Number(value).toFixed(1)} ms` : score(value, 3);
      return `<div class="metric ${klass}"><span>${label}</span><strong>${formatted}</strong></div>`;
    })
    .join("");

  const rows = (report.examples || [])
    .map(
      (row) => `
      <tr>
        <td>${escapeHtml(row.id)}</td>
        <td title="${escapeHtml(row.query)}">${escapeHtml(row.category)}</td>
        <td>${score(row.recall_at_k, 2)}</td>
        <td>${score(row.mrr, 2)}</td>
        <td>${(row.answerable ? row.answer_correct : row.refused) ? "✓" : "✗"}</td>
      </tr>`
    )
    .join("");
  $("evalTable").innerHTML = `
    <table>
      <thead><tr><th>ID</th><th>Type</th><th>Recall</th><th>MRR</th><th>Right</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function ask(stream) {
  const query = $("queryInput").value.trim();
  const k = Number($("kInput").value || 5);
  if (!query) return;
  $("answerCard").classList.remove("empty");
  $("answerCard").innerHTML = `<p class="muted">${stream ? "Streaming" : "Retrieving"}…</p>`;
  if (!stream) {
    const result = await api("/api/query", {
      method: "POST",
      body: JSON.stringify({ query, k }),
    });
    renderChunks(result.retrieved);
    renderAnswer(result);
    return;
  }

  const response = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, k }),
  });
  if (!response.ok || !response.body) {
    throw new Error("stream failed");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let answer = "";
  let donePayload = null;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const event = parseSse(part);
      if (!event) continue;
      if (event.event === "retrieval") {
        renderChunks(event.data.retrieved);
      } else if (event.event === "token") {
        answer += event.data.text;
        $("answerCard").innerHTML = `<p>${highlightCitations(answer)}</p>`;
      } else if (event.event === "error") {
        throw new Error(event.data.detail);
      } else if (event.event === "done") {
        donePayload = event.data;
      }
    }
  }
  if (donePayload) {
    renderAnswer(donePayload);
  }
}

function parseSse(block) {
  const lines = block.split("\n");
  let event = "message";
  let data = "";
  for (const line of lines) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) data += line.slice(5).trim();
  }
  if (!data) return null;
  return { event, data: JSON.parse(data) };
}

function cleanChunkText(value) {
  return String(value)
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/\n{2,}/g, "\n")
    .trim();
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

$("ingestForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("ingestStatus").textContent = "Ingesting…";
  try {
    const result = await api("/api/documents", {
      method: "POST",
      body: JSON.stringify({
        source: $("sourceInput").value.trim(),
        title: $("titleInput").value.trim() || null,
        content: $("contentInput").value,
        media_type: $("mediaTypeInput").value,
      }),
    });
    $("ingestStatus").textContent = result.skipped
      ? "Unchanged content hash; upsert skipped."
      : result.replaced
        ? "Document replaced."
        : "Document ingested.";
    await Promise.all([loadDocuments(), loadReady()]);
  } catch (error) {
    $("ingestStatus").textContent = error.message;
  }
});

$("queryForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await ask(false);
  } catch (error) {
    $("answerCard").innerHTML = `<p class="danger">${escapeHtml(error.message)}</p>`;
  }
});

$("streamBtn").addEventListener("click", async () => {
  try {
    await ask(true);
  } catch (error) {
    $("answerCard").innerHTML = `<p class="danger">${escapeHtml(error.message)}</p>`;
  }
});

$("refreshDocs").addEventListener("click", () => loadDocuments());
$("runEval").addEventListener("click", async () => {
  $("scorecard").innerHTML = `<p class="muted">Running golden dataset…</p>`;
  try {
    const report = await api("/api/eval/run", { method: "POST", body: JSON.stringify({}) });
    renderScorecard(report);
  } catch (error) {
    $("scorecard").innerHTML = `<p class="danger">${escapeHtml(error.message)}</p>`;
  }
});

async function boot() {
  try {
    await loadReady();
    await loadDocuments();
    const latest = await api("/api/eval/latest");
    if (latest && latest.available !== false && latest.recall_at_k !== undefined) {
      renderScorecard(latest);
    }
  } catch (error) {
    $("statusPills").innerHTML = `<span class="pill">${escapeHtml(error.message)}</span>`;
  }
}

boot();
