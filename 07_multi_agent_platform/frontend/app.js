/* NexusAI Multi-Agent Platform Frontend Controller */

const state = {
  token: localStorage.getItem("nexus_token") || "",
  user: null,
  agents: [],
  selectedAgents: new Set(["general"]),
  currentConversationId: null,
  attachedFiles: [],
  imageQueue: [],
  recordedBlob: null,
  recordedFilename: "recording.webm",
  activeExecutionId: null,
  activeSocket: null,
  activeEventSource: null,
  settingsCatalog: null,
};

const ICON_MAP = {
  globe: "🌐",
  code: "💻",
  image: "🖼️",
  mic: "🎙️",
  "bar-chart": "📊",
  pen: "✍️",
  sparkles: "✨",
};

const VIEW_TITLES = {
  dashboard: "Main Dashboard",
  agents: "Agent Selection & Orchestration",
  chat: "AI Chat Interface",
  images: "Image Processing Workspace",
  voice: "Voice Interaction Workspace",
  monitor: "Multi-Agent Execution Monitor",
  history: "Conversation History",
  settings: "Settings & API Configuration",
};

// --- Helpers ---
function showToast(message, isError = false) {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = "toast";
  if (isError) el.style.borderColor = "var(--danger)";
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

async function apiFetch(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.token) {
    headers.set("Authorization", `Bearer ${state.token}`);
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(path, { ...options, headers });
  const isJson = (resp.headers.get("content-type") || "").includes("application/json");
  const data = isJson ? await resp.json() : await resp.text();
  if (!resp.ok) {
    const errMsg = data?.error || `Request failed (${resp.status})`;
    if (resp.status === 401 && path !== "/api/auth/login" && path !== "/api/auth/register") {
      clearSession();
    }
    throw new Error(errMsg);
  }
  return data;
}

function fileUrlWithToken(url) {
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(state.token)}`;
}

// --- Theme ---
function initTheme() {
  const saved = localStorage.getItem("nexus_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("theme-toggle-btn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("nexus_theme", next);
  });
}

// --- Navigation ---
function navigateTo(viewName) {
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach((el) => el.classList.remove("active"));
  document.getElementById(`view-${viewName}`)?.classList.add("active");
  document.querySelector(`.nav-item[data-view="${viewName}"]`)?.classList.add("active");
  document.getElementById("view-title").textContent = VIEW_TITLES[viewName] || "Dashboard";
  document.getElementById("sidebar").classList.remove("open");

  if (viewName === "dashboard") refreshDashboard();
  if (viewName === "history") loadConversations();
  if (viewName === "settings") loadSettings();
}

function updateSelectedBadges() {
  const count = state.selectedAgents.size;
  document.getElementById("active-selection-badge").textContent = `${count} Agent${count === 1 ? "" : "s"} Selected`;

  const chatWrap = document.getElementById("chat-active-agents");
  chatWrap.innerHTML = "";
  if (count === 0) {
    chatWrap.innerHTML = '<span class="muted small">None selected (defaults to General AI)</span>';
  } else {
    state.selectedAgents.forEach((aid) => {
      const ag = state.agents.find((a) => a.agent_id === aid);
      const pill = document.createElement("span");
      pill.className = "pill pill-accent";
      pill.textContent = `${ICON_MAP[ag?.icon] || "🤖"} ${ag?.name || aid}`;
      chatWrap.appendChild(pill);
    });
  }
}

window.applyPreset = function (agentIds, mode, targetView) {
  state.selectedAgents = new Set(agentIds);
  document.getElementById("orchestration-mode").value = mode;
  document.getElementById("chat-mode-select").value = mode;
  renderAgentCards();
  updateSelectedBadges();
  navigateTo(targetView);
  showToast(`Loaded ${mode} workflow: ${agentIds.join(" -> ")}`);
};

// --- Auth ---
function showAuthScreen() {
  document.getElementById("auth-screen").classList.remove("hidden");
  document.getElementById("app-shell").classList.add("hidden");
}

function showAppShell() {
  document.getElementById("auth-screen").classList.add("hidden");
  document.getElementById("app-shell").classList.remove("hidden");
  document.getElementById("sidebar-username").textContent = state.user.username;
  document.getElementById("sidebar-email").textContent = state.user.email;
}

function clearSession() {
  state.token = "";
  state.user = null;
  localStorage.removeItem("nexus_token");
  showAuthScreen();
}

async function bootstrapAuth() {
  if (!state.token) {
    showAuthScreen();
    return;
  }
  try {
    const data = await apiFetch("/api/auth/me");
    state.user = data.user;
    showAppShell();
    await loadInitialPlatformData();
  } catch {
    clearSession();
  }
}

function initAuthHandlers() {
  const loginBtn = document.getElementById("tab-login-btn");
  const regBtn = document.getElementById("tab-register-btn");
  const loginForm = document.getElementById("login-form");
  const regForm = document.getElementById("register-form");
  const errBox = document.getElementById("auth-error");

  loginBtn.onclick = () => {
    loginBtn.classList.add("active");
    regBtn.classList.remove("active");
    loginForm.classList.remove("hidden");
    regForm.classList.add("hidden");
    errBox.classList.add("hidden");
  };
  regBtn.onclick = () => {
    regBtn.classList.add("active");
    loginBtn.classList.remove("active");
    regForm.classList.remove("hidden");
    loginForm.classList.add("hidden");
    errBox.classList.add("hidden");
  };

  loginForm.onsubmit = async (e) => {
    e.preventDefault();
    errBox.classList.add("hidden");
    try {
      const data = await apiFetch("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({
          identifier: document.getElementById("login-identifier").value,
          password: document.getElementById("login-password").value,
        }),
      });
      state.token = data.token;
      state.user = data.user;
      localStorage.setItem("nexus_token", state.token);
      showAppShell();
      await loadInitialPlatformData();
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  };

  regForm.onsubmit = async (e) => {
    e.preventDefault();
    errBox.classList.add("hidden");
    try {
      const data = await apiFetch("/api/auth/register", {
        method: "POST",
        body: JSON.stringify({
          username: document.getElementById("reg-username").value,
          email: document.getElementById("reg-email").value,
          password: document.getElementById("reg-password").value,
        }),
      });
      state.token = data.token;
      state.user = data.user;
      localStorage.setItem("nexus_token", state.token);
      showAppShell();
      await loadInitialPlatformData();
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
    }
  };

  document.getElementById("logout-btn").onclick = async () => {
    try { await apiFetch("/api/auth/logout", { method: "POST" }); } catch {}
    clearSession();
  };
}

// --- Load Core Data ---
async function loadInitialPlatformData() {
  await Promise.all([loadAgents(), loadSettings(), refreshDashboard()]);
  updateSelectedBadges();
}

async function loadAgents() {
  const data = await apiFetch("/api/agents");
  state.agents = data.agents || [];
  renderAgentCards();
  renderAgentSettings();
}

function renderAgentCards() {
  const grid = document.getElementById("agent-cards-grid");
  grid.innerHTML = "";
  state.agents.forEach((ag) => {
    const isSelected = state.selectedAgents.has(ag.agent_id);
    const card = document.createElement("div");
    card.className = `agent-card ${isSelected ? "selected" : ""}`;
    card.innerHTML = `
      <div class="agent-card-top">
        <span class="agent-icon">${ICON_MAP[ag.icon] || "🤖"}</span>
        <span class="pill ${ag.enabled ? "status-completed" : "status-failed"}">${ag.enabled ? "Ready" : "Disabled"}</span>
      </div>
      <div>
        <strong>${escapeHtml(ag.name)}</strong>
        <div class="muted small">${escapeHtml(ag.category)} • ${escapeHtml(ag.provider)}/${escapeHtml(ag.model.split("/").pop())}</div>
      </div>
      <div class="small muted">${escapeHtml(ag.description)}</div>
      <div class="cap-list">
        ${(ag.capabilities || []).map((c) => `<span class="cap-tag">${escapeHtml(c)}</span>`).join("")}
      </div>
    `;
    card.onclick = () => {
      if (!ag.enabled) {
        showToast(`${ag.name} is disabled in Settings.`, true);
        return;
      }
      if (state.selectedAgents.has(ag.agent_id)) {
        state.selectedAgents.delete(ag.agent_id);
      } else {
        state.selectedAgents.add(ag.agent_id);
      }
      renderAgentCards();
      updateSelectedBadges();
    };
    grid.appendChild(card);
  });
}

// --- Dashboard ---
async function refreshDashboard() {
  try {
    const [execData, convData, healthData] = await Promise.all([
      apiFetch("/api/executions"),
      apiFetch("/api/conversations"),
      apiFetch("/api/health"),
    ]);
    const execs = execData.executions || [];
    const convs = convData.conversations || [];

    document.getElementById("kpi-agents").textContent = state.agents.filter((a) => a.enabled).length;
    document.getElementById("kpi-executions").textContent = execs.length;
    document.getElementById("kpi-tokens").textContent = execs.reduce((s, e) => s + (e.total_tokens || 0), 0).toLocaleString();
    document.getElementById("kpi-convs").textContent = convs.length;

    const pill = document.getElementById("sidebar-provider-status");
    pill.textContent = `Groq: ${healthData.groq_configured ? "Ready" : "Missing"} | HF: ${healthData.hf_configured ? "Ready" : "Missing"}`;

    const list = document.getElementById("dashboard-recent-list");
    if (!execs.length) {
      list.innerHTML = '<div class="empty-state">No executions recorded yet. Launch an agent workflow to see metrics here.</div>';
      return;
    }
    list.innerHTML = "";
    execs.slice(0, 6).forEach((ex) => {
      const row = document.createElement("div");
      row.className = "list-row";
      row.innerHTML = `
        <div>
          <strong>${escapeHtml(ex.prompt.slice(0, 85))}${ex.prompt.length > 85 ? "..." : ""}</strong>
          <div class="muted small">Mode: ${escapeHtml(ex.mode)} • Agents: ${escapeHtml((ex.selected_agents || []).join(", "))} • ${ex.total_tokens || 0} tokens • ${ex.duration_ms || 0}ms</div>
        </div>
        <div class="toolbar-group">
          <span class="pill status-${escapeHtml(ex.status)}">${escapeHtml(ex.status)}</span>
          <button class="btn btn-ghost small-btn" type="button">Inspect</button>
        </div>
      `;
      row.querySelector("button").onclick = () => openExecutionMonitor(ex.id);
      list.appendChild(row);
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

// --- Execution Orchestration & Real-Time Monitor (WebSocket + SSE fallback) ---
async function uploadFilesToServer(fileList) {
  if (!fileList || fileList.length === 0) return [];
  const form = new FormData();
  Array.from(fileList).forEach((f) => form.append("files", f));
  const data = await apiFetch("/api/files/upload", { method: "POST", body: form });
  return data.files || [];
}

async function launchOrchestratedExecution({ prompt, agents, mode, fileIds = [], inlineCsv = "", options = {}, conversationId = null }) {
  const payload = {
    prompt,
    selected_agents: agents,
    mode,
    conversation_id: conversationId,
    file_ids: fileIds,
    inline_csv: inlineCsv,
    options,
    async_mode: true,
  };
  const res = await apiFetch("/api/agents/execute", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  state.currentConversationId = res.conversation_id;
  await openExecutionMonitor(res.execution_id);
  return res;
}

async function openExecutionMonitor(executionId) {
  state.activeExecutionId = executionId;
  navigateTo("monitor");

  if (state.activeSocket) {
    state.activeSocket.close();
    state.activeSocket = null;
  }
  if (state.activeEventSource) {
    state.activeEventSource.close();
    state.activeEventSource = null;
  }

  // Initial fetch
  try {
    const data = await apiFetch(`/api/executions/${executionId}`);
    renderExecutionSnapshot(data.execution);
    if (["completed", "failed", "partial"].includes(data.execution.status)) {
      document.getElementById("monitor-conn-badge").textContent = "Complete";
      return;
    }
  } catch (err) {
    showToast(err.message, true);
    return;
  }

  // Connect WebSocket for live real-time agent updates
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const wsUrl = `${proto}://${location.host}/ws/executions/${executionId}?token=${encodeURIComponent(state.token)}`;
  const ws = new WebSocket(wsUrl);
  state.activeSocket = ws;
  const connBadge = document.getElementById("monitor-conn-badge");
  connBadge.textContent = "WS Connecting...";

  ws.onopen = () => { connBadge.textContent = "Live (WebSocket)"; };
  ws.onmessage = (evt) => {
    const event = JSON.parse(evt.data);
    handleRealtimeMonitorEvent(event);
  };
  ws.onerror = () => {
    connBadge.textContent = "SSE Fallback";
    connectMonitorSSE(executionId);
  };
  ws.onclose = () => {
    if (connBadge.textContent.startsWith("Live")) connBadge.textContent = "Stream Closed";
  };
}

function connectMonitorSSE(executionId) {
  const es = new EventSource(`/api/executions/${executionId}/stream?token=${encodeURIComponent(state.token)}`);
  state.activeEventSource = es;
  es.onmessage = (evt) => {
    const event = JSON.parse(evt.data);
    handleRealtimeMonitorEvent(event);
    if (event.type === "execution_completed") es.close();
  };
}

function handleRealtimeMonitorEvent(event) {
  if (event.type === "snapshot" && event.execution) {
    renderExecutionSnapshot(event.execution);
    return;
  }
  if (event.type === "execution_completed" && event.execution) {
    renderExecutionSnapshot(event.execution);
    document.getElementById("monitor-conn-badge").textContent = "Complete";
    refreshDashboard();
    return;
  }
  // Incremental update: refresh snapshot from API or update step card
  if (event.log) {
    const logEl = document.getElementById("monitor-logs");
    const line = document.createElement("div");
    line.textContent = `[${event.log.timestamp}] [${event.log.level}] ${event.log.message}`;
    logEl.appendChild(line);
    logEl.scrollTop = logEl.scrollHeight;
  }
  if (event.agent_id) {
    const card = document.getElementById(`step-card-${event.agent_id}`);
    if (card) {
      const badge = card.querySelector(".pill");
      badge.className = `pill status-${event.status}`;
      badge.textContent = event.status;
      if (event.duration_ms) {
        card.querySelector(".step-meta").textContent = `${event.duration_ms}ms • ${event.total_tokens || 0} tokens`;
      }
      if (event.output_text || event.error_message) {
        card.querySelector(".step-preview").textContent = (event.output_text || event.error_message).slice(0, 260);
      }
    } else {
      apiFetch(`/api/executions/${state.activeExecutionId}`).then((d) => renderExecutionSnapshot(d.execution)).catch(() => {});
    }
  }
}

function renderExecutionSnapshot(ex) {
  document.getElementById("monitor-exec-meta").textContent = `ID: ${ex.id} • Mode: ${ex.mode.toUpperCase()} • Prompt: "${ex.prompt.slice(0, 75)}"`;
  const stBadge = document.getElementById("monitor-status-badge");
  stBadge.className = `pill status-${ex.status}`;
  stBadge.textContent = ex.status;

  const stepsEl = document.getElementById("monitor-agent-steps");
  stepsEl.innerHTML = "";
  const responses = ex.agent_responses || [];
  if (responses.length === 0) {
    (ex.selected_agents || []).forEach((aid, i) => {
      const div = document.createElement("div");
      div.className = "step-card";
      div.id = `step-card-${aid}`;
      div.innerHTML = `
        <div class="agent-card-top">
          <strong>#${i + 1} ${escapeHtml(aid)}</strong>
          <span class="pill status-queued">queued</span>
        </div>
        <div class="muted small step-meta">Waiting...</div>
        <div class="small muted step-preview"></div>
      `;
      stepsEl.appendChild(div);
    });
  } else {
    responses.forEach((ar) => {
      const div = document.createElement("div");
      div.className = "step-card";
      div.id = `step-card-${ar.agent_id}`;
      div.innerHTML = `
        <div class="agent-card-top">
          <strong>#${ar.step_order} ${escapeHtml(ar.agent_name)}</strong>
          <span class="pill status-${escapeHtml(ar.status)}">${escapeHtml(ar.status)}</span>
        </div>
        <div class="muted small step-meta">${ar.duration_ms || 0}ms • ${ar.total_tokens || 0} tokens</div>
        <details style="margin-top:0.45rem;">
          <summary class="small muted" style="cursor:pointer;">View agent output</summary>
          <div class="small step-preview" style="white-space:pre-wrap;margin-top:0.4rem;">${escapeHtml(ar.output_text || ar.error_message || "")}</div>
        </details>
      `;
      stepsEl.appendChild(div);
    });
  }

  document.getElementById("monitor-final-output").textContent = ex.final_output || (ex.status === "running" ? "Agents are executing..." : "No output yet.");

  // Render any dataset charts from DataAnalysisAgent
  const chartsWrap = document.getElementById("monitor-charts");
  chartsWrap.innerHTML = "";
  responses.forEach((ar) => {
    const charts = ar.structured?.charts || [];
    charts.forEach((chart) => chartsWrap.appendChild(buildBarChartCard(chart)));
  });

  document.getElementById("monitor-metrics-row").innerHTML = `
    <span class="pill">Total Tokens: ${ex.total_tokens || 0}</span>
    <span class="pill">Prompt: ${ex.total_prompt_tokens || 0}</span>
    <span class="pill">Completion: ${ex.total_completion_tokens || 0}</span>
    <span class="pill">Duration: ${ex.duration_ms || 0}ms</span>
  `;

  const logsEl = document.getElementById("monitor-logs");
  logsEl.innerHTML = (ex.logs || [])
    .map((l) => `<div>[${escapeHtml(l.timestamp)}] [${escapeHtml(l.level)}] ${escapeHtml(l.message)}</div>`)
    .join("");
}

function buildBarChartCard(chart) {
  const card = document.createElement("div");
  card.className = "chart-card";
  const maxVal = Math.max(1, ...(chart.values || [1]));
  const rowsHtml = (chart.labels || []).map((lbl, i) => {
    const val = chart.values[i] || 0;
    const pct = Math.round((val / maxVal) * 100);
    return `
      <div style="margin:0.35rem 0;">
        <div style="display:flex;justify-content:space-between;font-size:0.78rem;">
          <span>${escapeHtml(lbl)}</span><strong>${val}</strong>
        </div>
        <div style="height:8px;background:var(--bg);border-radius:999px;overflow:hidden;">
          <div style="height:100%;width:${pct}%;background:var(--accent);"></div>
        </div>
      </div>
    `;
  }).join("");
  card.innerHTML = `<strong class="small">${escapeHtml(chart.title)}</strong>${rowsHtml}`;
  return card;
}

// --- Agent Selection Workspace Handlers ---
function initAgentSelectionHandlers() {
  document.getElementById("select-all-agents-btn").onclick = () => {
    state.agents.filter((a) => a.enabled).forEach((a) => state.selectedAgents.add(a.agent_id));
    renderAgentCards();
    updateSelectedBadges();
  };
  document.getElementById("clear-agents-btn").onclick = () => {
    state.selectedAgents.clear();
    renderAgentCards();
    updateSelectedBadges();
  };

  const fileInput = document.getElementById("agent-exec-files");
  fileInput.onchange = () => {
    const count = fileInput.files.length;
    document.getElementById("agent-exec-files-label").textContent = count ? `${count} file(s) ready` : "No files attached";
  };

  document.getElementById("execute-selected-btn").onclick = async () => {
    const prompt = document.getElementById("agent-exec-prompt").value.trim();
    const agents = Array.from(state.selectedAgents);
    const mode = document.getElementById("orchestration-mode").value;
    const inlineCsv = document.getElementById("agent-inline-csv").value;
    if (!agents.length) return showToast("Select at least one agent.", true);
    if (!prompt) return showToast("Enter a prompt to execute.", true);

    try {
      const uploaded = await uploadFilesToServer(fileInput.files);
      await launchOrchestratedExecution({
        prompt,
        agents,
        mode,
        fileIds: uploaded.map((f) => f.id),
        inlineCsv,
      });
    } catch (err) {
      showToast(err.message, true);
    }
  };
}

// --- Chat Workspace ---
function initChatHandlers() {
  const fileInput = document.getElementById("chat-file-input");
  const attachBar = document.getElementById("chat-attached-bar");

  function renderAttachedChips() {
    attachBar.innerHTML = "";
    if (!state.attachedFiles.length) {
      attachBar.classList.add("hidden");
      return;
    }
    attachBar.classList.remove("hidden");
    state.attachedFiles.forEach((f, idx) => {
      const chip = document.createElement("span");
      chip.className = "pill pill-accent";
      chip.innerHTML = `${escapeHtml(f.original_name)} <button type="button" style="background:none;border:0;color:inherit;cursor:pointer;">✕</button>`;
      chip.querySelector("button").onclick = () => {
        state.attachedFiles.splice(idx, 1);
        renderAttachedChips();
      };
      attachBar.appendChild(chip);
    });
  }

  fileInput.onchange = async () => {
    try {
      const uploaded = await uploadFilesToServer(fileInput.files);
      state.attachedFiles.push(...uploaded);
      renderAttachedChips();
      fileInput.value = "";
    } catch (err) {
      showToast(err.message, true);
    }
  };

  document.getElementById("new-chat-btn").onclick = () => {
    state.currentConversationId = null;
    document.getElementById("chat-conv-label").textContent = "New Conversation";
    document.getElementById("chat-messages").innerHTML = '<div class="empty-state">Started a new conversation. Select agents and type a message below.</div>';
  };

  async function sendChat() {
    const input = document.getElementById("chat-input");
    const text = input.value.trim();
    if (!text) return;

    const agents = state.selectedAgents.size ? Array.from(state.selectedAgents) : ["general"];
    const mode = agents.length === 1 ? "single" : document.getElementById("chat-mode-select").value;
    const inlineCsv = document.getElementById("chat-inline-csv").value;
    const fileIds = state.attachedFiles.map((f) => f.id);

    appendChatBubble("user", text, "You");
    input.value = "";
    const sendBtn = document.getElementById("chat-send-btn");
    sendBtn.disabled = true;
    sendBtn.textContent = "Running...";

    try {
      const res = await apiFetch("/api/chat", {
        method: "POST",
        body: JSON.stringify({
          message: text,
          conversation_id: state.currentConversationId,
          selected_agents: agents,
          mode,
          file_ids: fileIds,
          inline_csv: inlineCsv,
          async_mode: false,
        }),
      });
      state.currentConversationId = res.conversation_id;
      document.getElementById("chat-conv-label").textContent = `Session: ${res.conversation_id}`;
      state.attachedFiles = [];
      renderAttachedChips();

      const ex = res.execution;
      appendChatBubble("assistant", res.reply, `Orchestrator (${agents.join(", ")})`, ex);
    } catch (err) {
      appendChatBubble("assistant", `Error: ${err.message}`, "System");
      showToast(err.message, true);
    } finally {
      sendBtn.disabled = false;
      sendBtn.textContent = "Send";
    }
  }

  document.getElementById("chat-send-btn").onclick = sendChat;
  document.getElementById("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendChat();
    }
  });
}

function appendChatBubble(role, content, author, execution = null) {
  const container = document.getElementById("chat-messages");
  container.querySelector(".empty-state")?.remove();

  const bubble = document.createElement("div");
  bubble.className = `msg-bubble msg-${role}`;
  const metrics = execution ? `${execution.total_tokens || 0} tokens • ${execution.duration_ms || 0}ms` : "";
  bubble.innerHTML = `
    <div class="msg-meta">
      <strong>${escapeHtml(author)}</strong>
      <span>${escapeHtml(metrics)}</span>
    </div>
    <div class="msg-body">${escapeHtml(content)}</div>
  `;

  if (role === "assistant" && execution) {
    const actions = document.createElement("div");
    actions.style.marginTop = "0.5rem";
    actions.style.display = "flex";
    actions.style.gap = "0.5rem";

    const inspectBtn = document.createElement("button");
    inspectBtn.className = "btn btn-ghost small-btn";
    inspectBtn.type = "button";
    inspectBtn.textContent = "📡 Execution Details";
    inspectBtn.onclick = () => openExecutionMonitor(execution.id);

    const speakBtn = document.createElement("button");
    speakBtn.className = "btn btn-ghost small-btn";
    speakBtn.type = "button";
    speakBtn.textContent = "🔊 Read Aloud";
    speakBtn.onclick = () => synthesizeAndPlay(content);

    actions.append(inspectBtn, speakBtn);
    bubble.appendChild(actions);
  }
  container.appendChild(bubble);
  container.scrollTop = container.scrollHeight;
}

// --- Image Workspace ---
function initImageWorkspace() {
  const dropzone = document.getElementById("image-dropzone");
  const fileInput = document.getElementById("image-file-input");
  const previewGrid = document.getElementById("image-preview-grid");

  function addImages(files) {
    Array.from(files).forEach((f) => {
      if (f.type.startsWith("image/")) state.imageQueue.push(f);
    });
    renderImagePreviews();
  }

  function renderImagePreviews() {
    previewGrid.innerHTML = "";
    state.imageQueue.forEach((file, idx) => {
      const card = document.createElement("div");
      card.className = "preview-item";
      const img = document.createElement("img");
      img.src = URL.createObjectURL(file);
      const rm = document.createElement("button");
      rm.className = "preview-remove";
      rm.type = "button";
      rm.textContent = "✕";
      rm.onclick = () => {
        state.imageQueue.splice(idx, 1);
        renderImagePreviews();
      };
      card.append(img, rm);
      previewGrid.appendChild(card);
    });
  }

  fileInput.onchange = () => addImages(fileInput.files);
  dropzone.ondragover = (e) => { e.preventDefault(); dropzone.classList.add("dragover"); };
  dropzone.ondragleave = () => dropzone.classList.remove("dragover");
  dropzone.ondrop = (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    addImages(e.dataTransfer.files);
  };

  document.getElementById("analyze-images-btn").onclick = async () => {
    if (!state.imageQueue.length) return showToast("Upload at least one image first.", true);
    const out = document.getElementById("image-analysis-output");
    out.textContent = "Analyzing image(s) with Vision AI...";

    const form = new FormData();
    state.imageQueue.forEach((f) => form.append("images", f));
    form.append("prompt", document.getElementById("image-prompt-input").value.trim() || "What is happening in this image?");
    form.append("mode", document.getElementById("image-task-mode").value);

    try {
      const data = await apiFetch("/api/images/analyze", { method: "POST", body: form });
      const a = data.analysis;
      out.innerHTML = `
        <strong>Summary</strong>\n${escapeHtml(a.summary)}\n\n
        <strong>Answer</strong>\n${escapeHtml(a.answer)}\n\n
        <strong>Detected Objects</strong>\n${(a.detected_objects || []).map((o) => `<span class="pill">${escapeHtml(o)}</span>`).join(" ") || "None"}\n\n
        <strong>Extracted OCR Text</strong>\n<pre style="background:var(--bg);padding:0.7rem;border-radius:8px;overflow:auto;">${escapeHtml(a.extracted_text || "(No text detected)")}</pre>\n
        <div class="muted small">Model: ${escapeHtml(a.model)} • Tokens: ${a.total_tokens || 0} • Latency: ${a.latency_ms || 0}ms</div>
      `;
    } catch (err) {
      out.textContent = `Error: ${err.message}`;
      showToast(err.message, true);
    }
  };

  document.getElementById("image-pipeline-btn").onclick = async () => {
    if (!state.imageQueue.length) return showToast("Upload at least one image first.", true);
    try {
      const uploaded = await uploadFilesToServer(state.imageQueue);
      const prompt = document.getElementById("image-prompt-input").value.trim()
        || "Analyze this image, extract the text, and prepare a research summary.";
      await launchOrchestratedExecution({
        prompt,
        agents: ["image", "research", "writing"],
        mode: "sequential",
        fileIds: uploaded.map((f) => f.id),
        options: { image_mode: document.getElementById("image-task-mode").value },
      });
    } catch (err) {
      showToast(err.message, true);
    }
  };
}

// --- Voice Workspace ---
function initVoiceWorkspace() {
  let mediaRecorder = null;
  let chunks = [];
  let audioCtx = null;
  let analyser = null;
  let animId = null;

  const startBtn = document.getElementById("rec-start-btn");
  const stopBtn = document.getElementById("rec-stop-btn");
  const badge = document.getElementById("rec-status-badge");
  const submitBtn = document.getElementById("voice-submit-btn");
  const canvas = document.getElementById("voice-visualizer");
  const ctx2d = canvas.getContext("2d");

  function drawIdleWave() {
    ctx2d.clearRect(0, 0, canvas.width, canvas.height);
    ctx2d.strokeStyle = "#6366f1";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    ctx2d.moveTo(0, canvas.height / 2);
    ctx2d.lineTo(canvas.width, canvas.height / 2);
    ctx2d.stroke();
  }
  drawIdleWave();

  function drawLiveWave() {
    if (!analyser) return;
    const buf = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteTimeDomainData(buf);
    ctx2d.clearRect(0, 0, canvas.width, canvas.height);
    ctx2d.strokeStyle = "#22c55e";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    const step = canvas.width / buf.length;
    for (let i = 0; i < buf.length; i++) {
      const y = (buf[i] / 128.0) * (canvas.height / 2);
      if (i === 0) ctx2d.moveTo(0, y);
      else ctx2d.lineTo(i * step, y);
    }
    ctx2d.stroke();
    animId = requestAnimationFrame(drawLiveWave);
  }

  startBtn.onclick = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunks = [];
      mediaRecorder = new MediaRecorder(stream);
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = audioCtx.createMediaStreamSource(stream);
      analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      src.connect(analyser);
      drawLiveWave();

      mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
      mediaRecorder.onstop = () => {
        cancelAnimationFrame(animId);
        drawIdleWave();
        stream.getTracks().forEach((t) => t.stop());
        state.recordedBlob = new Blob(chunks, { type: "audio/webm" });
        state.recordedFilename = "mic_recording.webm";
        const box = document.getElementById("recorded-audio-box");
        box.classList.remove("hidden");
        document.getElementById("voice-input-player").src = URL.createObjectURL(state.recordedBlob);
        submitBtn.disabled = false;
        badge.textContent = "Recorded";
        badge.className = "pill status-completed";
      };

      mediaRecorder.start();
      startBtn.disabled = true;
      stopBtn.disabled = false;
      badge.textContent = "Recording...";
      badge.className = "pill status-running";
    } catch (err) {
      showToast(`Microphone error: ${err.message}`, true);
    }
  };

  stopBtn.onclick = () => {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
      startBtn.disabled = false;
      stopBtn.disabled = true;
    }
  };

  document.getElementById("voice-file-input").onchange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    state.recordedBlob = file;
    state.recordedFilename = file.name;
    document.getElementById("recorded-audio-box").classList.remove("hidden");
    document.getElementById("voice-input-player").src = URL.createObjectURL(file);
    submitBtn.disabled = false;
    badge.textContent = `Loaded: ${file.name}`;
  };

  submitBtn.onclick = async () => {
    if (!state.recordedBlob) return;
    const outBox = document.getElementById("voice-transcript-box");
    outBox.textContent = "Transcribing audio with Groq Whisper...";

    const form = new FormData();
    form.append("audio", state.recordedBlob, state.recordedFilename);
    form.append("process_with_agent", document.getElementById("voice-run-agent-chk").checked ? "true" : "false");
    form.append("generate_tts", document.getElementById("voice-tts-chk").checked ? "true" : "false");

    try {
      const data = await apiFetch("/api/voice/transcribe", { method: "POST", body: form });
      const tr = data.transcription;
      let html = `<strong>Transcript (${escapeHtml(tr.model)}, ${tr.latency_ms}ms)</strong>\n${escapeHtml(tr.text)}\n`;

      if (data.execution) {
        const resp = (data.execution.agent_responses || [])[0];
        html += `\n<strong>Voice AI Agent Response</strong>\n${escapeHtml(data.execution.final_output)}\n`;
        const ttsUrl = resp?.structured?.tts?.audio_url;
        if (ttsUrl) {
          document.getElementById("tts-output-box").classList.remove("hidden");
          const player = document.getElementById("tts-audio-player");
          player.src = fileUrlWithToken(ttsUrl);
          player.play().catch(() => {});
        } else if (resp?.structured?.tts_warning) {
          html += `\n<span class="muted small">${escapeHtml(resp.structured.tts_warning)}</span>`;
        }
      }
      outBox.innerHTML = html;
    } catch (err) {
      outBox.textContent = `Error: ${err.message}`;
      showToast(err.message, true);
    }
  };

  document.getElementById("tts-generate-btn").onclick = () => {
    const txt = document.getElementById("tts-text-input").value.trim();
    if (!txt) return showToast("Enter text to synthesize.", true);
    synthesizeAndPlay(txt);
  };
}

async function synthesizeAndPlay(text) {
  const voice = document.getElementById("tts-voice-select").value;
  try {
    const data = await apiFetch("/api/voice/synthesize", {
      method: "POST",
      body: JSON.stringify({ text: text.slice(0, 3500), voice }),
    });
    const box = document.getElementById("tts-output-box");
    box.classList.remove("hidden");
    const player = document.getElementById("tts-audio-player");
    player.src = fileUrlWithToken(data.tts.audio_url);
    player.play().catch(() => {});
    showToast("TTS audio generated via Groq Orpheus.");
  } catch (err) {
    showToast(`TTS API failed (${err.message}). Using browser speech fallback.`, true);
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(text.slice(0, 1200)));
    }
  }
}

// --- Conversation History ---
async function loadConversations() {
  const list = document.getElementById("history-list");
  try {
    const data = await apiFetch("/api/conversations");
    const convs = data.conversations || [];
    if (!convs.length) {
      list.innerHTML = '<div class="empty-state">No saved conversations yet.</div>';
      return;
    }
    list.innerHTML = "";
    convs.forEach((c) => {
      const row = document.createElement("div");
      row.className = "list-row";
      row.innerHTML = `
        <div>
          <strong>${escapeHtml(c.title)}</strong>
          <div class="muted small">${c.message_count || 0} messages • Updated ${escapeHtml(c.updated_at)}</div>
        </div>
        <div class="toolbar-group">
          <button class="btn btn-secondary small-btn open-btn" type="button">View</button>
          <button class="btn btn-ghost small-btn del-btn" type="button">🗑️</button>
        </div>
      `;
      row.querySelector(".open-btn").onclick = () => viewConversationDetail(c.id);
      row.querySelector(".del-btn").onclick = async () => {
        await apiFetch(`/api/conversations/${c.id}`, { method: "DELETE" });
        loadConversations();
        refreshDashboard();
      };
      list.appendChild(row);
    });
  } catch (err) {
    showToast(err.message, true);
  }
}

async function viewConversationDetail(convId) {
  const data = await apiFetch(`/api/conversations/${convId}`);
  const conv = data.conversation;
  const detail = document.getElementById("history-detail");
  detail.innerHTML = (conv.messages || [])
    .map((m) => `<div style="margin-bottom:0.85rem;"><strong>${escapeHtml(m.role.toUpperCase())}</strong> <span class="muted small">${escapeHtml(m.created_at)}</span><div>${escapeHtml(m.content)}</div></div>`)
    .join("<hr class='divider'>") || "No messages.";

  const resumeBtn = document.getElementById("resume-conv-btn");
  resumeBtn.classList.remove("hidden");
  resumeBtn.onclick = () => {
    state.currentConversationId = conv.id;
    document.getElementById("chat-conv-label").textContent = `Session: ${conv.id}`;
    const chatBox = document.getElementById("chat-messages");
    chatBox.innerHTML = "";
    (conv.messages || []).forEach((m) => appendChatBubble(m.role, m.content, m.role === "user" ? "You" : (m.agent_id || "Assistant")));
    navigateTo("chat");
  };
}

// --- Settings & Agent Configuration ---
async function loadSettings() {
  try {
    const data = await apiFetch("/api/settings");
    const s = data.settings;
    const cat = data.catalog;
    state.settingsCatalog = cat;

    document.getElementById("provider-health-cards").innerHTML = `
      <div class="list-row">
        <div><strong>Groq Cloud API</strong><div class="muted small">Key: <code>${escapeHtml(s.groq_key_preview)}</code></div></div>
        <span class="pill ${s.groq_configured ? "status-completed" : "status-failed"}">${s.groq_configured ? "Configured" : "Missing"}</span>
      </div>
      <div class="list-row">
        <div><strong>Hugging Face Inference</strong><div class="muted small">Key: <code>${escapeHtml(s.hf_key_preview)}</code></div></div>
        <span class="pill ${s.hf_configured ? "status-completed" : "status-failed"}">${s.hf_configured ? "Configured" : "Missing"}</span>
      </div>
    `;

    const fillSelect = (id, items, selected) => {
      const sel = document.getElementById(id);
      const list = Array.from(new Set([...(items || []), selected].filter(Boolean)));
      sel.innerHTML = list.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
      if (selected) sel.value = selected;
    };

    document.getElementById("set-default-provider").value = s.default_provider;
    fillSelect("set-text-model", cat.groq_text, s.text_model);
    fillSelect("set-hf-model", cat.huggingface_text, s.hf_text_model);
    fillSelect("set-vision-model", cat.vision, s.vision_model);
    fillSelect("set-stt-model", cat.stt, s.stt_model);
    fillSelect("set-tts-model", cat.tts, s.tts_model);
    fillSelect("set-tts-voice", cat.tts_voices, s.tts_voice);
    fillSelect("tts-voice-select", cat.tts_voices, s.tts_voice);
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderAgentSettings() {
  const wrap = document.getElementById("agent-settings-list");
  wrap.innerHTML = "";
  state.agents.forEach((ag) => {
    const box = document.createElement("details");
    box.className = "list-row";
    box.style.flexDirection = "column";
    box.style.alignItems = "stretch";
    box.innerHTML = `
      <summary style="cursor:pointer;display:flex;justify-content:space-between;align-items:center;">
        <strong>${ICON_MAP[ag.icon] || "🤖"} ${escapeHtml(ag.name)}</strong>
        <span class="pill ${ag.enabled ? "status-completed" : "status-failed"}">${ag.enabled ? "Enabled" : "Disabled"}</span>
      </summary>
      <div style="margin-top:0.8rem;display:flex;flex-direction:column;gap:0.55rem;">
        <label class="checkbox-label"><input type="checkbox" class="ag-en" ${ag.enabled ? "checked" : ""}/> Enabled</label>
        <div class="two-col-tight">
          <label>Provider
            <select class="ag-prov">
              <option value="groq" ${ag.provider === "groq" ? "selected" : ""}>groq</option>
              <option value="huggingface" ${ag.provider === "huggingface" ? "selected" : ""}>huggingface</option>
            </select>
          </label>
          <label>Temperature
            <input type="number" class="ag-temp" min="0" max="1.5" step="0.05" value="${ag.temperature}" />
          </label>
        </div>
        <label>Model ID <input type="text" class="ag-model" value="${escapeHtml(ag.model)}" /></label>
        <label>System Prompt <textarea rows="2" class="ag-prompt">${escapeHtml(ag.system_prompt)}</textarea></label>
        <button class="btn btn-secondary small-btn save-ag-btn" type="button">Save Agent</button>
      </div>
    `;
    box.querySelector(".save-ag-btn").onclick = async () => {
      try {
        await apiFetch(`/api/agents/${ag.agent_id}`, {
          method: "PUT",
          body: JSON.stringify({
            enabled: box.querySelector(".ag-en").checked,
            provider: box.querySelector(".ag-prov").value,
            temperature: parseFloat(box.querySelector(".ag-temp").value),
            model: box.querySelector(".ag-model").value.trim(),
            system_prompt: box.querySelector(".ag-prompt").value.trim(),
          }),
        });
        showToast(`${ag.name} updated.`);
        await loadAgents();
      } catch (err) {
        showToast(err.message, true);
      }
    };
    wrap.appendChild(box);
  });
}

function initSettingsForm() {
  document.getElementById("settings-form").onsubmit = async (e) => {
    e.preventDefault();
    try {
      await apiFetch("/api/settings", {
        method: "PUT",
        body: JSON.stringify({
          default_provider: document.getElementById("set-default-provider").value,
          text_model: document.getElementById("set-text-model").value,
          hf_text_model: document.getElementById("set-hf-model").value,
          vision_model: document.getElementById("set-vision-model").value,
          stt_model: document.getElementById("set-stt-model").value,
          tts_model: document.getElementById("set-tts-model").value,
          tts_voice: document.getElementById("set-tts-voice").value,
        }),
      });
      showToast("Platform model settings saved.");
      await loadSettings();
    } catch (err) {
      showToast(err.message, true);
    }
  };
}

// --- Boot ---
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initAuthHandlers();
  initAgentSelectionHandlers();
  initChatHandlers();
  initImageWorkspace();
  initVoiceWorkspace();
  initSettingsForm();

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.view));
  });
  document.getElementById("mobile-menu-btn").onclick = () => document.getElementById("sidebar").classList.add("open");
  document.getElementById("mobile-close-btn").onclick = () => document.getElementById("sidebar").classList.remove("open");
  document.getElementById("refresh-history-btn").onclick = loadConversations;

  bootstrapAuth();
});
