/**
 * Stanley — Module Assistant (page "Assistant vocal").
 * Chat temps réel via WebSocket (géré par main.ts), affichage historique, appels d'outils,
 * interruption / pause / reprise de la voix.
 */

export interface AssistantApi {
  sendText: (text: string) => void;
  interrupt: () => Promise<void>;
  pause: () => Promise<void>;
  resume: () => Promise<void>;
  history: () => Promise<Array<{ id: number; role: string; content: string; ts: string }>>;
  clearHistory: () => Promise<void>;
}

export function createAssistant(
  container: HTMLElement,
  opts: {
    api: AssistantApi;
    setVoiceState: (state: string, extra?: any) => void;
    onReply: (text: string, source: string, action?: string, data?: any) => void;
  },
): { init: () => void; dispose: () => void; addUser: (text: string) => void; addAssistant: (text: string, meta?: string) => void; refreshHistory: () => Promise<void> } {
  const api = opts.api;
  let disposed = false;
  const $ = (id: string) => document.getElementById(id);
  const chatLog = $("chat-log-page") as HTMLElement | null;
  const input = $("chat-input-page") as HTMLInputElement | null;
  const btnSend = $("btn-send-page") as HTMLButtonElement | null;
  const btnInterrupt = $("btn-interrupt-page") as HTMLButtonElement | null;
  const btnPause = $("btn-pause-page") as HTMLButtonElement | null;
  const btnResume = $("btn-resume-page") as HTMLButtonElement | null;
  const historyPanel = $("history-panel-page") as HTMLElement | null;
  const historyList = $("history-list-page") as HTMLElement | null;
  const btnHistClear = $("btn-history-clear-page") as HTMLButtonElement | null;
  const toolCalls = $("tool-calls-page") as HTMLElement | null;

  let pendingUserId: number | null = null;

  function escapeHtml(t: string) {
    return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c] || c));
  }

  function addUser(text: string) {
    if (!chatLog) return;
    const div = document.createElement("div");
    div.className = "chat-msg user pending";
    div.innerHTML = `<div>${escapeHtml(text)}</div><div class="meta">Vous · ${new Date().toLocaleTimeString("fr-FR")}</div>`;
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
    pendingUserId = null;
  }

  function addAssistant(text: string, meta?: string) {
    if (!chatLog) return;
    const div = document.createElement("div");
    div.className = "chat-msg assistant";
    div.innerHTML = `<div>${escapeHtml(text)}</div>${meta ? `<div class="meta">${escapeHtml(meta)}</div>` : ""}`;
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  async function refreshHistory() {
    if (!historyList) return;
    try {
      const msgs = await api.history();
      historyList.innerHTML = "";
      for (const m of msgs.slice(0, 30).reverse()) {
        const div = document.createElement("div");
        div.className = "history-item";
        div.textContent = `${m.role === "user" ? "Vous" : "Stanley"} : ${m.content}`;
        historyList.appendChild(div);
      }
    } catch { /* ignore */ }
  }

  function init() {
    if (btnSend && input) {
      btnSend.addEventListener("click", () => { const t = input.value.trim(); if (t) { input.value = ""; api.sendText(t); addUser(t); } });
      input.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); const t = input.value.trim(); if (t) { input.value = ""; api.sendText(t); addUser(t); } } });
    }
    if (btnInterrupt) btnInterrupt.addEventListener("click", async () => { try { await api.interrupt(); } catch { } });
    if (btnPause) btnPause.addEventListener("click", async () => { try { await api.pause(); } catch { } });
    if (btnResume) btnResume.addEventListener("click", async () => { try { await api.resume(); } catch { } });
    if (btnHistClear) btnHistClear.addEventListener("click", async () => { if (confirm("Effacer l'historique ?")) { await api.clearHistory(); await refreshHistory(); } });
    // Panneau historique toggle via double-clic zone
    if (historyPanel) historyPanel.style.display = "none";
  }

  function dispose() { disposed = true; }

  return { init, dispose: (dispose as any), addUser, addAssistant, refreshHistory };
}
