import "./style.css";
import { initBackground, type BackgroundHandle } from "./bg";
import { createNotes } from "./notes";
import { createScene3D, Scene3DApi } from "./scene3d";
import { createSettings, formatSettingsError } from "./settings";
import { createAssistant } from "./assistant";
import { createHologram, type HologramController } from "./hologram";
import { createScenePanels } from "./panels";
import { createEvolve, type EvolveController } from "./evolve";

// ---------------------------------------------------------------------------
// Types des messages serveur
// ---------------------------------------------------------------------------
interface GestureSettings {
  pinch_enter_ratio: number;
  pinch_exit_ratio: number;
  require_palm_facing: boolean;
  flip_handedness_label: boolean;
}

interface Snapshot {
  ts: number;
  hand_present: boolean;
  handedness: string;
  confidence: number;
  extended: boolean[];
  finger_count: number;
  pinch_ratio: number;
  pinch_raw: boolean;
  open_raw: boolean;
  fist_raw: boolean;
  palm_facing: boolean;
  open_active: boolean;
  fist_active: boolean;
  pinch_active: boolean;
  pointer: [number, number];
  hand_size: number;
  events: string[];
  fps: number;
  inference_ms: number;
  latency_ms: number;
  pinch_enter: number;
  pinch_exit: number;
  hand_count?: number;
  primary_index?: number;
  hands?: Array<{
    handedness: string;
    confidence: number;
    pointer: [number, number];
    finger_count: number;
    palm_facing: boolean;
    hand_size: number;
    thumb_extended: boolean;
  }>;
}

interface FaceInfo {
  track_id?: number;
  known: boolean;
  name: string | null;
  score: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

interface FacesState {
  count: number;
  faces: FaceInfo[];
  ts: number;
  recognition: boolean;
}

interface CameraStatus {
  status: string;
  error?: string | null;
  backend?: string | null;
  fps?: number;
}

interface AgentSettings {
  enabled?: boolean;
  observation_enabled?: boolean;
  spontaneous_enabled?: boolean;
  exploration_enabled?: boolean;
  visual_memory_enabled?: boolean;
}

interface LedStatus {
  supported: boolean;
  requested_state: string;
  requested_color: string;
  applied: boolean;
  actual: string;
  reason: string;
}

interface VisualObject {
  name: string;
  description?: string;
  location?: string;
  confidence?: number;
  last_seen?: string;
  user_info?: string;
}

interface VisualMemoryStats {
  objects?: number;
  observations?: number;
  session_observations?: number;
}

interface AgentStatus {
  emergency: boolean;
  camera?: { mode?: string; position?: { pan: number; tilt: number; zoom: number } };
  led?: LedStatus;
  proactive?: Record<string, unknown>;
  visual_memory?: VisualMemoryStats;
  settings?: AgentSettings;
}

interface StatusPayload {
  camera: CameraStatus;
  menu: { menu_open: boolean };
  gesture: Partial<Snapshot>;
  settings: {
    gestures: GestureSettings;
    audio?: { voice_answers?: boolean; silence_ms?: number; max_record_s?: number };
    agent?: AgentSettings;
  };
  voice?: Record<string, unknown> & { state?: string; paused?: boolean };
  memory?: Record<string, number>;
  vision_active?: Record<string, unknown>;
  agent?: AgentStatus;
  led?: LedStatus;
  visual_memory?: VisualMemoryStats;
  faces?: FacesState & { snapshot?: FacesState };
  scene3d?: { mode?: string; revision?: number; selected_id?: number | null; count?: number };
  generation?: { procedural?: { available: boolean }; adapter?: { available: boolean; mode: string } };
}

interface MenuItemDef {
  id: string;
  label: string;
  sub: string;
  hint: string;
  icon: string;
}

interface ServerMessage {
  type: string;
  [key: string]: any;
}

// ---------------------------------------------------------------------------
// Utilitaires
// ---------------------------------------------------------------------------
function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Élément introuvable : ${id}`);
  return node as T;
}

const ESCAPES: Record<string, string> = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => ESCAPES[c] ?? c);
}

function toast(text: string, kind: "info" | "success" | "warn" = "info"): void {
  const toastEl = el<HTMLElement>("toast");
  toastEl.textContent = text;
  toastEl.className = `toast show${kind === "info" ? "" : ` ${kind}`}`;
  if (toastTimer) window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toastEl.classList.remove("show"), 3000);
}

function logEvent(text: string, kind = ""): void {
  const ul = el<HTMLUListElement>("event-log");
  const li = document.createElement("li");
  if (kind) li.className = kind;
  li.innerHTML = `<span>${new Date().toLocaleTimeString("fr-FR")}</span><span>${escapeHtml(text)}</span>`;
  ul.prepend(li);
  while (ul.children.length > 10) ul.lastElementChild?.remove();
}

function tickClock(): void {
  const now = new Date();
  const ct = document.getElementById("clock-time");
  const cd = document.getElementById("clock-date");
  if (ct) ct.textContent = now.toLocaleTimeString("fr-FR");
  if (cd) cd.textContent = now.toLocaleDateString("fr-FR", { weekday: "short", day: "2-digit", month: "short" });
}

// ---------------------------------------------------------------------------
// Éléments & état
// ---------------------------------------------------------------------------
const stage = el<HTMLElement>("stage");
const cursor = el<HTMLElement>("cursor");
const previewImg = el<HTMLImageElement>("preview");
const previewWrap = el<HTMLElement>("preview-wrap");
const previewOverlay = el<HTMLElement>("preview-overlay");
const connState = el<HTMLElement>("conn-state");
const vuFill = el<HTMLDivElement>("vu-fill");
const visionDesc = el<HTMLDivElement>("vision-desc");
const visionActiveCheckbox = el<HTMLInputElement>("in-vision-active");

const camModeSelect = el<HTMLSelectElement>("cam-mode");
const camHomeBtn = el<HTMLButtonElement>("cam-home");
const camPosText = el<HTMLDivElement>("cam-pos-text");

const emergencyBtn = el<HTMLButtonElement>("btn-emergency");
const agentEnabledCb = el<HTMLInputElement>("in-agent-enabled");
const agentObservationCb = el<HTMLInputElement>("in-agent-observation");
const agentSpontaneousCb = el<HTMLInputElement>("in-agent-spontaneous");
const agentExplorationCb = el<HTMLInputElement>("in-agent-exploration");
const agentMemoryCb = el<HTMLInputElement>("in-agent-memory");
const agentApplyBtn = el<HTMLButtonElement>("btn-agent-apply");
const agentResumeBtn = el<HTMLButtonElement>("btn-agent-resume");
const memoryClearBtn = el<HTMLButtonElement>("btn-memory-clear");
const agentStateText = el<HTMLElement>("agent-state-text");
const agentLedText = el<HTMLElement>("agent-led-text");
const visualMemoryList = el<HTMLUListElement>("visual-memory-list");
let agentEmergency = false;
let backgroundHandle: BackgroundHandle | null = null;

const pagesEl = el<HTMLElement>("pages");

let ws: WebSocket | null = null;
let menuOpen = false;
let hoveredId: string | null = null;
let currentPage: string | null = null;
let camStatus = "unknown";
let previewActive = false;
let snapshot: Snapshot | null = null;
let vuTimer: number | undefined;
let voiceState = "off";
let wasPinching = false;

// Modules pages
let notesMod: any = null;
let scene3dMod: any = null;
let settingsMod: any = null;
let assistantMod: any = null;
let holoMod: HologramController | null = null;
let evolveMod: EvolveController | null = null;

// ---------------------------------------------------------------------------
// Construction du menu & des doigts
// ---------------------------------------------------------------------------
const MENU_ITEMS: MenuItemDef[] = [
  {
    id: "assistant",
    label: "Assistant",
    sub: "Dialogue vocal",
    hint: "conversation, notes, scène 3D, regarde-moi.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H9l-5 4V6z"/><path d="M8 9h8M8 12h5"/></svg>',
  },
  {
    id: "notes",
    label: "Notes",
    sub: "Mémo intelligent",
    hint: "CRUD, dossiers, IA, recherche.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="3" width="14" height="18" rx="2"/><path d="M9 8h6M9 12h6M9 16h4"/></svg>',
  },
  {
    id: "scene",
    label: "Scène 3D",
    sub: "LAB · AR CAM · AR SCREEN",
    hint: "éditeur 3D, ancrage, manipulation.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.5l8.5 4.75v9.5L12 21.5l-8.5-4.75v-9.5L12 2.5z"/><path d="M3.5 7.25L12 12l8.5-4.75M12 12v9.5"/></svg>',
  },
  {
    id: "settings",
    label: "Réglages",
    sub: "Centre de configuration",
    hint: "IA, caméra, vision, audio, apparence, confidentialité, visages.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/></svg>',
  },
];
const ANGLES = [-150, -30, 30, 150];
const FINGER_LABELS = ["Pouce", "Index", "Majeur", "Annul.", "Auric."];

const itemEls: { def: MenuItemDef; node: HTMLElement }[] = [];
const fingerEls: HTMLElement[] = [];

let toastTimer: number | undefined;

function buildMenu(): void {
  const menu = el("menu");
  for (const def of MENU_ITEMS) {
    const node = document.createElement("div");
    node.className = "menu-item";
    node.dataset.id = def.id;
    node.innerHTML =
      `<div class="item-icon">${def.icon}</div>` +
      `<div class="item-label">${escapeHtml(def.label)}</div>` +
      `<div class="item-sub">${escapeHtml(def.sub)}</div>`;
    menu.appendChild(node);
    itemEls.push({ def, node });
  }
}

function layoutMenu(): void {
  const rect = stage.getBoundingClientRect();
  const cx = rect.width / 2;
  const cy = rect.height / 2;
  const radius = Math.max(150, Math.min(rect.width * 0.31, rect.height * 0.34));
  itemEls.forEach(({ node }, i) => {
    const a = (ANGLES[i] * Math.PI) / 180;
    node.style.left = `${cx + Math.cos(a) * radius}px`;
    node.style.top = `${cy + Math.sin(a) * radius}px`;
  });
}

function renderFingers(): void {
  const container = el("fingers");
  FINGER_LABELS.forEach((label) => {
    const node = document.createElement("div");
    node.className = "finger";
    node.innerHTML = `<i></i><span>${label}</span>`;
    container.appendChild(node);
    fingerEls.push(node);
  });
}

// ---------------------------------------------------------------------------
// Menu & sélection
// ---------------------------------------------------------------------------
function setMenuOpen(open: boolean): void {
  if (open && currentPage) return;
  if (menuOpen === open) return;
  menuOpen = open;
  stage.classList.toggle("menu-open", open);
  (window as any).bg?.setMenuOpen?.(open);
  if (!open) {
    for (const { node } of itemEls) node.classList.remove("hovered", "selected");
    hoveredId = null;
    cursor.classList.remove("hovering");
  }
}

function updateHover(px: number, py: number): void {
  let best: HTMLElement | null = null;
  let bestDist = Infinity;
  if (menuOpen) {
    for (const { node } of itemEls) {
      const r = node.getBoundingClientRect();
      const d = Math.hypot(px - (r.left + r.width / 2), py - (r.top + r.height / 2));
      if (d < 165 && d < bestDist) {
        best = node;
        bestDist = d;
      }
    }
  }
  for (const { node } of itemEls) node.classList.toggle("hovered", node === best);
  hoveredId = best ? (best.dataset.id ?? null) : null;
  cursor.classList.toggle("hovering", hoveredId !== null);
}

function showPage(id: string): void {
  pagesEl.style.display = "none";
  currentPage = null;
  document.querySelectorAll<HTMLElement>(".page").forEach((p) => p.classList.add("hidden"));
  const page = document.getElementById(`page-${id}`);
  if (page) {
    page.classList.remove("hidden");
    pagesEl.style.display = "block";
    currentPage = id;
  }
  document.querySelectorAll<HTMLButtonElement>(".primary-nav-link").forEach((link) => {
    const active = link.dataset.page === id;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  setMenuOpen(false);
  stage.classList.toggle("page-open", currentPage !== null);
  backgroundHandle?.setPaused(true);
  wsSend({ type: "menu_close" });
  logEvent(`MENU : ${id}`, "sel");

  // Initialisation paresseuse des modules de page
  if (id === "notes" && !notesMod) {
    notesMod = createNotes(el("page-notes"), {
      api: notesApi(),
      onChange: () => void 0,
    });
    notesMod.init();
  }
  if (id === "scene" && !scene3dMod) {
    scene3dMod = createScene3D(el("scene3d-viewport"), {
      onSelect: (id: number | null) => {
        // reflété dans les propriétés par main via updateState ; pas de DOM ici.
      },
      onObjectAdded: () => refreshScene3D(),
      api: scene3dApi(),
    });
    scene3dMod.setApi(scene3dApi());
    scene3dMod.init();
    startAnchorPoll();
  }
  if (id === "scene") void refreshScene3D(); // charge les objets à chaque ouverture
  if (id === "assistant" && !assistantMod) {
    assistantMod = createAssistant(el("page-assistant"), {
      api: assistantApi(),
      setVoiceState: (s, extra) => setVoiceState(s, extra),
      onReply: (t, source, action, data) => {
        addChatAssistant(t, action);
        if (data && data.tool_calls) renderToolCalls(data.tool_calls);
      },
    });
    assistantMod.init();
    assistantMod.refreshHistory();
  }
  if (id === "evolve") {
    if (!evolveMod) {
      evolveMod = createEvolve(el("evolve-root"), { toast });
      evolveMod.init();
    }
    void evolveMod.refresh();
  }
}

function hidePage(): void {
  pagesEl.style.display = "none";
  document.querySelectorAll<HTMLElement>(".page").forEach((p) => p.classList.add("hidden"));
  currentPage = null;
  stage.classList.remove("page-open");
  backgroundHandle?.setPaused(false);
  document.querySelectorAll<HTMLButtonElement>(".primary-nav-link").forEach((link) => {
    link.classList.remove("active");
    link.removeAttribute("aria-current");
  });
  if (!menuOpen) {
    const idle = el("idle-hint");
    idle.style.opacity = "1";
    idle.style.pointerEvents = "auto";
  }
}

function selectHovered(): void {
  const entry = itemEls.find(({ def }) => def.id === hoveredId);
  if (!entry) {
    toast("Pincement détecté — vise un élément du menu", "warn");
    logEvent("PINCEMENT (hors élément)", "warn");
    return;
  }
  entry.node.classList.remove("selected");
  void entry.node.offsetWidth;
  entry.node.classList.add("selected");
  window.setTimeout(() => entry.node.classList.remove("selected"), 700);
  showPage(entry.def.id);
}

// ---------------------------------------------------------------------------
// Diagnostic
// ---------------------------------------------------------------------------
const SCALE = 1.5;
function updateMarkers(enter: number, exit: number): void {
  const pct = (v: number) => `${Math.max(0, Math.min(100, (v / SCALE) * 100))}%`;
  const enterEl = document.getElementById("marker-enter");
  const exitEl = document.getElementById("marker-exit");
  const zone = document.getElementById("gauge-zone");
  if (enterEl) enterEl.style.left = pct(enter);
  if (exitEl) exitEl.style.left = pct(exit);
  if (zone) { zone.style.left = pct(enter); zone.style.width = pct(Math.max(0, exit - enter)); }
}

function setState(id: string, raw: boolean, active: boolean): void {
  const node = document.getElementById(id);
  if (!node) return;
  node.classList.toggle("raw", raw);
  node.classList.toggle("active", active);
}

function setPill(id: string, kind: "ok" | "warn" | "err" | "active" | "", text?: string): void {
  const pill = document.getElementById(id);
  if (!pill) return;
  pill.classList.remove("ok", "warn", "err", "active");
  if (kind) pill.classList.add(kind);
  if (text !== undefined) {
    const b = pill.querySelector("b");
    if (b) b.textContent = text;
  }
}

function updatePills(): void {
  const camMap: Record<string, { kind: "ok" | "warn" | "err"; text: string }> = {
    running: { kind: "ok", text: "active" },
    starting: { kind: "warn", text: "démarrage" },
    error: { kind: "err", text: "erreur" },
    stopped: { kind: "warn", text: "arrêtée" },
  };
  const cam = camMap[camStatus] ?? { kind: "warn" as const, text: "hors ligne" };
  setPill("pill-cam", cam.kind, cam.text);

  const fps = snapshot?.fps ?? 0;
  setPill("pill-fps", fps >= 24 ? "ok" : "warn", fps > 0 ? `${fps.toFixed(0)}` : "–");

  const handCount = snapshot?.hand_count ?? (snapshot?.hand_present ? 1 : 0);
  setPill(
    "pill-hand",
    handCount > 0 ? "active" : "",
    handCount > 1 ? `${handCount} présentes` : handCount === 1 ? "présente" : "absente"
  );

  let gesture = "aucun";
  if (snapshot?.pinch_active) gesture = "pincement";
  else if (snapshot?.open_active) gesture = "main ouverte";
  else if (snapshot?.fist_active) gesture = "poing";
  else if (snapshot?.pinch_raw) gesture = "pincement (brut)";
  setPill("pill-gesture", snapshot?.pinch_active || snapshot?.open_active || snapshot?.fist_active ? "active" : "", gesture);
}

// Visages
function updateFacesPill(state: FacesState | null) {
  const b = document.getElementById("faces-text");
  if (!b) return;
  if (!state) { b.textContent = "–"; setPill("pill-faces", ""); return; }
  const known = state.faces.filter(f => f.known).length;
  b.textContent = `${state.count} (${known} connu${known > 1 ? "es" : ""})`;
  setPill("pill-faces", state.count > 0 ? (known > 0 ? "ok" : "warn") : "", known > 0 ? `${known} reconnu${known > 1 ? "es" : ""}` : state.count > 0 ? "détecté" : "–");
}

// Ancrage
function updateAnchorBadge(status: string) {
  const elBadge = document.getElementById("scene-anchor-badge");
  const elLabel = document.getElementById("anchor-label");
  if (!elBadge || !elLabel) return;
  const map: Record<string, { cls: string; label: string }> = {
    anchored: { cls: "anchored", label: "stable" },
    uncertain: { cls: "uncertain", label: "incertain" },
    lost: { cls: "lost", label: "perdu" },
    searching: { cls: "searching", label: "recherche" },
  };
  const m = map[status] || map["searching"];
  elBadge.className = "anchor-badge " + m.cls;
  elLabel.textContent = "Ancrage : " + m.label;
}

function updateVuMeter(level: number): void {
  const pct = Math.max(0, Math.min(100, level * 400));
  vuFill.style.width = `${pct}%`;
  vuFill.classList.toggle("active", pct > 15);
  holoMod?.setMicLevel(level);
}

function applySnapshot(s: Snapshot): void {
  snapshot = s;
  const has = s.hand_present;
  const conf = document.getElementById("stat-conf");
  const hand = document.getElementById("stat-hand");
  const infer = document.getElementById("stat-infer");
  const lat = document.getElementById("stat-lat");
  if (conf) conf.textContent = has ? `${Math.round(s.confidence * 100)} %` : "–";
  if (hand) hand.textContent = has ? `${s.hand_count ?? 1}` : "–";
  if (infer) infer.textContent = s.inference_ms ? `${s.inference_ms} ms` : "–";
  if (lat) lat.textContent = s.latency_ms ? `${s.latency_ms} ms` : "–";

  const fingers = document.getElementById("fingers");
  if (fingers && s.extended) {
    FINGER_LABELS.forEach((_label, i) => {
      const node = fingers.children[i];
      if (node) {
        const iEl = node.querySelector("i");
        if (iEl) {
          iEl.classList.toggle("on", !!s.extended[i]);
        }
        const span = node.querySelector("span");
        if (span) span.classList.toggle("on", !!s.extended[i]);
      }
    });
  }
  const fv = document.getElementById("fingers-value");
  if (fv) fv.textContent = `${s.extended ? s.extended.filter(Boolean).length : 0}/4`;

  setState("state-open", false, !!s.open_active);
  setState("state-pinch", false, !!s.pinch_active);
  setState("state-fist", false, !!s.fist_active);
  updatePills();

  // Pointeur main pour manipulation 3D (scène active uniquement)
  if (currentPage === "scene" && scene3dMod) {
    scene3dMod.handleHands((s as any).hands ?? [], { enter: s.pinch_enter, exit: s.pinch_exit });
    cursor.classList.toggle("pinching", !!s.pinch_active);
  } else {
    cursor.classList.remove("pinching");
  }

  // Curseur main dans le menu
  if (menuOpen && s.pointer) {
    const rect = stage.getBoundingClientRect();
    const x = rect.left + s.pointer[0] * rect.width;
    const y = rect.top + s.pointer[1] * rect.height;
    cursor.style.left = `${x}px`;
    cursor.style.top = `${y}px`;
    cursor.classList.add("visible");
    updateHover(x, y);
    // Sélection au pincement (front montant) sur l'élément survolé
    if (!!s.pinch_active && !wasPinching && hoveredId) {
      selectHovered();
    }
  } else if (!menuOpen) {
    cursor.classList.remove("visible");
  }
  wasPinching = !!s.pinch_active;
}

// ---------------------------------------------------------------------------
// Appels d'outils & historique (page assistant)
// ---------------------------------------------------------------------------
function addChatUser(text: string): void {
  const log = document.getElementById("chat-log");
  if (!log) return;
  const div = document.createElement("div");
  div.className = "chat-msg user";
  div.innerHTML = `<div>${escapeHtml(text)}</div><div class="meta">Vous · ${new Date().toLocaleTimeString("fr-FR")}</div>`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function addChatAssistant(text: string, meta?: string): void {
  const log = document.getElementById("chat-log");
  if (!log) return;
  const div = document.createElement("div");
  div.className = "chat-msg assistant";
  div.innerHTML = `<div>${escapeHtml(text)}</div>${meta ? `<div class="meta">${escapeHtml(meta)}</div>` : ""}`;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function renderToolCalls(calls: any[]): void {
  const tc = document.getElementById("tool-calls-page");
  if (!tc) return;
  tc.classList.remove("hidden");
  tc.innerHTML = "";
  for (const c of calls) {
    const div = document.createElement("div");
    div.className = "tool-call";
    div.innerHTML = `<span class="tool-name">${escapeHtml(String(c.tool || ""))}</span><span class="${c.ok ? "tool-ok" : "tool-err"}">${c.ok ? "ok" : "échec"}</span>`;
    tc.appendChild(div);
  }
}

async function refreshHistoryPanel() {
  const list = document.getElementById("history-list-page");
  if (!list) return;
  try {
    const res = await fetch("/api/history?limit=30");
    const data = await res.json();
    list.innerHTML = "";
    for (const m of (data.messages || []).reverse()) {
      const div = document.createElement("div");
      div.className = "history-item";
      div.textContent = `${m.role === "user" ? "Vous" : "Stanley"} : ${m.content}`;
      list.appendChild(div);
    }
  } catch { /* ignore */ }
}

// ---------------------------------------------------------------------------
// API helpers
// ---------------------------------------------------------------------------
async function apiJson(path: string, opts: { method?: string; body?: any } = {}): Promise<any> {
  const res = await fetch(path, {
    method: opts.method || "GET",
    headers: opts.body ? { "Content-Type": "application/json" } : {},
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const text = await res.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch { /* réponse non JSON */ }
  if (!res.ok) {
    const raw = data && typeof data === "object" ? data.error ?? data.detail ?? JSON.stringify(data) : text;
    throw new Error(typeof raw === "string" ? raw : String(raw || res.status));
  }
  return data;
}

function notesApi(): any {
  return {
    list: (o: any = {}) => apiJson("/api/notes", { method: "GET", body: undefined }).then((r: any) => r.notes || []),
    add: (content: string, folder?: string, tags?: string) => apiJson("/api/notes", { method: "POST", body: { text: content, folder, tags } }).then((r: any) => r.note || r),
    update: (id: number, patch: any) => apiJson(`/api/notes/${id}`, { method: "PATCH", body: patch }).then((r: any) => r.note || r),
    del: (id: number) => apiJson(`/api/notes/${id}`, { method: "DELETE" }).then((r: any) => !!r.deleted),
    folders: () => apiJson("/api/notes").then((r: any) => r.folders || []),
    ai: (action: string, noteId?: number, folder?: string, apply = true) => {
      const body: any = { action, folder, apply };
      if (noteId != null) body.note_id = noteId;
      return apiJson("/api/notes/ai", { method: "POST", body });
    },
  };
}

function scene3dApi(): Scene3DApi {
  return {
    getState: () => apiJson("/api/scene3d/state"),
    post: (path: string, body?: any) => apiJson(path, { method: "POST", body }),
    patch: (path: string, body?: any) => apiJson(path, { method: "PATCH", body }),
    del: (path: string) => apiJson(path, { method: "DELETE" }),
  };
}

function assistantApi(): any {
  return {
    sendText: (text: string) => {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "chat_send", text }));
    },
    interrupt: () => apiJson("/api/voice/interrupt", { method: "POST" }),
    pause: () => apiJson("/api/voice/pause", { method: "POST" }),
    resume: () => apiJson("/api/voice/resume", { method: "POST" }),
    history: () => apiJson("/api/history?limit=100"),
    clearHistory: () => apiJson("/api/history", { method: "DELETE" }),
  };
}

async function refreshScene3D() {
  if (!scene3dMod) return;
  try {
    const state = await scene3dApi().getState();
    scene3dMod.updateState(state);
    if (state.mode) updateAnchorBadgeFromMode(state.mode);
    updatePills();
  } catch { /* ignore */ }
}

function updateAnchorBadgeFromMode(mode: string) {
  // L'UI de l'ancrage est mise à jour via faces_state / endpoint anchor poll (voir handleMessage)
}

// ---------------------------------------------------------------------------
// Réglages audio (modal existant)
// ---------------------------------------------------------------------------
const settingsModal = el<HTMLElement>("settings-modal");
const selInput = el<HTMLSelectElement>("s-audio-input");
const selOutput = el<HTMLSelectElement>("s-audio-output");
const inVoiceAnswers = el<HTMLInputElement>("s-audio-answers");
const inSilenceMs = el<HTMLInputElement>("s-audio-silence");
const inMaxRecord = el<HTMLInputElement>("s-audio-max");

interface AudioDevice {
  index: number;
  name: string;
  hostapi: string;
  default: boolean;
}

function fillDeviceSelect(select: HTMLSelectElement, devices: AudioDevice[], current: number | null | undefined): void {
  select.innerHTML = "";
  const optDefault = document.createElement("option");
  optDefault.value = "sys";
  optDefault.textContent = "Par défaut (système)";
  select.appendChild(optDefault);
  for (const d of devices) {
    const opt = document.createElement("option");
    opt.value = String(d.index);
    opt.textContent = `${d.default ? "★ " : ""}${d.name} (${d.hostapi})`;
    select.appendChild(opt);
  }
  if (current === null || current === undefined) select.value = "sys";
  else select.value = String(current);
}

async function openSettingsModal(tabId?: string | Event): Promise<void> {
  if (!settingsMod) {
    const post = (path: string, body?: unknown) => apiJson(path, { method: "POST", body });
    const del = (path: string) => apiJson(path, { method: "DELETE" });
    settingsMod = createSettings(settingsModal, {
      api: {
        secretsStatus: () => apiJson("/api/settings/secrets"),
        secretsSet: (provider, value) => post("/api/settings/secrets", { provider, value }),
        secretsDel: (provider) => del(`/api/settings/secrets/${provider}`),
        facesStatus: () => apiJson("/api/faces/status"),
        facesEnroll: (name, consent, samples) => post("/api/faces/enroll", { name, consent, samples }),
        facesDel: (name) => del(`/api/faces/${encodeURIComponent(name)}`),
        facesClear: () => post("/api/faces/clear"),
        historyClear: async () => { const r: any = await del("/api/history"); return Number(r.cleared ?? 0); },
        settingsGet: async () => ((await apiJson("/api/status")) as any).settings,
        settingsPost: (body) => post("/api/settings", body),
        screenStatus: () => apiJson("/api/screen/status"),
        screenStart: (body) => post("/api/screen/session/start", body),
        screenStop: () => post("/api/screen/session/stop"),
        screenPauseToggle: () => post("/api/screen/pause/toggle"),
        blenderStatus: () => apiJson("/api/blender/status"),
        blenderToken: () => post("/api/blender/token"),
        blenderPing: () => post("/api/blender/ping"),
      },
    });
    settingsMod.init();
    document.getElementById("btn-cam-restart")?.addEventListener("click", () => {
      void post("/api/camera/restart").then(() => toast("Caméra redémarrée", "success"));
    });
  }
  settingsMod.open();
  if (typeof tabId === "string" && tabId) {
    settingsModal.querySelector<HTMLElement>(`.settings-tabs .tab[data-tab="${tabId}"]`)?.click();
  }
  selInput.innerHTML = `<option>chargement…</option>`;
  selOutput.innerHTML = `<option>chargement…</option>`;
  try {
    const res = await fetch("/api/audio/devices");
    const data = (await res.json()) as {
      inputs: AudioDevice[];
      outputs: AudioDevice[];
      current: { input: number | null; output: number | null };
      error?: string;
    };
    if (data.error) throw new Error(data.error);
    fillDeviceSelect(selInput, data.inputs, data.current.input);
    fillDeviceSelect(selOutput, data.outputs, data.current.output);
  } catch {
    selInput.innerHTML = `<option value="sys">Par défaut (système)</option>`;
    selOutput.innerHTML = `<option value="sys">Par défaut (système)</option>`;
    toast("Impossible de lister les périphériques audio", "warn");
  }
  try {
    const status = (await apiJson("/api/status")) as any;
    settingsMod.loadSettings(status?.settings || {});
    applyAppearance(status?.settings?.appearance);
    if (status?.screen) renderScreenStatus(status.screen);
  } catch {
    toast("Réglages serveur indisponibles", "warn");
  }
}

function closeSettingsModal(): void {
  settingsModal.classList.remove("open");
}

function applyAppearance(appearance?: { theme?: string; animations?: boolean; hologram?: boolean }): void {
  const root = document.documentElement;
  const theme = ["dark", "light", "bpsr"].includes(appearance?.theme || "") ? appearance?.theme || "dark" : "dark";
  root.dataset.theme = theme;
  backgroundHandle?.setTheme(theme);
  holoMod?.setTheme(theme);
  root.classList.toggle("animations-off", appearance?.animations === false);
  holoMod?.setEnabled(appearance?.hologram !== false);
}

interface ScreenStatus {
  enabled: boolean;
  active: boolean;
  paused: boolean;
  session_remaining_s: number;
  session_max_s: number;
  captures?: number;
}

let lastScreenStatus: ScreenStatus | null = null;

function renderScreenStatus(st: ScreenStatus): void {
  lastScreenStatus = st;
  const pill = document.getElementById("pill-screen");
  const text = document.getElementById("screen-text");
  const pauseBtn = document.getElementById("btn-screen-pause-top") as HTMLButtonElement | null;
  const pauseText = document.getElementById("screen-pause-top-text");
  if (!pill || !text || !pauseBtn) return;
  pill.classList.remove("ok", "warn", "err", "active");
  if (!st.enabled) {
    text.textContent = "désactivé";
    pauseBtn.disabled = true;
    pauseBtn.title = "Observation d'écran désactivée";
    if (pauseText) pauseText.textContent = "⏸ Pause";
    return;
  }
  pauseBtn.disabled = false;
  pauseBtn.title = st.paused
    ? "Reprendre l'observation d'écran (Ctrl+Maj+P)"
    : "Mettre en pause l'observation d'écran (Ctrl+Maj+P)";
  if (pauseText) pauseText.textContent = st.paused ? "▶ Reprendre" : "⏸ Pause";
  if (st.active) {
    const remaining = Math.max(0, Math.ceil(st.session_remaining_s));
    if (st.paused) {
      text.textContent = `pause · ${remaining} s`;
      pill.classList.add("warn");
    } else {
      text.textContent = `session · ${remaining} s`;
      pill.classList.add("active");
    }
  } else if (st.paused) {
    text.textContent = "prêt · pause";
    pill.classList.add("warn");
  } else {
    text.textContent = "prêt";
    pill.classList.add("ok");
  }
}

async function pollScreenStatus(): Promise<void> {
  try {
    const st = (await apiJson("/api/screen/status")) as ScreenStatus;
    renderScreenStatus(st);
  } catch { /* indicateur conservé */ }
}

async function toggleScreenPause(): Promise<void> {
  if (!lastScreenStatus?.enabled) {
    toast("Observation d'écran désactivée — active-la dans Services", "warn");
    return;
  }
  try {
    const st = (await apiJson("/api/screen/pause/toggle", { method: "POST" })) as ScreenStatus;
    renderScreenStatus(st);
    toast(st.paused ? "Observation d'écran en pause." : "Observation d'écran reprise.", st.paused ? "warn" : "success");
    if (settingsMod) void settingsMod.refreshScreen?.();
  } catch (err) {
    toast(`Échec pause écran : ${formatSettingsError(err)}`, "warn");
  }
}

async function applyAllSettings(): Promise<void> {
  if (!settingsMod) return;
  const btn = el<HTMLButtonElement>("btn-settings-apply");
  if (btn.disabled) return;
  btn.disabled = true;
  try {
    const settings = await settingsMod.apply();
    if (settings) {
      applyAppearance(settings.appearance);
      settingsMod.loadSettings(settings);
    }
    closeSettingsModal();
    toast("Réglages appliqués", "success");
    void pollScreenStatus();
  } catch (err) {
    toast(formatSettingsError(err), "warn");
  } finally {
    btn.disabled = false;
  }
}

function applySettingsToForm(gs: GestureSettings): void {
  const enter = document.getElementById("in-enter") as HTMLInputElement | null;
  const exit = document.getElementById("in-exit") as HTMLInputElement | null;
  const palm = document.getElementById("in-palm") as HTMLInputElement | null;
  const flip = document.getElementById("in-flip") as HTMLInputElement | null;
  if (enter) enter.value = String(gs.pinch_enter_ratio ?? "");
  if (exit) exit.value = String(gs.pinch_exit_ratio ?? "");
  if (palm) palm.checked = !!gs.require_palm_facing;
  if (flip) flip.checked = !!gs.flip_handedness_label;
  updateMarkers(gs.pinch_enter_ratio ?? 0, gs.pinch_exit_ratio ?? 0);
}

function handleVisionStatus(cs: CameraStatus): void {
  camStatus = cs.status || "unknown";
  // Aperçu : branche le flux MJPEG quand la caméra tourne, le coupe sinon
  if (camStatus === "running" && !previewActive) {
    previewImg.src = `/api/camera/preview.mjpeg?t=${Date.now()}`;
    previewActive = true;
  } else if (camStatus !== "running" && previewActive) {
    previewImg.removeAttribute("src");
    previewActive = false;
  }
  previewWrap.classList.toggle("no-preview", !previewActive);
  const t = document.getElementById("cam-text");
  if (t) t.textContent = cs.status || "–";
  setPill("pill-cam", camStatus === "running" ? "ok" : cs.status === "error" ? "err" : "warn", cs.status || "–");
}

function applyAgentStatus(ag: AgentStatus): void {
  const st = document.getElementById("agent-state-text");
  if (st) st.textContent = ag.emergency ? "ARRÊT D'URGENCE" : "actif";
  const led = document.getElementById("agent-led-text");
  if (led && ag.led) led.textContent = `LED ${ag.led.actual} (${ag.led.reason})`;
  void refreshVisualMemory();
}

async function refreshVisualMemory(): Promise<void> {
  try {
    const res = await fetch("/api/memory/visual?limit=200");
    const data = await res.json();
    const ul = document.getElementById("visual-memory-list");
    if (!ul) return;
    ul.innerHTML = "";
    const count = data.objects?.length ?? 0;
    if (count === 0) { ul.innerHTML = "<li>Aucun objet mémorisé.</li>"; return; }
    const li = document.createElement("li");
    li.textContent = `${count} objet(s) mémorisé(s)`;
    ul.appendChild(li);
  } catch { /* ignore */ }
}

// ---------------------------------------------------------------------------
// WebSocket handlers
// ---------------------------------------------------------------------------
function handleHello(msg: ServerMessage): void {
  const status = msg.status as StatusPayload;
  applySettingsToForm(status.settings.gestures);
  updateMarkers(status.settings.gestures.pinch_enter_ratio, status.settings.gestures.pinch_exit_ratio);
  handleVisionStatus(status.camera);
  if (status.gesture && typeof status.gesture.pinch_ratio === "number") {
    applySnapshot(status.gesture as Snapshot);
  }
  setMenuOpen(Boolean(status.menu?.menu_open));
  applyAppearance((status.settings as any)?.appearance);
  const anyStatus = status as any;
  if (anyStatus.screen) renderScreenStatus(anyStatus.screen);
  if (status.settings.audio) {
    if (typeof status.settings.audio.voice_answers === "boolean") {
      inVoiceAnswers.checked = status.settings.audio.voice_answers;
    }
    if (typeof status.settings.audio.silence_ms === "number") {
      inSilenceMs.value = String(status.settings.audio.silence_ms);
    }
    if (typeof status.settings.audio.max_record_s === "number") {
      inMaxRecord.value = String(status.settings.audio.max_record_s);
    }
  }
  if (status.voice) {
    setVoiceState(String((status.voice as any).state ?? "off"), status.voice as any);
  }
  if (status.vision_active) {
    const va = status.vision_active as { mode?: string; camera_position?: { pan: number; tilt: number; zoom: number } };
    if (va.mode) camModeSelect.value = va.mode;
    if (va.camera_position) {
      camPosText.textContent = `Pan: ${va.camera_position.pan.toFixed(0)}° | Tilt: ${va.camera_position.tilt.toFixed(0)}°`;
    }
  }
  if (status.agent) applyAgentStatus(status.agent);
  // Nouveaux : visages, scène, génération
  if (status.faces) updateFacesPill(status.faces.snapshot || status.faces);
  if (status.scene3d) {
    const b = document.getElementById("pill-anchor");
    if (b) b.textContent = `${status.scene3d.count ?? 0} obj`;
  }
  if (status.generation) {
    // disponible / non disponible affiché dans les réglages si besoin
  }
  void refreshVisualMemory();
}

function setVoiceState(state: string, extra?: any): void {
  voiceState = state;
  holoMod?.setState(state);
  holoMod?.setPaused(Boolean(extra?.paused));
  if (state !== "speaking") holoMod?.setSubtitle("");
  const vs = document.getElementById("voice-state");
  const vt = document.getElementById("voice-state-text");
  const vsPage = document.getElementById("voice-state-page");
  const vtPage = document.getElementById("voice-state-text-page");
  const dot = document.querySelector(".vs-dot");
  const dotPage = document.querySelector("#voice-state-page .vs-dot");
  const cls = ({ off: "", idle: "", listening: "listening", thinking: "thinking", speaking: "speaking", error: "error" } as Record<string, string>)[state] || "";
  const labels: Record<string, string> = {
    off: "hors ligne", idle: "inactif", listening: "écoute", transcribing: "transcription",
    thinking: "réflexion", speaking: "parle", error: "erreur",
  };
  const label = labels[state] || state;
  function apply(el: HTMLElement | null, pageEl: HTMLElement | null, d: Element | null, dp: Element | null) {
    if (el) { el.className = "voice-state" + (cls ? " " + cls : ""); el.classList.toggle("listening", state === "listening"); el.classList.toggle("thinking", state === "thinking"); el.classList.toggle("speaking", state === "speaking"); el.classList.toggle("error", state === "error"); }
    if (vt) vt.textContent = label;
    if (vsPage) { vsPage.className = "voice-state" + (cls ? " " + cls : ""); vsPage.classList.toggle("listening", state === "listening"); vsPage.classList.toggle("thinking", state === "thinking"); vsPage.classList.toggle("speaking", state === "speaking"); vsPage.classList.toggle("error", state === "error"); }
    if (vtPage) vtPage.textContent = label;
    if (d) { d.className = "vs-dot" + (cls ? " " + cls : ""); }
    if (dp) { dp.className = "vs-dot" + (cls ? " " + cls : ""); }
    // pause
    const paused = (extra as any)?.paused;
    const pb = document.getElementById("btn-pause-page");
    const rb = document.getElementById("btn-resume-page");
    if (pb) pb.style.display = paused ? "none" : "inline-block";
    if (rb) rb.style.display = paused ? "inline-block" : "none";
  }
  apply(vs, vsPage, dot, dotPage);
  updatePills();
}

function handleMessage(msg: ServerMessage): void {
  switch (msg.type) {
    case "hello":
      handleHello(msg);
      break;
    case "vision_state":
      applySnapshot(msg as unknown as Snapshot);
      break;
    case "vision_status":
      handleVisionStatus(msg as unknown as CameraStatus);
      break;
    case "gesture_event":
      handleGestureEvent(msg);
      break;
    case "app_event":
      handleAppEvent(msg);
      break;
    case "voice_state":
      setVoiceState(String((msg as any).state ?? "off"), msg as any);
      break;
    case "assistant_speech_sentence":
      holoMod?.setSubtitle(String(msg.text ?? ""));
      break;
    case "voice_level":
      holoMod?.setLevel(Number(msg.level ?? 0));
      break;
    case "assistant_transcript":
      handleTranscript(msg);
      break;
    case "assistant_reply":
      handleAssistantReply(msg);
      break;
    case "vision_description":
      visionDesc.textContent = String(msg.text ?? "");
      visionDesc.classList.add("has-content");
      logEvent(`VISION : ${String(msg.text ?? "").slice(0, 80)}`);
      break;
    case "settings_updated": {
      const updated = (msg as any).settings;
      if (!updated) break;
      if (updated.gestures) applySettingsToForm(updated.gestures as GestureSettings);
      const audio = updated.audio;
      if (audio) {
        if (typeof audio.voice_answers === "boolean") inVoiceAnswers.checked = audio.voice_answers;
        if (typeof audio.silence_ms === "number") inSilenceMs.value = String(audio.silence_ms);
        if (typeof audio.max_record_s === "number") inMaxRecord.value = String(audio.max_record_s);
      }
      applyAppearance(updated.appearance);
      if (settingsMod && !settingsModal.classList.contains("open")) settingsMod.loadSettings(updated);
      void pollScreenStatus();
      break;
    }
    case "emergency_stop":
      agentEmergency = Boolean(msg.active);
      if (agentEmergency) {
        camModeSelect.value = "off";
        visionActiveCheckbox.checked = false;
        logEvent("ARRÊT D'URGENCE ACTIF");
        toast("Arrêt d'urgence : agent coupé", "warn");
      }
      void refreshVisualMemory();
      break;
    case "proactive_speech":
      addChatAssistant(String(msg.text ?? ""), "remarque spontanée");
      logEvent(`STANLEY (spontané) : ${String(msg.text ?? "").slice(0, 80)}`);
      break;
    case "proactive_observation":
      if (msg.scene && typeof msg.scene === "object") {
        const scene = msg.scene as { description?: string };
        if (scene.description) {
          visionDesc.textContent = scene.description;
          visionDesc.classList.add("has-content");
        }
      }
      break;
    case "proactive_decision":
      logEvent(`AGENT : ${String(msg.action ?? "")} ${msg.moved ? "→ mouvement" : "→ immobile"} ${String(msg.reason ?? "").slice(0, 50)}`);
      break;
    case "proactive_error":
      logEvent(`AGENT erreur : ${String(msg.error ?? "").slice(0, 60)}`);
      break;
    case "agent_tool":
      logEvent(`OUTIL ${String(msg.tool ?? "")} : ${msg.ok ? "ok" : "échec"} (${Math.round(Number(msg.duration_ms ?? 0))} ms)`);
      break;
    case "visual_memory_updated":
      void refreshVisualMemory();
      break;
    case "camera_state":
      if (msg.position && typeof msg.position === "object") {
        const p = msg.position as { pan: number; tilt: number; zoom: number };
        camPosText.textContent = `Pan: ${p.pan.toFixed(0)}° | Tilt: ${p.tilt.toFixed(0)}°`;
      }
      break;
    // ---------- Nouveaux types ----------
    case "faces_state":
      updateFacesPill(msg as unknown as FacesState);
      break;
    case "faces_updated":
      updateFacesPill(msg.snapshot || msg);
      if (settingsMod) settingsMod.refreshFaces?.();
      break;
    case "scenes_updated":
      if (settingsMod) settingsMod.refreshFaces?.();
      if (scene3dMod) refreshScene3D();
      break;
    case "secrets_updated":
      if (settingsMod) settingsMod.refreshSecrets?.();
      break;
    case "gaze_result":
      logEvent(`REGARDE-MOI : ${msg.ok ? "trouvé" : "non trouvé"} (${msg.reason ?? ""})`);
      toast(msg.ok ? "Je te vois." : "Visage non trouvé.", msg.ok ? "success" : "warn");
      break;
    case "notes_updated":
      if (notesMod) notesMod.refresh?.();
      break;
    case "self_improve_updated":
      if (evolveMod && currentPage === "evolve") void evolveMod.refresh();
      break;
    case "scene3d_updated":
      if (scene3dMod) scene3dMod.updateState(msg as any);
      if (currentPage === "scene") {
        if (msg.anchor_status) updateAnchorBadge(msg.anchor_status);
        if (msg.mode && scene3dMod) {
          // Le backend peut avoir changé le mode (voix) : répercuter dans Three.js.
          scene3dMod.setMode(msg.mode);
        }
      }
      break;
    default:
      break;
  }
}

function handleGestureEvent(msg: ServerMessage): void {
  logEvent(`GESTE : ${String(msg.gesture ?? "")}`);
}

function handleAppEvent(msg: ServerMessage): void {
  logEvent(`ÉVÉNEMENT : ${String(msg.event ?? "")}`);
  if (typeof msg.menu_open === "boolean") {
    setMenuOpen(msg.menu_open);
  }
}

function handleTranscript(msg: ServerMessage): void {
  const t = String(msg.text ?? "");
  const tr = document.getElementById("transcript") as HTMLElement | null;
  if (!tr) return;
  const uncertain = Boolean((msg as any).uncertain);
  const confidence = Number((msg as any).confidence ?? 1);
  const suffix = uncertain ? " — à confirmer" : (confidence < 0.99 ? ` (${Math.round(confidence * 100)} %)` : "");
  tr.textContent = t ? `${t}${suffix}` : "";
  tr.classList.toggle("uncertain", uncertain);
}

function handleAssistantReply(msg: ServerMessage): void {
  const text = String(msg.text ?? "");
  const source = String(msg.source ?? "");
  const action = String(msg.action ?? "");
  const data = msg.data || {};
  addChatAssistant(text, source);
  if (data.tool_calls) renderToolCalls(data.tool_calls);
  if (action === "scene_loaded" || action === "scene_saved" || action === "scene_new") {
    void refreshScene3D();
  }
  logEvent(`STANLEY : ${text.slice(0, 80)}`);
}

// ---------------------------------------------------------------------------
// Connexion WebSocket
// ---------------------------------------------------------------------------
function setConn(ok: boolean): void {
  connState.textContent = ok ? "connecté" : "reconnexion…";
  connState.className = `conn ${ok ? "ok" : "ko"}`;
  if (!ok) {
    camStatus = "unknown";
    previewActive = false;
    previewImg.removeAttribute("src");
    updatePills();
  }
}

function connect(): void {
  const socket = new WebSocket(`ws://${window.location.host}/ws`);
  ws = socket;
  socket.onopen = () => {
    setConn(true);
    if (vuTimer) window.clearInterval(vuTimer);
    vuTimer = window.setInterval(async () => {
      if (document.hidden) return;
      try {
        const res = await fetch("/api/audio/level");
        const data = (await res.json()) as { mic_level?: number };
        if (data.mic_level !== undefined) updateVuMeter(data.mic_level);
      } catch { /* ignore silencieux */ }
    }, 200);
  };
  socket.onmessage = (ev: MessageEvent<string>) => {
    try {
      handleMessage(JSON.parse(ev.data) as ServerMessage);
    } catch (err) {
      console.error("message invalide", err);
    }
  };
  socket.onclose = () => {
    setConn(false);
    window.clearInterval(vuTimer);
    window.setTimeout(connect, 1500);
  };
  socket.onerror = () => socket.close();
}

// ---------------------------------------------------------------------------
// Envoi chat / PTT
// ---------------------------------------------------------------------------
const chatInput = el<HTMLInputElement>("chat-input");
const chatSend = el<HTMLButtonElement>("btn-send");
const micBtn = el<HTMLButtonElement>("btn-mic");

function sendChatText(): void {
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = "";
  addChatUser(text);
  wsSend({ type: "chat_send", text });
  setVoiceState(voiceState === "off" ? "off" : "idle");
}

function wsSend(obj: any): void {
  const { type, ...data } = obj;
  const routes: Record<string, [string, unknown]> = {
    settings: ["/api/settings", data],
    agent_settings: ["/api/settings", { agent: data }],
    agent_resume: ["/api/agent/resume", {}],
    camera_home: ["/api/camera/ptz/home", {}],
    camera_mode: ["/api/camera/ptz/mode", data],
  };
  const route = routes[type];
  if (route) {
    void fetch(route[0], { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(route[1]) })
      .then((r) => { if (!r.ok) toast("Action refusée par le serveur", "warn"); })
      .catch(() => toast("Serveur injoignable", "warn"));
    return;
  }
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function pttDown(): void {
  if (voiceState === "listening") return;
  wsSend({ type: "voice_ptt_down" });
}

function pttUp(): void {
  wsSend({ type: "voice_ptt_up" });
}

// ---------------------------------------------------------------------------
// Clavier & souris
// ---------------------------------------------------------------------------
function isTypingTarget(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    (target instanceof HTMLElement && target.isContentEditable)
  );
}

window.addEventListener("keydown", (ev: KeyboardEvent) => {
  if ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.code === "KeyP") {
    ev.preventDefault();
    if (!ev.repeat) void toggleScreenPause();
    return;
  }
  if (ev.key === "Escape") {
    if (currentPage && ws && ws.readyState === WebSocket.OPEN) {
      ev.preventDefault();
      hidePage();
      toast("Fermé", "info");
      return;
    }
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "menu_close" }));
      return;
    }
  }
  if (ev.code === "Space" && !ev.repeat && !isTypingTarget(ev.target)) {
    ev.preventDefault();
    pttDown();
  }
});
window.addEventListener("keyup", (ev: KeyboardEvent) => {
  if (ev.code === "Space" && !isTypingTarget(ev.target)) {
    ev.preventDefault();
    pttUp();
  }
});

micBtn.addEventListener("pointerdown", (ev) => {
  ev.preventDefault();
  pttDown();
});
for (const evt of ["pointerup", "pointerleave", "pointercancel"] as const) {
  micBtn.addEventListener(evt, () => pttUp());
}

chatSend.addEventListener("click", sendChatText);
chatInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    sendChatText();
  }
});
document.querySelectorAll<HTMLSpanElement>(".chat-hints span").forEach((hint) => {
  hint.addEventListener("click", () => {
    chatInput.value = hint.textContent ?? "";
    chatInput.focus();
  });
});

// ---------------------------------------------------------------------------
// Boutons menu / page
// ---------------------------------------------------------------------------
el("btn-apply").addEventListener("click", () => {
  const enter = el<HTMLInputElement>("in-enter");
  const exit = el<HTMLInputElement>("in-exit");
  const palm = el<HTMLInputElement>("in-palm");
  const flip = el<HTMLInputElement>("in-flip");
  wsSend({
    type: "settings",
    gestures: {
      pinch_enter_ratio: parseFloat(enter.value) || 0.28,
      pinch_exit_ratio: Math.max(parseFloat(exit.value) || 0.38, (parseFloat(enter.value) || 0.28) + 0.05),
      require_palm_facing: palm.checked,
      flip_handedness_label: flip.checked,
    },
  });
  toast("Seuils envoyés", "success");
});
previewImg.addEventListener("error", () => {
  previewActive = false;
  previewWrap.classList.add("no-preview");
});
previewWrap.addEventListener("click", () => {
  void fetch("/api/camera/restart", { method: "POST" });
  toast("Redémarrage de la caméra…");
});

// ---------------------------------------------------------------------------
// Réglages audio modal
// ---------------------------------------------------------------------------
// Onglets de la fenêtre Réglages
document.querySelectorAll<HTMLElement>(".settings-tabs .tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll<HTMLElement>(".settings-tabs .tab, .tab-panel").forEach((node) => {
      node.classList.toggle("active", node.dataset.tab === tab.dataset.tab);
    });
  });
});
el("btn-settings").addEventListener("click", () => void openSettingsModal());
el("btn-settings-close").addEventListener("click", closeSettingsModal);
el("btn-settings-cancel").addEventListener("click", closeSettingsModal);
el("btn-settings-apply").addEventListener("click", () => void applyAllSettings());
document.getElementById("btn-audio-settings-page")?.addEventListener("click", () => void openSettingsModal());
document.getElementById("pill-screen")?.addEventListener("click", () => void openSettingsModal("services"));
document.getElementById("btn-screen-pause-top")?.addEventListener("click", () => void toggleScreenPause());
settingsModal.addEventListener("click", (e) => { if ((e as MouseEvent).target === settingsModal) closeSettingsModal(); });

// ---------------------------------------------------------------------------
// Caméra
// ---------------------------------------------------------------------------
camHomeBtn.addEventListener("click", () => {
  wsSend({ type: "camera_home" });
  toast("Recentrage caméra", "info");
});
camModeSelect.addEventListener("change", () => {
  wsSend({ type: "camera_mode", mode: camModeSelect.value });
});

// ---------------------------------------------------------------------------
// Agent
// ---------------------------------------------------------------------------
agentApplyBtn.addEventListener("click", () => {
  wsSend({
    type: "agent_settings",
    enabled: agentEnabledCb.checked,
    observation_enabled: agentObservationCb.checked,
    spontaneous_enabled: agentSpontaneousCb.checked,
    exploration_enabled: agentExplorationCb.checked,
    visual_memory_enabled: agentMemoryCb.checked,
  });
  toast("Réglages agent appliqués", "success");
});
emergencyBtn.addEventListener("click", async () => {
  try {
    const res = await fetch("/api/agent/emergency-stop", { method: "POST" });
    if (!res.ok) throw new Error(String(res.status));
  } catch {
    toast("ÉCHEC de l'arrêt d'urgence : ferme Stanley", "warn");
  }
});
agentResumeBtn.addEventListener("click", () => {
  wsSend({ type: "agent_resume" });
  toast("Agent repris", "info");
});
memoryClearBtn.addEventListener("click", async () => {
  try {
    const res = await fetch("/api/memory/visual/clear", { method: "POST" });
    if (res.ok) toast("Mémoire visuelle effacée", "success");
  } catch { toast("Échec effacement mémoire", "warn"); }
});

// ---------------------------------------------------------------------------
// Pages : boutons retour
// ---------------------------------------------------------------------------
document.querySelectorAll<HTMLButtonElement>(".primary-nav-link").forEach((link) => {
  link.addEventListener("click", () => {
    const page = link.dataset.page;
    if (page) showPage(page);
  });
});
el("btn-back-assistant").addEventListener("click", hidePage);
el("btn-back-notes").addEventListener("click", hidePage);
el("btn-back-scene").addEventListener("click", hidePage);
el("btn-back-evolve")?.addEventListener("click", hidePage);
document.getElementById("btn-back-settings")?.addEventListener("click", hidePage);

// ---------------------------------------------------------------------------
// Scène 3D : contrôles toolbar
// ---------------------------------------------------------------------------
function bindScene3DToolbar() {
  const viewport = el("scene3d-viewport");
  const modeBtns = document.querySelectorAll<HTMLElement>(".mode-btn");
  for (const b of modeBtns) {
    b.addEventListener("click", async () => {
      const mode = b.dataset.mode;
      if (!mode) return;
      for (const x of modeBtns) x.classList.remove("active");
      b.classList.add("active");
      try {
        await scene3dApi().post("/api/scene3d/mode", { mode });
        if (scene3dMod) scene3dMod.setMode(mode);
      } catch (e) { toast("Échec changement de mode", "warn"); }
    });
  }
  document.querySelectorAll<HTMLElement>(".transform-btn[data-transform-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      const mode = button.dataset.transformMode;
      if (mode === "translate" || mode === "rotate" || mode === "scale") scene3dMod?.setTransformMode(mode);
    });
  });
  el("btn-scene-frame")?.addEventListener("click", () => scene3dMod?.frameSelection());
  el("btn-scene-view-reset")?.addEventListener("click", () => scene3dMod?.resetView());
  const animeBtn = el("btn-scene-anime-style");
  let animeStyleOn = true;
  animeBtn?.addEventListener("click", () => {
    animeStyleOn = !animeStyleOn;
    animeBtn.classList.toggle("active", animeStyleOn);
    animeBtn.setAttribute("aria-pressed", String(animeStyleOn));
    animeBtn.textContent = animeStyleOn ? "Style: Anime" : "Style: PBR";
    scene3dMod?.setAnimeStyle?.(animeStyleOn);
  });
  const snapBtn = el("btn-scene-snap");
  let snapOn = true;
  snapBtn?.addEventListener("click", () => {
    snapOn = !snapOn;
    snapBtn.classList.toggle("active", snapOn);
    snapBtn.setAttribute("aria-pressed", String(snapOn));
    snapBtn.textContent = snapOn ? "Aimant: ON" : "Aimant: OFF";
    scene3dMod?.setSnapEnabled?.(snapOn);
  });
  const primBtns = document.querySelectorAll<HTMLElement>(".prim-btn");
  for (const b of primBtns) {
    b.addEventListener("click", async () => {
      const kind = b.dataset.kind;
      if (!kind || !scene3dMod) return;
      try {
        await scene3dMod.addPrimitive(kind);
      } catch (e) { toast("Échec création primitive", "warn"); }
    });
  }
  el("btn-scene-undo").addEventListener("click", async () => {
    if (!scene3dMod) return;
    try { await scene3dMod.undoRedo("undo"); } catch { toast("Rien à annuler", "warn"); }
  });
  el("btn-scene-redo").addEventListener("click", async () => {
    if (!scene3dMod) return;
    try { await scene3dMod.undoRedo("redo"); } catch { toast("Rien à rétablir", "warn"); }
  });
  el("btn-scene-save").addEventListener("click", async () => {
    if (!scene3dMod) return;
    const name = prompt("Nom de la scène :");
    try { await scene3dMod.saveScene(name || undefined); toast("Scène sauvegardée", "success"); } catch { toast("Échec sauvegarde", "warn"); }
  });
  el("btn-scene-load").addEventListener("click", async () => {
    if (!scene3dMod) return;
    const name = prompt("Nom de la scène à charger :");
    if (!name) return;
    try { await scene3dMod.loadScene(name); toast("Scène chargée", "success"); } catch { toast("Échec chargement", "warn"); }
  });
  el("btn-scene-new").addEventListener("click", async () => {
    if (!scene3dMod) return;
    if (!confirm("Créer une nouvelle scène vide ? L'historique permet d'annuler.")) return;
    try {
      await (scene3dMod as any).clearScene?.();
      toast("Nouvelle scène", "success");
    } catch { toast("Échec", "warn"); }
  });
  el("btn-scene-trash").addEventListener("click", async () => {
    if (!scene3dMod) return;
    try { await (scene3dMod as any).deleteSelected?.(); toast("Objet supprimé", "success"); } catch { toast("Aucun objet sélectionné", "warn"); }
  });
  el("btn-scene-clear").addEventListener("click", async () => {
    if (!scene3dMod) return;
    if (!confirm("Vider toute la scène ? Tu pourras annuler avec « Annule ».")) return;
    try { await (scene3dMod as any).clearScene?.(); toast("Scène vidée", "success"); } catch { toast("Échec", "warn"); }
  });
  el("btn-scene-import").addEventListener("click", () => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = ".glb,.gltf,.obj";
    input.onchange = async (ev: any) => {
      const file = ev.target.files?.[0];
      if (!file || !scene3dMod) return;
      try { await scene3dMod.importFile(file); toast("Modèle importé", "success"); } catch { toast("Échec import", "warn"); }
    };
    input.click();
  });
  el("btn-scene-export").addEventListener("click", () => {
    if (!scene3dMod) return;
    scene3dMod.exportGLB();
  });
}

// Bouton delete sélection (ajouté dynamiquement si présent)
// Liaison au clavier Suppr dans la scène
window.addEventListener("keydown", (ev) => {
  if (isTypingTarget(ev.target)) return;
  if (currentPage === "scene" && scene3dMod && (ev.key === "Delete" || ev.key === "Backspace")) {
    ev.preventDefault();
    scene3dMod.deleteSelected?.();
  }
});

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && currentPage === "scene" && scene3dMod) {
    void refreshScene3D();
  }
});

bindScene3DToolbar();

// ---------------------------------------------------------------------------
// Ancrage AR CAM : polling
// ---------------------------------------------------------------------------
let anchorTimer: number | undefined;
function startAnchorPoll() {
  if (anchorTimer) return;
  anchorTimer = window.setInterval(async () => {
    if (currentPage !== "scene") return;
    try {
      const obs = await apiJson("/api/scene3d/anchor");
      if (scene3dMod) scene3dMod.setAnchor(obs.status || "searching", obs);
      updateAnchorBadge(obs.status || "searching");
    } catch { /* ignore */ }
  }, 1000);
}
function stopAnchorPoll() {
  if (anchorTimer) { window.clearInterval(anchorTimer); anchorTimer = undefined; }
}

// ---------------------------------------------------------------------------
// Démarrage
// ---------------------------------------------------------------------------
function bindWelcomeScreen(): void {
  const screen = document.getElementById("welcome-screen");
  if (!screen) return;

  let leaving = false;
  const enter = (): void => {
    if (leaving) return;
    leaving = true;
    screen.classList.add("is-leaving");
    screen.setAttribute("aria-hidden", "true");
    if (screen instanceof HTMLButtonElement) screen.blur();
    window.setTimeout(() => { screen.hidden = true; }, 560);
  };

  screen.addEventListener("click", enter);
  window.addEventListener("keydown", (event: KeyboardEvent) => {
    if (leaving || screen.hidden) return;
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      event.stopImmediatePropagation();
      enter();
    }
  }, { capture: true });
}

bindWelcomeScreen();
backgroundHandle = initBackground(el<HTMLCanvasElement>("bg"));
backgroundHandle.setTheme(document.documentElement.dataset.theme || "dark");
(window as any).bg = backgroundHandle;
holoMod = createHologram({ isAssistantPage: () => currentPage === "assistant" });
holoMod.init();
holoMod.setTheme(document.documentElement.dataset.theme || "dark");
const scenePanels = createScenePanels({ onChange: () => scene3dMod?.resize?.() });
scenePanels.init();
buildMenu();
renderFingers();
layoutMenu();
tickClock();
window.setInterval(tickClock, 1000);
window.addEventListener("resize", layoutMenu);

void pollScreenStatus();
window.setInterval(() => {
  if (!document.hidden) void pollScreenStatus();
}, 1000);
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) void pollScreenStatus();
});

connect();
