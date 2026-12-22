import "./style.css";
import { initBackground } from "./bg";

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
    pinch_ratio: number;
    finger_count: number;
    palm_facing: boolean;
    hand_size: number;
    thumb_extended: boolean;
  }>;
}

interface CameraStatus {
  status: string;
  error?: string | null;
  backend?: string | null;
  fps?: number;
}

interface StatusPayload {
  camera: CameraStatus;
  menu: { menu_open: boolean };
  gesture: Partial<Snapshot>;
  settings: { gestures: GestureSettings; audio?: { voice_answers?: boolean } };
  voice?: Record<string, unknown>;
  memory?: Record<string, number>;
}

interface MenuItemDef {
  id: string;
  label: string;
  sub: string;
  hint: string;
  icon: string;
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

// ---------------------------------------------------------------------------
// Éléments & état
// ---------------------------------------------------------------------------
const SCALE = 1.5;
const stage = el<HTMLElement>("stage");
const cursor = el<HTMLElement>("cursor");
const toastEl = el<HTMLElement>("toast");
const previewImg = el<HTMLImageElement>("preview");
const previewWrap = el<HTMLElement>("preview-wrap");
const previewOverlay = el<HTMLElement>("preview-overlay");
const connState = el<HTMLElement>("conn-state");

let ws: WebSocket | null = null;
let menuOpen = false;
let hoveredId: string | null = null;
let camStatus = "unknown";
let previewActive = false;
let snapshot: Snapshot | null = null;

const MENU_ITEMS: MenuItemDef[] = [
  {
    id: "assistant",
    label: "Assistant",
    sub: "Dialogue vocal",
    hint: "l'assistant vocal arrive à l'étape 2.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H9l-5 4V6z"/><path d="M8 9h8M8 12h5"/></svg>',
  },
  {
    id: "notes",
    label: "Notes",
    sub: "Mémo rapide",
    hint: "les notes vocales arrivent à l'étape 2.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="3" width="14" height="18" rx="2"/><path d="M9 8h6M9 12h6M9 16h4"/></svg>',
  },
  {
    id: "scene",
    label: "Scène 3D",
    sub: "Démo visuelle",
    hint: "la manipulation 3D par gestes arrive à l'étape 3.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.5l8.5 4.75v9.5L12 21.5l-8.5-4.75v-9.5L12 2.5z"/><path d="M3.5 7.25L12 12l8.5-4.75M12 12v9.5"/></svg>',
  },
  {
    id: "settings",
    label: "Réglages",
    sub: "Seuils & caméra",
    hint: "ajuste les seuils dans le panneau Diagnostic à droite.",
    icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7h10M18 7h2M4 17h2M10 17h10"/><circle cx="16" cy="7" r="2"/><circle cx="8" cy="17" r="2"/></svg>',
  },
];
const ANGLES = [-150, -30, 30, 150];
const FINGER_LABELS = ["Pouce", "Index", "Majeur", "Annul.", "Auric."];

const itemEls: { def: MenuItemDef; node: HTMLElement }[] = [];
const fingerEls: HTMLElement[] = [];

let toastTimer: number | undefined;

// ---------------------------------------------------------------------------
// Construction du menu & des doigts
// ---------------------------------------------------------------------------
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
// Toast, journal, horloge
// ---------------------------------------------------------------------------
function toast(text: string, kind: "info" | "success" | "warn" = "info"): void {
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
  el("clock-time").textContent = now.toLocaleTimeString("fr-FR");
  el("clock-date").textContent = now.toLocaleDateString("fr-FR", {
    weekday: "short",
    day: "2-digit",
    month: "short",
  });
}

// ---------------------------------------------------------------------------
// Menu & sélection
// ---------------------------------------------------------------------------
function setMenuOpen(open: boolean): void {
  if (menuOpen === open) return;
  menuOpen = open;
  stage.classList.toggle("menu-open", open);
  bg.setMenuOpen(open);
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
  toast(`Sélection : ${entry.def.label} — ${entry.def.hint}`, "success");
  logEvent(`SÉLECTION ${entry.def.label}`, "sel");
}

// ---------------------------------------------------------------------------
// Diagnostic
// ---------------------------------------------------------------------------
function updateMarkers(enter: number, exit: number): void {
  const pct = (v: number) => `${Math.max(0, Math.min(100, (v / SCALE) * 100))}%`;
  el("marker-enter").style.left = pct(enter);
  el("marker-exit").style.left = pct(exit);
  const zone = el("gauge-zone");
  zone.style.left = pct(enter);
  zone.style.width = pct(Math.max(0, exit - enter));
}

function setState(id: string, raw: boolean, active: boolean): void {
  const node = el(id);
  node.classList.toggle("raw", raw);
  node.classList.toggle("active", active);
}

function setPill(id: string, kind: "ok" | "warn" | "err" | "active" | "", text?: string): void {
  const pill = el(id);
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

function applySnapshot(s: Snapshot): void {
  snapshot = s;
  const has = s.hand_present;
  el("stat-conf").textContent = has ? `${Math.round(s.confidence * 100)} %` : "–";
  el("stat-hand").textContent = has
    ? `${s.handedness === "Right" ? "droite" : "gauche"} · ${s.palm_facing ? "paume" : "dos"}`
    : "absente";
  el("stat-infer").textContent = `${s.inference_ms.toFixed(1)} ms`;
  el("stat-lat").textContent = `${s.latency_ms.toFixed(1)} ms`;

  el("pinch-value").textContent = s.pinch_ratio.toFixed(2);
  const fill = el("gauge-fill");
  fill.style.width = `${Math.max(0, Math.min(100, (s.pinch_ratio / SCALE) * 100))}%`;
  fill.classList.toggle("pinched", s.pinch_active);
  updateMarkers(s.pinch_enter, s.pinch_exit);

  el("fingers-value").textContent = `${s.finger_count}/4`;
  fingerEls.forEach((node, i) => node.classList.toggle("on", Boolean(s.extended[i])));
  setState("state-open", s.open_raw, s.open_active);
  setState("state-pinch", s.pinch_raw, s.pinch_active);
  setState("state-fist", s.fist_raw, s.fist_active);

  updatePills();
  bg.setPinch(s.pinch_active);

  const px = s.pointer[0] * window.innerWidth;
  const py = s.pointer[1] * window.innerHeight;
  cursor.style.transform = `translate3d(${px}px, ${py}px, 0)`;
  cursor.classList.toggle("visible", has && camStatus === "running");
  cursor.classList.toggle("pinching", s.pinch_active);
  updateHover(px, py);
}

// ---------------------------------------------------------------------------
// Caméra / aperçu
// ---------------------------------------------------------------------------
function showPreviewError(text: string): void {
  previewOverlay.textContent = `${text} — cliquer pour réessayer`;
  previewWrap.classList.add("no-preview");
}

function hidePreviewError(): void {
  previewWrap.classList.remove("no-preview");
}

function ensurePreview(): void {
  if (previewActive || camStatus !== "running") return;
  previewActive = true;
  previewImg.src = `/api/camera/preview.mjpeg?t=${Date.now()}`;
}

function handleVisionStatus(msg: CameraStatus): void {
  camStatus = msg.status;
  if (camStatus === "running") {
    hidePreviewError();
    ensurePreview();
  } else if (camStatus === "error") {
    previewActive = false;
    previewImg.removeAttribute("src");
    showPreviewError(msg.error || "Caméra indisponible");
  } else if (camStatus === "stopped") {
    previewActive = false;
    previewImg.removeAttribute("src");
    showPreviewError("Caméra arrêtée");
  }
  updatePills();
}

previewImg.addEventListener("error", () => {
  previewActive = false;
  if (camStatus === "running") {
    showPreviewError("Aperçu interrompu, nouvelle tentative…");
    window.setTimeout(ensurePreview, 2500);
  }
});

// ---------------------------------------------------------------------------
// Réglages
// ---------------------------------------------------------------------------
function applySettingsToForm(g: GestureSettings): void {
  el<HTMLInputElement>("in-enter").value = g.pinch_enter_ratio.toFixed(2);
  el<HTMLInputElement>("in-exit").value = g.pinch_exit_ratio.toFixed(2);
  el<HTMLInputElement>("in-palm").checked = g.require_palm_facing;
  el<HTMLInputElement>("in-flip").checked = g.flip_handedness_label;
}

async function applySettings(): Promise<void> {
  const enter = parseFloat(el<HTMLInputElement>("in-enter").value);
  const exit = parseFloat(el<HTMLInputElement>("in-exit").value);
  if (!Number.isFinite(enter) || !Number.isFinite(exit)) {
    toast("Valeurs invalides", "warn");
    return;
  }
  if (enter < 0.05 || exit > 0.8 || exit <= enter) {
    toast("Le seuil de sortie doit être supérieur au seuil d'entrée (0,05–0,80)", "warn");
    return;
  }
  const btn = el<HTMLButtonElement>("btn-apply");
  btn.disabled = true;
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        gestures: {
          pinch_enter_ratio: enter,
          pinch_exit_ratio: exit,
          require_palm_facing: el<HTMLInputElement>("in-palm").checked,
          flip_handedness_label: el<HTMLInputElement>("in-flip").checked,
        },
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = (await res.json()) as { settings: { gestures: GestureSettings } };
    applySettingsToForm(data.settings.gestures);
    toast("Seuils appliqués — caméra redémarrée", "success");
  } catch {
    toast("Échec de l'application des seuils", "warn");
  } finally {
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Messages serveur
// ---------------------------------------------------------------------------
const GESTURE_LABELS: Record<string, string> = {
  OPEN_PALM_START: "main ouverte détectée",
  OPEN_PALM_END: "main ouverte relâchée",
  PINCH_START: "pincement détecté",
  PINCH_END: "pincement relâché",
  FIST_START: "poing détecté",
  FIST_END: "poing relâché",
  HAND_PRESENT: "main présente",
  HAND_LOST: "main perdue",
};

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type ServerMessage = Record<string, any>;

function handleGestureEvent(msg: ServerMessage): void {
  const type = msg.event as string;
  const label = GESTURE_LABELS[type];
  if (!label) return;
  let kind = "";
  if (type === "HAND_LOST") kind = "warn";
  else if (type.endsWith("_START")) kind = "start";
  logEvent(label, kind);
}

function handleAppEvent(msg: ServerMessage): void {
  const kind = msg.event as string;
  if (kind === "MENU_OPENED") {
    setMenuOpen(true);
    toast("Menu ouvert — pince pour sélectionner, poing pour fermer");
    logEvent("MENU OUVERT", "start");
  } else if (kind === "MENU_CLOSED") {
    setMenuOpen(false);
    const reasons: Record<string, string> = {
      fist: "poing",
      hand_lost: "main retirée",
      ui: "interface",
      api: "api",
      voice: "voix",
    };
    logEvent(`MENU FERMÉ (${reasons[msg.reason as string] ?? String(msg.reason)})`, "warn");
    toast("Menu fermé");
  } else if (kind === "MENU_SELECT") {
    selectHovered();
  }
}

// ---------------------------------------------------------------------------
// Assistant vocal (étape 2)
// ---------------------------------------------------------------------------
const VOICE_LABELS: Record<string, string> = {
  off: "hors ligne",
  starting: "démarrage…",
  idle: "en veille",
  listening: "je t'écoute…",
  transcribing: "transcription…",
  thinking: "je réfléchis…",
  speaking: "Stanley parle",
  error: "erreur micro",
};

const micBtn = el<HTMLButtonElement>("btn-mic");
const chatLog = el<HTMLElement>("chat-log");
const chatInput = el<HTMLInputElement>("chat-input");
const chatSend = el<HTMLButtonElement>("btn-send");
const voiceStateEl = el<HTMLElement>("voice-state");
const voiceStateText = el<HTMLElement>("voice-state-text");

let voiceState = "off";
let pendingUserMsg: HTMLElement | null = null;

function wsSend(msg: Record<string, unknown>): void {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

function setVoiceState(state: string, extra?: Record<string, unknown>): void {
  voiceState = state;
  for (const cls of ["listening", "thinking", "speaking", "error"]) {
    voiceStateEl.classList.remove(cls);
  }
  const label =
    VOICE_LABELS[state] ?? state;
  voiceStateText.textContent = extra && typeof extra.error === "string" ? `${label} — ${extra.error}` : label;
  if (state === "listening") voiceStateEl.classList.add("listening");
  else if (state === "thinking") voiceStateEl.classList.add("thinking");
  else if (state === "speaking") voiceStateEl.classList.add("speaking");
  else if (state === "error") voiceStateEl.classList.add("error");
  micBtn.classList.toggle("rec", state === "listening");
}

function scrollChat(): void {
  chatLog.scrollTop = chatLog.scrollHeight;
}

function clearChatPlaceholder(): void {
  chatLog.querySelector(".chat-empty")?.remove();
}

function addChatUser(text: string, pending = false): HTMLElement {
  clearChatPlaceholder();
  const div = document.createElement("div");
  div.className = `chat-msg user${pending ? " pending" : ""}`;
  div.textContent = text;
  chatLog.appendChild(div);
  scrollChat();
  return div;
}

function addChatAssistant(text: string, meta?: string): void {
  clearChatPlaceholder();
  const div = document.createElement("div");
  div.className = "chat-msg assistant";
  div.textContent = text;
  if (meta) {
    const m = document.createElement("span");
    m.className = "meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  chatLog.appendChild(div);
  scrollChat();
}

function handleVoiceState(msg: ServerMessage): void {
  setVoiceState(String(msg.state ?? "off"), msg as Record<string, unknown>);
}

function handleTranscript(msg: ServerMessage): void {
  const text = String(msg.text ?? "").trim();
  if (pendingUserMsg) {
    pendingUserMsg.textContent = text || "…";
    pendingUserMsg.classList.toggle("pending", !text);
  } else if (text) {
    pendingUserMsg = addChatUser(text, true);
  }
  scrollChat();
}

function handleAssistantReply(msg: ServerMessage): void {
  if (pendingUserMsg) {
    pendingUserMsg.classList.remove("pending");
    pendingUserMsg = null;
  }
  const parts: string[] = [];
  if (msg.provider) parts.push(String(msg.provider));
  if (msg.latency_ms !== undefined && msg.latency_ms !== null) {
    parts.push(`${Math.round(Number(msg.latency_ms))} ms`);
  }
  addChatAssistant(String(msg.text ?? ""), parts.join(" · "));
  logEvent(
    `STANLEY : ${String(msg.text ?? "").slice(0, 80)}`,
    String(msg.source) === "voice" ? "sel" : ""
  );
}

function sendChatText(): void {
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = "";
  addChatUser(text);
  wsSend({ type: "chat_send", text });
  setVoiceState(voiceState === "off" ? "off" : "idle");
}

function pttDown(): void {
  if (voiceState === "listening") return;
  wsSend({ type: "voice_ptt_down" });
}

function pttUp(): void {
  wsSend({ type: "voice_ptt_up" });
}

// ---------------------------------------------------------------------------
// Modale Réglages (micro / haut-parleurs)
// ---------------------------------------------------------------------------
const settingsModal = el<HTMLElement>("settings-modal");
const selInput = el<HTMLSelectElement>("sel-input");
const selOutput = el<HTMLSelectElement>("sel-output");
const inVoiceAnswers = el<HTMLInputElement>("in-voice-answers");

interface AudioDevice {
  index: number;
  name: string;
  hostapi: string;
  default: boolean;
}

function fillDeviceSelect(
  select: HTMLSelectElement,
  devices: AudioDevice[],
  current: number | null | undefined
): void {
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

async function openSettingsModal(): Promise<void> {
  settingsModal.classList.add("open");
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
    selInput.innerHTML = `<option>indisponible</option>`;
    selOutput.innerHTML = `<option>indisponible</option>`;
    toast("Impossible de lister les périphériques audio", "warn");
  }
}

function closeSettingsModal(): void {
  settingsModal.classList.remove("open");
}

async function applyAudioSettings(): Promise<void> {
  const input = selInput.value === "sys" ? null : Number(selInput.value);
  const output = selOutput.value === "sys" ? null : Number(selOutput.value);
  const btn = el<HTMLButtonElement>("btn-settings-apply");
  btn.disabled = true;
  try {
    const res = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        audio: {
          input_device: input,
          output_device: output,
          voice_answers: inVoiceAnswers.checked,
        },
      }),
    });
    if (!res.ok) throw new Error(await res.text());
    closeSettingsModal();
    toast("Réglages audio appliqués — micro redémarré", "success");
  } catch {
    toast("Échec de l'application des réglages audio", "warn");
  } finally {
    btn.disabled = false;
  }
}

function handleHello(msg: ServerMessage): void {
  const status = msg.status as StatusPayload;
  applySettingsToForm(status.settings.gestures);
  updateMarkers(status.settings.gestures.pinch_enter_ratio, status.settings.gestures.pinch_exit_ratio);
  handleVisionStatus(status.camera);
  if (status.gesture && typeof status.gesture.pinch_ratio === "number") {
    applySnapshot(status.gesture as Snapshot);
  }
  setMenuOpen(Boolean(status.menu?.menu_open));
  if (status.settings.audio && typeof status.settings.audio.voice_answers === "boolean") {
    inVoiceAnswers.checked = status.settings.audio.voice_answers;
  }
  if (status.voice) {
    setVoiceState(String((status.voice as Record<string, unknown>).state ?? "off"), status.voice as Record<string, unknown>);
  }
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
      handleVoiceState(msg);
      break;
    case "assistant_transcript":
      handleTranscript(msg);
      break;
    case "assistant_reply":
      handleAssistantReply(msg);
      break;
    case "settings_updated":
      applySettingsToForm((msg.settings as { gestures: GestureSettings }).gestures);
      break;
    default:
      break;
  }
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
  socket.onopen = () => setConn(true);
  socket.onmessage = (ev: MessageEvent<string>) => {
    try {
      handleMessage(JSON.parse(ev.data) as ServerMessage);
    } catch (err) {
      console.error("message invalide", err);
    }
  };
  socket.onclose = () => {
    setConn(false);
    window.setTimeout(connect, 1500);
  };
  socket.onerror = () => socket.close();
}

// ---------------------------------------------------------------------------
// Démarrage
// ---------------------------------------------------------------------------
const bg = initBackground(el<HTMLCanvasElement>("bg"));
buildMenu();
renderFingers();
layoutMenu();
tickClock();
window.setInterval(tickClock, 1000);
window.addEventListener("resize", layoutMenu);

el("btn-apply").addEventListener("click", () => void applySettings());
previewWrap.addEventListener("click", () => {
  void fetch("/api/camera/restart", { method: "POST" });
  toast("Redémarrage de la caméra…");
});

// --- Assistant vocal : Espace = push-to-talk, bouton micro, champ texte ---
function isTypingTarget(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    (target instanceof HTMLElement && target.isContentEditable)
  );
}

window.addEventListener("keydown", (ev: KeyboardEvent) => {
  if (ev.key === "Escape" && ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "menu_close" }));
    return;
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

// Modale Réglages
el("btn-settings").addEventListener("click", () => void openSettingsModal());
el("btn-settings-close").addEventListener("click", closeSettingsModal);
el("btn-settings-cancel").addEventListener("click", closeSettingsModal);
el("btn-settings-apply").addEventListener("click", () => void applyAudioSettings());
settingsModal.addEventListener("click", (ev) => {
  if (ev.target === settingsModal) closeSettingsModal();
});

connect();
