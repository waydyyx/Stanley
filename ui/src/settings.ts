/**
 * Modale de réglages Stanley : onglets, secrets, visages, confidentialité,
 * services (écran, Blender, fonctions personnelles) et application unifiée
 * de tous les réglages vers /api/settings.
 */

export interface SettingsApi {
  secretsStatus: () => Promise<any>;
  secretsSet: (provider: string, value: string) => Promise<any>;
  secretsDel: (provider: string) => Promise<any>;
  facesStatus: () => Promise<any>;
  facesEnroll: (name: string, consent: boolean, samples: number) => Promise<any>;
  facesDel: (name: string) => Promise<any>;
  facesClear: () => Promise<any>;
  historyClear: () => Promise<number>;
  settingsGet: () => Promise<any>;
  settingsPost: (patch: any) => Promise<any>;
  screenStatus: () => Promise<any>;
  screenStart: (payload: { max_s: number; consent_confirmed: boolean }) => Promise<any>;
  screenStop: () => Promise<any>;
  screenPauseToggle: () => Promise<any>;
  blenderStatus: () => Promise<any>;
  blenderToken: () => Promise<any>;
  blenderPing: () => Promise<any>;
}

export interface SettingsOptions {
  api: SettingsApi;
  onSecretsUpdated?: () => void;
  onFacesUpdated?: () => void;
}

export interface SettingsController {
  init: () => void;
  dispose: () => void;
  open: () => void;
  close: () => void;
  refreshSecrets: () => Promise<void>;
  refreshFaces: () => Promise<void>;
  refreshHistoryCount: () => Promise<void>;
  refreshScreen: () => Promise<void>;
  refreshBlender: () => Promise<void>;
  loadSettings: (settings: any) => void;
  collectPatch: () => any;
  apply: () => Promise<any>;
}

const ERROR_MESSAGES: Array<[string, string]> = [
  ["capture_ecran_desactivee", "Observation d'écran désactivée : coche la case puis « Appliquer »."],
  ["consentement_requis:screen_session", "Consentement explicite requis pour l'observation d'écran."],
  ["session_ecran_expiree", "Session d'observation d'écran expirée."],
  ["pont_blender_desactive", "Pont Blender désactivé : coche la case puis « Appliquer »."],
  ["jeton_pont_absent", "Aucun jeton Blender : génère-en un d'abord."],
  ["hote_local_uniquement", "Hôte Blender refusé : adresse locale uniquement."],
  ["authentification_pont_refusee", "Jeton refusé par le pont Blender."],
  ["blender_non_connecte", "Addon Blender non connecté (pont local injoignable)."],
  ["pont_blender_indisponible", "Pont Blender indisponible : Blender ou l'addon n'est pas lancé."],
  ["operation_blender_non_autorisee", "Opération Blender non autorisée."],
  ["settings_invalides", "Réglages invalides : vérifie les valeurs saisies."],
];

export function formatSettingsError(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err ?? "");
  for (const [needle, label] of ERROR_MESSAGES) {
    if (raw.includes(needle)) return label;
  }
  return raw || "Erreur inconnue";
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function setCheck(id: string, checked: boolean): void {
  const box = document.getElementById(id) as HTMLInputElement | null;
  if (box) box.checked = Boolean(checked);
}

function isCheck(id: string): boolean {
  const box = document.getElementById(id) as HTMLInputElement | null;
  return Boolean(box?.checked);
}

function setValue(id: string, value: string | number): void {
  const input = document.getElementById(id) as HTMLInputElement | HTMLSelectElement | null;
  if (input) input.value = String(value);
}

function selectHasValue(select: HTMLSelectElement, value: string): boolean {
  return Array.from(select.options).some((opt) => opt.value === value);
}

function setSelect(select: HTMLSelectElement | null, value: string, fallback = "sys"): void {
  if (!select) return;
  if (selectHasValue(select, value)) select.value = value;
  else if (selectHasValue(select, fallback)) select.value = fallback;
}

function setSelectOrAdd(select: HTMLSelectElement | null, value: string): void {
  if (!select) return;
  if (!selectHasValue(select, value)) {
    const opt = document.createElement("option");
    opt.value = value;
    opt.textContent = value;
    select.appendChild(opt);
  }
  select.value = value;
}

let toastTimer: number | undefined;
function toastMsg(text: string): void {
  const toast = document.getElementById("toast");
  if (!toast) return;
  toast.textContent = text;
  toast.className = "toast show success";
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toast.className = "toast";
  }, 2800);
}

export function createSettings(container: HTMLElement, opts: SettingsOptions): SettingsController {
  const { api } = opts;
  let disposed = false;
  let currentTab = "ia";
  let loaded: any = null;
  let applying = false;

  const backdrop = container;
  const btnClose = document.getElementById("btn-settings-close");
  const btnCancel = document.getElementById("btn-settings-cancel");
  const tabs = Array.from(backdrop.querySelectorAll<HTMLElement>(".settings-tabs .tab"));
  const panels = Array.from(backdrop.querySelectorAll<HTMLElement>(".tab-panel"));

  function showTab(tabId: string): void {
    currentTab = tabId;
    for (const tab of tabs) {
      const active = tab.dataset.tab === tabId;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const panel of panels) {
      panel.classList.toggle("active", panel.dataset.tab === tabId);
    }
  }

  function openModal(): void {
    backdrop.classList.add("open");
    showTab(currentTab);
    void refreshSecrets();
    void refreshFaces();
    void refreshHistoryCount();
    void refreshScreen();
    void refreshBlender();
  }

  function closeModal(): void {
    backdrop.classList.remove("open");
  }

  // ------------------------------------------------------------------ secrets
  async function refreshSecrets(): Promise<void> {
    const list = document.getElementById("s-secrets-list");
    const status = document.getElementById("s-secrets-status");
    try {
      const data = await api.secretsStatus();
      const raw = data?.secrets ?? {};
      const escapeHtml = (value: unknown): string =>
        String(value ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch] || ch);
      const entries: Array<{ provider: string; masked: string; configured: boolean }> = Array.isArray(raw)
        ? raw.map((s: any) => ({ provider: String(s?.provider ?? "?"), masked: String(s?.masked ?? ""), configured: s?.configured !== false }))
        : Object.entries(raw as Record<string, any>).map(([provider, info]: [string, any]) => ({
            provider,
            masked: String(info?.masked ?? ""),
            configured: info?.configured !== false,
          }));
      const configured = entries.filter((s) => s.configured);
      if (status) status.textContent = configured.length ? `${configured.length} secret(s) configuré(s)` : "Aucun secret configuré";
      if (list) {
        list.innerHTML = configured.length
          ? configured
              .map(
                (s) =>
                  `<div class="secret-row"><span class="secret-name">${escapeHtml(s.provider)}</span><span class="secret-masked">${escapeHtml(s.masked || "••••")}</span></div>`,
              )
              .join("")
          : `<div class="modal-note">Aucun secret configuré.</div>`;
      }
    } catch {
      if (status) status.textContent = "Secrets indisponibles";
    }
  }

  // ------------------------------------------------------------------- faces
  async function refreshFaces(): Promise<void> {
    const list = document.getElementById("faces-profiles-list");
    const status = document.getElementById("faces-status");
    try {
      const data = await api.facesStatus();
      const profiles: any[] = data.profiles || [];
      if (status) status.textContent = `${profiles.length} profil(s) enregistré(s)`;
      if (list) {
        list.innerHTML = profiles.length
          ? profiles
              .map((p) => {
                const name = p.name || p.label || p.id || "?";
                const safe = encodeURIComponent(name);
                return `<div class="face-row"><span>${name}</span><button class="ghost small face-del" data-name="${safe}">Supprimer</button></div>`;
              })
              .join("")
          : `<div class="modal-note">Aucun profil enregistré.</div>`;
        list.querySelectorAll<HTMLButtonElement>(".face-del").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const name = decodeURIComponent(btn.dataset.name || "");
            if (!name) return;
            try {
              await api.facesDel(name);
              toastMsg("Profil supprimé.");
              await refreshFaces();
              opts.onFacesUpdated?.();
            } catch {
              toastMsg("Échec de la suppression.");
            }
          });
        });
      }
    } catch {
      if (status) status.textContent = "Profils indisponibles";
    }
  }

  async function refreshHistoryCount(): Promise<void> {
    const el = document.getElementById("privacy-history-count");
    if (!el) return;
    try {
      const res = await fetch("/api/history?limit=1");
      const data = await res.json();
      el.textContent = `Messages stockés : ${data.count ?? 0}`;
    } catch {
      el.textContent = "Historique : indisponible";
    }
  }

  // ------------------------------------------------------------------ screen
  function renderScreen(st: any): void {
    const status = document.getElementById("screen-session-status");
    const startBtn = document.getElementById("btn-screen-start") as HTMLButtonElement | null;
    const stopBtn = document.getElementById("btn-screen-stop") as HTMLButtonElement | null;
    const pauseBtn = document.getElementById("btn-screen-pause") as HTMLButtonElement | null;
    const enabled = Boolean(st?.enabled);
    const active = Boolean(st?.active);
    const paused = Boolean(st?.paused);
    const remaining = Math.max(0, Math.ceil(Number(st?.session_remaining_s ?? 0)));
    if (status) {
      if (!enabled) {
        status.textContent = "Statut écran : observation désactivée (aucune capture).";
      } else if (active) {
        status.textContent = paused
          ? `Statut écran : session en pause — ${remaining} s restantes — ${st?.captures ?? 0} capture(s).`
          : `Statut écran : session active — ${remaining} s restantes — ${st?.captures ?? 0} capture(s).`;
      } else {
        status.textContent = paused
          ? "Statut écran : prête, observation en pause."
          : "Statut écran : prête, aucune session active.";
      }
    }
    if (startBtn) startBtn.disabled = !enabled || active;
    if (stopBtn) stopBtn.disabled = !active;
    if (pauseBtn) {
      pauseBtn.disabled = !enabled;
      pauseBtn.textContent = paused ? "▶ Reprendre" : "⏸ Pause";
    }
  }

  async function refreshScreen(): Promise<void> {
    try {
      renderScreen(await api.screenStatus());
    } catch {
      const status = document.getElementById("screen-session-status");
      if (status) status.textContent = "Statut écran indisponible.";
    }
  }

  // ----------------------------------------------------------------- blender
  async function refreshBlender(): Promise<void> {
    const status = document.getElementById("blender-status");
    try {
      const st = await api.blenderStatus();
      if (status) {
        status.textContent =
          `Blender : pont ${st.enabled ? "activé" : "désactivé"} · jeton ${st.token_configured ? "configuré" : "absent"}` +
          ` · ${st.host}:${st.port} · LAB reste l'éditeur principal · aucun code libre.`;
      }
    } catch {
      if (status) status.textContent = "Blender : statut indisponible.";
    }
  }

  // ----------------------------------------------------------------- settings
  function modelForProvider(provider: string, ai: any): string {
    if (provider === "groq") return ai?.groq_model || "";
    if (provider === "gemini") return ai?.gemini_model || "";
    if (provider === "ollama") return ai?.ollama_model || "";
    return "";
  }

  function loadSettings(settings: any): void {
    loaded = settings || {};
    const ai = loaded.ai || {};
    const vision = loaded.vision || {};
    const faces = loaded.faces || {};
    const appearance = loaded.appearance || {};
    const screen = loaded.screen || {};
    const exp = loaded.experience || {};
    const audio = loaded.audio || {};

    const providerSel = document.getElementById("s-llm-provider") as HTMLSelectElement | null;
    if (providerSel) {
      const provider = (ai.provider_order && ai.provider_order[0]) || "groq";
      setSelect(providerSel, provider, "groq");
    }
    const modelInput = document.getElementById("s-llm-model") as HTMLInputElement | null;
    if (modelInput && providerSel) modelInput.value = modelForProvider(providerSel.value, ai);
    setValue("s-llm-temp", clampNumber(ai.temperature, 0, 2, 0.4));
    setValue("s-llm-max", clampNumber(ai.max_tokens, 1, 8192, 700));

    const camRes = document.getElementById("s-cam-res") as HTMLSelectElement | null;
    if (camRes) {
      const width = Number(vision.width) || 640;
      const height = Number(vision.height) || 480;
      setSelectOrAdd(camRes, `${width}x${height}`);
    }
    setValue("s-cam-index", 0);
    setValue("s-cam-fps", clampNumber(vision.target_fps, 1, 60, 12));

    setCheck("s-face-detect", faces.detection_enabled !== false);
    setValue("s-face-conf", clampNumber(faces.detection_confidence, 0, 1, 0.5));
    setValue("s-face-max", clampNumber(Math.round(Number(faces.max_faces ?? 5)), 1, 10, 5));
    setCheck("s-face-recog", faces.recognition_enabled !== false);
    setValue("s-face-thresh", clampNumber(faces.match_threshold, 0, 1, 0.78));

    const themeSel = document.getElementById("s-theme") as HTMLSelectElement | null;
    setSelect(themeSel, ["dark", "light", "bpsr"].includes(appearance.theme) ? appearance.theme : "dark", "dark");
    setCheck("s-anim", appearance.animations !== false);
    setCheck("s-holo", appearance.hologram !== false);

    setCheck("s-screen", Boolean(screen.enabled));
    const maxInput = document.getElementById("s-screen-max") as HTMLInputElement | null;
    if (maxInput) maxInput.value = String(clampNumber(screen.session_max_s, 5, 600, 60));

    const services: Array<[string, any]> = [
      ["s-memory", loaded.long_memory],
      ["s-agenda", loaded.agenda],
      ["s-email", loaded.email],
      ["s-web", loaded.web_search],
      ["s-files", loaded.files],
      ["s-pc", loaded.pc],
      ["s-voiceid", loaded.voice_id],
      ["s-blender", loaded.blender],
    ];
    for (const [id, section] of services) setCheck(id, Boolean(section?.enabled));

    setCheck("s-streaming", exp.streaming_enabled !== false);
    setCheck("s-followup", Number(exp.followup_window_s ?? 8) > 0);
    setCheck("s-bargein", exp.barge_in_enabled !== false);

    const inputSel = document.getElementById("s-audio-input") as HTMLSelectElement | null;
    const outputSel = document.getElementById("s-audio-output") as HTMLSelectElement | null;
    setSelect(inputSel, audio.input_device == null ? "sys" : String(audio.input_device));
    setSelect(outputSel, audio.output_device == null ? "sys" : String(audio.output_device));
    setCheck("s-audio-answers", audio.voice_answers !== false);
    setValue("s-audio-silence", clampNumber(audio.silence_ms, 200, 5000, 2500));
    setValue("s-audio-max", clampNumber(audio.max_record_s, 1, 60, 60));
  }

  function collectPatch(): any {
    const base = loaded || {};
    const aiBase = base.ai || {};
    const facesBase = base.faces || {};
    const expBase = base.experience || {};

    const provider = (document.getElementById("s-llm-provider") as HTMLSelectElement | null)?.value || "groq";
    const model = ((document.getElementById("s-llm-model") as HTMLInputElement | null)?.value || "").trim();
    const providerOrder = [provider];
    for (const p of Array.isArray(aiBase.provider_order) ? aiBase.provider_order : []) {
      if (typeof p === "string" && p && !providerOrder.includes(p)) providerOrder.push(p);
    }
    for (const p of ["groq", "gemini", "ollama"]) {
      if (!providerOrder.includes(p)) providerOrder.push(p);
    }
    const aiPatch: any = {
      provider_order: providerOrder,
      temperature: clampNumber((document.getElementById("s-llm-temp") as HTMLInputElement | null)?.value, 0, 2, 0.4),
      max_tokens: clampNumber((document.getElementById("s-llm-max") as HTMLInputElement | null)?.value, 1, 8192, 700),
    };
    if (model) {
      if (provider === "groq") aiPatch.groq_model = model;
      else if (provider === "gemini") aiPatch.gemini_model = model;
      else if (provider === "ollama") aiPatch.ollama_model = model;
    }

    const camRes = (document.getElementById("s-cam-res") as HTMLSelectElement | null)?.value || "640x480";
    const [widthRaw, heightRaw] = camRes.split("x");
    const visionPatch = {
      width: clampNumber(widthRaw, 160, 3840, 640),
      height: clampNumber(heightRaw, 120, 2160, 480),
      target_fps: clampNumber((document.getElementById("s-cam-fps") as HTMLInputElement | null)?.value, 1, 60, 12),
    };

    const facesPatch = {
      detection_enabled: isCheck("s-face-detect"),
      detection_confidence: clampNumber((document.getElementById("s-face-conf") as HTMLInputElement | null)?.value, 0, 1, 0.5),
      max_faces: clampNumber(
        Math.round(Number((document.getElementById("s-face-max") as HTMLInputElement | null)?.value ?? 5)),
        1,
        10,
        5,
      ),
      recognition_enabled: isCheck("s-face-recog"),
      match_threshold: clampNumber((document.getElementById("s-face-thresh") as HTMLInputElement | null)?.value, 0, 1, 0.78),
    };

    const themeValue = (document.getElementById("s-theme") as HTMLSelectElement | null)?.value;
    const theme = ["dark", "light", "bpsr"].includes(themeValue || "") ? themeValue : "dark";
    const appearancePatch = {
      theme,
      animations: isCheck("s-anim"),
      hologram: isCheck("s-holo"),
    };

    const screenPatch = {
      enabled: isCheck("s-screen"),
      session_max_s: clampNumber((document.getElementById("s-screen-max") as HTMLInputElement | null)?.value, 5, 600, 60),
    };

    const followupBase = clampNumber(expBase.followup_window_s, 0, 60, 8) || 8;
    const experiencePatch = {
      streaming_enabled: isCheck("s-streaming"),
      followup_window_s: isCheck("s-followup") ? followupBase : 0,
      barge_in_enabled: isCheck("s-bargein"),
      voice_progressive: expBase.voice_progressive !== false,
    };

    const patch: any = {
      ai: aiPatch,
      vision: visionPatch,
      faces: facesPatch,
      appearance: appearancePatch,
      screen: screenPatch,
      experience: experiencePatch,
      long_memory: { enabled: isCheck("s-memory") },
      agenda: { enabled: isCheck("s-agenda") },
      email: { enabled: isCheck("s-email") },
      web_search: { enabled: isCheck("s-web") },
      files: { enabled: isCheck("s-files") },
      pc: { enabled: isCheck("s-pc") },
      voice_id: { enabled: isCheck("s-voiceid") },
      blender: { enabled: isCheck("s-blender") },
    };

    const audioPatch: any = {
      voice_answers: isCheck("s-audio-answers"),
      silence_ms: clampNumber((document.getElementById("s-audio-silence") as HTMLInputElement | null)?.value, 200, 5000, 2500),
      max_record_s: clampNumber((document.getElementById("s-audio-max") as HTMLInputElement | null)?.value, 1, 60, 60),
    };
    const inputSel = document.getElementById("s-audio-input") as HTMLSelectElement | null;
    if (inputSel && inputSel.value) {
      if (inputSel.value === "sys") audioPatch.input_device = null;
      else if (/^\d+$/.test(inputSel.value)) audioPatch.input_device = Number(inputSel.value);
    }
    const outputSel = document.getElementById("s-audio-output") as HTMLSelectElement | null;
    if (outputSel && outputSel.value) {
      if (outputSel.value === "sys") audioPatch.output_device = null;
      else if (/^\d+$/.test(outputSel.value)) audioPatch.output_device = Number(outputSel.value);
    }
    patch.audio = audioPatch;
    // Les champs sans base chargée (ex. visages) gardent leurs valeurs par défaut.
    void facesBase;
    return patch;
  }

  async function apply(): Promise<any> {
    if (applying) return null;
    applying = true;
    try {
      const res = await api.settingsPost(collectPatch());
      const settings = res?.settings ?? (await api.settingsGet());
      loadSettings(settings);
      await Promise.allSettled([refreshScreen(), refreshBlender()]);
      return settings;
    } finally {
      applying = false;
    }
  }

  function init(): void {
    if (disposed) return;
    const providerSel = document.getElementById("s-llm-provider") as HTMLSelectElement | null;
    const modelInput = document.getElementById("s-llm-model") as HTMLInputElement | null;
    providerSel?.addEventListener("change", () => {
      if (modelInput && loaded) modelInput.value = modelForProvider(providerSel.value, loaded.ai || {});
    });

    if (btnClose) btnClose.addEventListener("click", closeModal);
    if (btnCancel) btnCancel.addEventListener("click", closeModal);
    backdrop.addEventListener("click", (ev) => {
      if (ev.target === backdrop) closeModal();
    });
    for (const tab of tabs) {
      tab.addEventListener("click", () => showTab(tab.dataset.tab || "ia"));
    }

    // Secrets
    const btnSet = document.getElementById("btn-secret-set") as HTMLButtonElement | null;
    const btnDel = document.getElementById("btn-secret-del") as HTMLButtonElement | null;
    const provider = document.getElementById("s-secret-provider") as HTMLSelectElement | null;
    const value = document.getElementById("s-secret-value") as HTMLInputElement | null;
    if (btnSet && provider) {
      btnSet.addEventListener("click", async () => {
        const val = value?.value.trim();
        if (!val) {
          toastMsg("Valeur du secret requise.");
          return;
        }
        try {
          await api.secretsSet(provider.value, val);
          if (value) value.value = "";
          toastMsg("Secret enregistré dans le coffre Windows.");
          await refreshSecrets();
          opts.onSecretsUpdated?.();
        } catch {
          toastMsg("Échec de l'enregistrement du secret.");
        }
      });
    }
    if (btnDel && provider) {
      btnDel.addEventListener("click", async () => {
        try {
          await api.secretsDel(provider.value);
          toastMsg("Secret supprimé.");
          await refreshSecrets();
          opts.onSecretsUpdated?.();
        } catch {
          toastMsg("Échec de la suppression du secret.");
        }
      });
    }

    // Visages
    const btnEnroll = document.getElementById("btn-face-enroll") as HTMLButtonElement | null;
    const btnStatus = document.getElementById("btn-face-status") as HTMLButtonElement | null;
    const enrollName = document.getElementById("s-face-enroll-name") as HTMLInputElement | null;
    const consentCb = document.getElementById("s-face-consent") as HTMLInputElement | null;
    if (btnEnroll && enrollName) {
      btnEnroll.addEventListener("click", async () => {
        const name = enrollName.value.trim();
        if (!name) {
          toastMsg("Nom requis");
          return;
        }
        if (!consentCb || !consentCb.checked) {
          toastMsg("Consent requis");
          return;
        }
        try {
          const res = await api.facesEnroll(name, true, 5);
          toastMsg(res.ok !== false ? "Profil enregistré." : res.error || "Échec enrollment");
          await refreshFaces();
          opts.onFacesUpdated?.();
        } catch {
          toastMsg("Erreur enrollment");
        }
      });
    }
    if (btnStatus) btnStatus.addEventListener("click", () => void refreshFaces());

    // Confidentialité
    const btnClearHist = document.getElementById("btn-privacy-clear-history") as HTMLButtonElement | null;
    const btnClearMem = document.getElementById("btn-privacy-clear-memory") as HTMLButtonElement | null;
    if (btnClearHist) {
      btnClearHist.addEventListener("click", async () => {
        if (!window.confirm("Effacer tout l'historique de conversation ? Cette action est irréversible.")) return;
        try {
          const cleared = await api.historyClear();
          toastMsg(`${cleared} message(s) supprimé(s).`);
          await refreshHistoryCount();
        } catch {
          toastMsg("Échec de la suppression de l'historique.");
        }
      });
    }
    if (btnClearMem) {
      btnClearMem.addEventListener("click", async () => {
        if (!window.confirm("Effacer toute la mémoire visuelle ? Cette action est irréversible.")) return;
        try {
          await fetch("/api/memory/visual/clear", { method: "POST" });
          toastMsg("Mémoire visuelle effacée.");
        } catch {
          toastMsg("Échec de l'effacement de la mémoire visuelle.");
        }
      });
    }

    // Observation d'écran
    const btnScreenStart = document.getElementById("btn-screen-start") as HTMLButtonElement | null;
    const btnScreenStop = document.getElementById("btn-screen-stop") as HTMLButtonElement | null;
    const btnScreenPause = document.getElementById("btn-screen-pause") as HTMLButtonElement | null;
    if (btnScreenStart) {
      btnScreenStart.addEventListener("click", async () => {
        if (!isCheck("s-screen-consent")) {
          toastMsg("Consentement explicite requis pour l'observation d'écran.");
          return;
        }
        const maxS = Math.round(
          clampNumber((document.getElementById("s-screen-max") as HTMLInputElement | null)?.value, 5, 600, 60),
        );
        const ok = window.confirm(
          `Démarrer une session d'observation d'écran de ${maxS} secondes maximum ?\n\n` +
            "Les captures restent en mémoire uniquement, ne sont jamais écrites sur disque ni journalisées. " +
            "Tu peux mettre en pause ou arrêter à tout moment (Ctrl+Maj+P).",
        );
        if (!ok) return;
        try {
          const st = await api.screenStart({ max_s: maxS, consent_confirmed: true });
          setCheck("s-screen-consent", false);
          renderScreen(st);
          toastMsg(`Session d'écran démarrée (${st.session_max_s ?? maxS} s max).`);
        } catch (e) {
          toastMsg(`Échec démarrage : ${formatSettingsError(e)}`);
        }
      });
    }
    if (btnScreenStop) {
      btnScreenStop.addEventListener("click", async () => {
        try {
          const st = await api.screenStop();
          renderScreen(st);
          toastMsg("Session d'écran arrêtée.");
        } catch (e) {
          toastMsg(`Échec arrêt : ${formatSettingsError(e)}`);
        }
      });
    }
    if (btnScreenPause) {
      btnScreenPause.addEventListener("click", async () => {
        try {
          const st = await api.screenPauseToggle();
          renderScreen(st);
          toastMsg(st.paused ? "Observation d'écran en pause." : "Observation d'écran reprise.");
        } catch (e) {
          toastMsg(`Échec pause : ${formatSettingsError(e)}`);
        }
      });
    }

    // Pont Blender
    const btnBlenderToken = document.getElementById("btn-blender-token") as HTMLButtonElement | null;
    const btnBlenderPing = document.getElementById("btn-blender-ping") as HTMLButtonElement | null;
    const tokenRow = document.getElementById("blender-token-row");
    const tokenOut = document.getElementById("blender-token-out") as HTMLInputElement | null;
    const pingResult = document.getElementById("blender-ping-result");
    if (btnBlenderToken) {
      btnBlenderToken.addEventListener("click", async () => {
        const ok = window.confirm(
          "Générer un nouveau jeton pour le pont Blender local ?\n\n" +
            "Il remplace l'ancien jeton, est stocké dans le Gestionnaire d'identifiants Windows et ne sera affiché qu'une seule fois.",
        );
        if (!ok) return;
        try {
          const res = await api.blenderToken();
          if (tokenRow) tokenRow.classList.remove("hidden");
          if (tokenOut) tokenOut.value = res.token || "";
          toastMsg("Jeton Blender généré — copie-le dans l'addon maintenant.");
          await refreshBlender();
        } catch (e) {
          toastMsg(`Échec jeton : ${formatSettingsError(e)}`);
        }
      });
    }
    if (btnBlenderPing) {
      btnBlenderPing.addEventListener("click", async () => {
        try {
          const res = await api.blenderPing();
          if (pingResult) pingResult.textContent = `Ping OK : ${JSON.stringify(res).slice(0, 200)}`;
          toastMsg("Pont Blender joignable.");
        } catch (e) {
          const msg = formatSettingsError(e);
          if (pingResult) pingResult.textContent = `Ping impossible : ${msg}`;
          toastMsg(`Pont Blender : ${msg}`);
        }
      });
    }
  }

  return {
    init,
    dispose() {
      disposed = true;
    },
    open: openModal,
    close: closeModal,
    refreshSecrets,
    refreshFaces,
    refreshHistoryCount,
    refreshScreen,
    refreshBlender,
    loadSettings,
    collectPatch,
    apply,
  };
}
