/**
 * Stanley — Module Réglages (centre de configuration, modal à onglets).
 * Appelle les routes backend : /api/settings/secrets, /api/faces/*, /api/history, etc.
 */

export interface SettingsApi {
  secretsStatus: () => Promise<{ [provider: string]: { configured: boolean; masked?: string } }>;
  secretsSet: (provider: string, value: string) => Promise<any>;
  secretsDel: (provider: string) => Promise<any>;
  facesStatus: () => Promise<any>;
  facesEnroll: (name: string, consent: boolean, samples?: number) => Promise<any>;
  facesDel: (name: string) => Promise<any>;
  facesClear: () => Promise<any>;
  historyClear: () => Promise<number>;
  settingsGet: () => Promise<any>;
  settingsPost: (body: any) => Promise<any>;
}

export function createSettings(
  container: HTMLElement,
  opts: { api: SettingsApi; onSecretsUpdated?: () => void; onFacesUpdated?: () => void },
): { init: () => void; dispose: () => void; open: () => void; close: () => void } {
  const api = opts.api;
  let disposed = false;
  const backdrop = document.getElementById("settings-modal") as HTMLElement | null;
  const btnClose = document.getElementById("btn-settings-close") as HTMLButtonElement | null;
  const btnCancel = document.getElementById("btn-settings-cancel") as HTMLButtonElement | null;
  const btnApply = document.getElementById("btn-settings-apply") as HTMLButtonElement | null;
  const tabs = Array.from(document.querySelectorAll<HTMLElement>(".settings-tabs .tab"));
  const panels = Array.from(document.querySelectorAll<HTMLElement>(".tab-panel"));

  function showTab(tabId: string) {
    for (const t of tabs) {
      t.classList.toggle("active", t.dataset.tab === tabId);
    }
    for (const p of panels) {
      p.classList.toggle("active", p.dataset.tab === tabId);
    }
  }

  function openModal() {
    if (backdrop) backdrop.classList.add("open");
    showTab(tabs.find(t => t.classList.contains("active"))?.dataset.tab || "ia");
    refreshSecrets();
    refreshFaces();
    refreshHistoryCount();
  }

  function closeModal() {
    if (backdrop) backdrop.classList.remove("open");
  }

  async function refreshSecrets() {
    const listEl = document.getElementById("s-secrets-list") as HTMLElement | null;
    const statusEl = document.getElementById("s-secrets-status") as HTMLElement | null;
    if (!listEl) return;
    try {
      const secrets = await api.secretsStatus();
      listEl.innerHTML = "";
      let anyConfigured = false;
      for (const [provider, info] of Object.entries(secrets)) {
        const configured = !!(info as any).configured;
        if (configured) anyConfigured = true;
        const row = document.createElement("div");
        row.className = "secret-row";
        row.innerHTML = `<span class="secret-name">${provider}</span><span class="secret-masked">${configured ? "configurée (••••)" : "non configurée"}</span>`;
        listEl.appendChild(row);
      }
      if (statusEl) statusEl.textContent = anyConfigured ? "Clés API présentes (masquées)." : "Aucune clé API configurée.";
    } catch (e) {
      if (statusEl) statusEl.textContent = "Erreur chargement secrets.";
      console.error("secrets", e);
    }
  }

  async function refreshFaces() {
    const listEl = document.getElementById("faces-profiles-list") as HTMLElement | null;
    const statusEl = document.getElementById("faces-status") as HTMLElement | null;
    if (!listEl) return;
    try {
      const st = await api.facesStatus();
      listEl.innerHTML = "";
      const profiles = (st as any).profiles || [];
      if (profiles.length === 0) listEl.textContent = "Aucun profil facial enregistré.";
      for (const p of profiles) {
        const row = document.createElement("div");
        row.className = "face-row";
        row.innerHTML = `<span class="face-name">${String(p.name).replace(/[<>&"]/g, "")}</span><span class="face-score">${Number(p.score || 0).toFixed(2)}</span>`;
        listEl.appendChild(row);
      }
      if (statusEl) {
        statusEl.textContent = `Profils : ${profiles.length} · seuil : ${(st as any).threshold ?? "—"} · ${(st as any).enabled ? "activé" : "désactivé"}`;
      }
    } catch (e) {
      if (statusEl) statusEl.textContent = "Erreur chargement visages.";
      console.error("faces", e);
    }
  }

  async function refreshHistoryCount() {
    const el = document.getElementById("privacy-history-count") as HTMLElement | null;
    if (!el) return;
    try {
      // réutilise l'endpoint history si disponible ; on tente un GET léger
      const res = await fetch("/api/history?limit=1");
      const data = await res.json();
      el.textContent = `Messages stockés : ${data.count ?? 0}`;
    } catch { el.textContent = "Historique : indisponible"; }
  }

  function init() {
    if (btnClose) btnClose.addEventListener("click", closeModal);
    if (btnCancel) btnCancel.addEventListener("click", closeModal);
    if (backdrop) {
      backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closeModal(); });
    }
    for (const t of tabs) {
      t.addEventListener("click", () => showTab(t.dataset.tab || ""));
    }
    // Secrets
    const btnSecretSet = document.getElementById("btn-secret-set") as HTMLButtonElement | null;
    const btnSecretDel = document.getElementById("btn-secret-del") as HTMLButtonElement | null;
    const selProv = document.getElementById("s-secret-provider") as HTMLSelectElement | null;
    const valProv = document.getElementById("s-secret-value") as HTMLInputElement | null;
    if (btnSecretSet && selProv && valProv) {
      btnSecretSet.addEventListener("click", async () => {
        try {
          await api.secretsSet(selProv.value, valProv.value);
          valProv.value = "";
          refreshSecrets();
          if (opts.onSecretsUpdated) opts.onSecretsUpdated();
          toastMsg("Clé enregistrée.");
        } catch (e) { toastMsg("Échec enregistrement clé"); }
      });
    }
    if (btnSecretDel && selProv) {
      btnSecretDel.addEventListener("click", async () => {
        try {
          await api.secretsDel(selProv.value);
          refreshSecrets();
          if (opts.onSecretsUpdated) opts.onSecretsUpdated();
          toastMsg("Clé supprimée.");
        } catch (e) { toastMsg("Échec suppression"); }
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
        if (!name) { toastMsg("Nom requis"); return; }
        if (!consentCb || !consentCb.checked) { toastMsg("Consent requis"); return; }
        try {
          const res = await api.facesEnroll(name, true, 5);
          toastMsg(res.ok !== false ? "Profil enregistré." : (res.error || "Échec enrollment"));
          refreshFaces();
          if (opts.onFacesUpdated) opts.onFacesUpdated();
        } catch (e) { toastMsg("Erreur enrollment"); }
      });
    }
    if (btnStatus) btnStatus.addEventListener("click", refreshFaces);
    const btnClearHist = document.getElementById("btn-privacy-clear-history") as HTMLButtonElement | null;
    const btnClearMem = document.getElementById("btn-privacy-clear-memory") as HTMLButtonElement | null;
    if (btnClearHist) btnClearHist.addEventListener("click", async () => {
      if (!confirm("Effacer l'historique des conversations ?")) return;
      try {
        const n = await api.historyClear();
        toastMsg(`${n} message(s) effacé(s).`);
        refreshHistoryCount();
      } catch { toastMsg("Échec effacement historique"); }
    });
    if (btnClearMem) btnClearMem.addEventListener("click", async () => {
      if (!confirm("Effacer la mémoire visuelle ?")) return;
      try {
        const res = await fetch("/api/memory/visual/clear", { method: "POST" });
        if (!res.ok) throw new Error(String(res.status));
        toastMsg("Mémoire visuelle effacée.");
      } catch { toastMsg("Échec effacement mémoire"); }
    });
  }

  function toastMsg(msg: string) {
    const el = document.getElementById("toast") as HTMLElement | null;
    if (!el) return;
    el.textContent = msg;
    el.className = "toast show success";
    setTimeout(() => el.classList.remove("show"), 2500);
  }

  function dispose() { disposed = true; }

  return { init, dispose, open: openModal, close: closeModal };
}
