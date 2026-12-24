/**
 * Stanley — Module Notes (page "Notes").
 * CRUD local via API backend (/api/notes, /api/notes/ai, /api/notes/{id}).
 * Dossiers, favoris, recherche, actions IA (résumer/reformuler/corriger/tâches/organiser).
 */

export interface Note {
  id: number;
  ts: string;
  content: string;
  folder: string;
  tags: string[];
  favorite: boolean;
  updated_at: string;
}

export interface NotesApi {
  list: (opts?: { limit?: number; folder?: string; favorite?: boolean; query?: string }) => Promise<Note[]>;
  add: (content: string, folder?: string, tags?: string) => Promise<Note>;
  update: (id: number, patch: { content?: string; folder?: string; tags?: string; favorite?: boolean }) => Promise<Note>;
  del: (id: number) => Promise<boolean>;
  folders: () => Promise<Array<{ name: string; count: number }>>;
  ai: (action: string, noteId?: number, folder?: string, apply?: boolean) => Promise<any>;
}

export function createNotes(
  container: HTMLElement,
  opts: { api: NotesApi; onChange?: () => void },
): { init: () => void; dispose: () => void; refresh: () => void } {
  const api = opts.api;
  let disposed = false;

  // Éléments DOM (créés par index.html, on les récupère)
  const $ = (id: string) => document.getElementById(id);
  const searchInput = $("notes-search") as HTMLInputElement | null;
  const folderSelect = $("notes-folder") as HTMLSelectElement | null;
  const favoriteCb = $("notes-favorite") as HTMLInputElement | null;
  const btnAdd = $("btn-notes-add") as HTMLButtonElement | null;
  const listEl = $("notes-list") as HTMLElement | null;
  const emptyEl = $("notes-empty") as HTMLElement | null;
  const titleInput = $("note-title") as HTMLInputElement | null;
  const contentInput = $("note-content") as HTMLTextAreaElement | null;
  const metaEl = $("note-meta") as HTMLElement | null;
  const btnSave = $("btn-notes-save") as HTMLButtonElement | null;
  const btnDel = $("btn-notes-delete") as HTMLButtonElement | null;
  const btnCancel = $("btn-notes-cancel") as HTMLButtonElement | null;
  const aiResult = $("notes-ai-result") as HTMLElement | null;
  const toastEl = $("notes-toast") as HTMLElement | null;

  let editingId: number | null = null;
  let notes: Note[] = [];

  function toast(msg: string, ms = 2500) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    setTimeout(() => { toastEl.classList.add("hidden"); }, ms);
  }

  function escapeHtml(t: string) {
    return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c] || c));
  }

  async function refresh() {
    if (disposed) return;
    const folder = folderSelect?.value && folderSelect.value !== "*" ? folderSelect.value : undefined;
    const favorite = favoriteCb?.checked ? true : undefined;
    const query = searchInput?.value?.trim() || undefined;
    try {
      notes = await api.list({ limit: 100, folder, favorite, query });
      renderList();
      renderFolders();
      if (opts.onChange) opts.onChange();
    } catch (e) {
      console.error("notes refresh", e);
      toast("Impossible de charger les notes");
    }
  }

  async function renderFolders() {
    if (!folderSelect) return;
    const cur = folderSelect.value;
    folderSelect.innerHTML = '<option value="*">Tous les dossiers</option>';
    try {
      const folders = await api.folders();
      for (const f of folders) {
        const o = document.createElement("option");
        o.value = f.name;
        o.textContent = `${f.name} (${f.count})`;
        folderSelect.appendChild(o);
      }
      if (cur && Array.from(folderSelect.options).some(o => o.value === cur)) folderSelect.value = cur;
    } catch { /* ignore */ }
  }

  function renderList() {
    if (!listEl || !emptyEl) return;
    listEl.innerHTML = "";
    if (notes.length === 0) {
      listEl.classList.add("hidden");
      emptyEl.classList.remove("hidden");
      return;
    }
    listEl.classList.remove("hidden");
    emptyEl.classList.add("hidden");
    for (const n of notes) {
      const div = document.createElement("div");
      div.className = "note-item" + (editingId === n.id ? " selected" : "");
      const fav = n.favorite ? " ★" : "";
      const tags = n.tags && n.tags.length ? " [" + n.tags.join(", ") + "]" : "";
      div.innerHTML = `
        <div class="ntitle">${escapeHtml(n.content.split("\n")[0])}</div>
        <div class="nmeta">${escapeHtml(n.folder || "Général")}${tags}${fav} · ${new Date(n.ts).toLocaleString("fr-FR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}</div>
        <div class="ncontent">${escapeHtml(n.content).slice(0, 160)}${n.content.length > 160 ? "…" : ""}</div>
      `;
      div.addEventListener("click", () => openNote(n));
      listEl.appendChild(div);
    }
  }

  function openNote(n: Note) {
    editingId = n.id;
    if (titleInput) titleInput.value = n.content.split("\n")[0] || `Note #${n.id}`;
    if (contentInput) contentInput.value = n.content;
    if (metaEl) metaEl.textContent = `Dossier : ${n.folder || "Général"} · ${n.tags?.join(", ") || "—"} · favori : ${n.favorite ? "oui" : "non"} · modifiée le ${new Date(n.updated_at || n.ts).toLocaleString("fr-FR")}`;
    if (btnSave) btnSave.classList.remove("hidden");
    if (btnDel) btnDel.classList.remove("hidden");
    if (btnCancel) btnCancel.classList.remove("hidden");
    renderList();
    if (aiResult) aiResult.textContent = "";
  }

  function clearEdit() {
    editingId = null;
    if (titleInput) titleInput.value = "";
    if (contentInput) contentInput.value = "";
    if (metaEl) metaEl.textContent = "";
    if (btnSave) btnSave.classList.add("hidden");
    if (btnDel) btnDel.classList.add("hidden");
    if (btnCancel) btnCancel.classList.add("hidden");
    if (aiResult) aiResult.textContent = "";
    renderList();
  }

  async function addNote() {
    if (!contentInput) return;
    const text = contentInput.value.trim();
    if (!text) { toast("Note vide"); return; }
    try {
      const n = await api.add(text, folderSelect?.value || "Général", "");
      toast("Note créée");
      clearEdit();
      await refresh();
    } catch (e) { toast("Échec de la création"); }
  }

  async function saveNote() {
    if (editingId == null || !contentInput) return;
    const patch: any = { content: contentInput.value.trim() };
    if (titleInput) patch.folder = titleInput.value || "Général";
    try {
      await api.update(editingId, patch);
      toast("Note enregistrée");
      clearEdit();
      await refresh();
    } catch (e) { toast("Échec de l'enregistrement"); }
  }

  async function deleteNote() {
    if (editingId == null) return;
    if (!confirm("Supprimer cette note ?")) return;
    try {
      const ok = await api.del(editingId);
      if (ok) {
        toast("Note supprimée");
        clearEdit();
        await refresh();
      }
    } catch { toast("Échec de la suppression"); }
  }

  async function runAI(action: string) {
    if (!aiResult) return;
    aiResult.textContent = "Traitement…";
    try {
      let targetId: number | undefined;
      if (action === "summarize" || action === "rephrase" || action === "correct") {
        targetId = editingId ?? undefined;
      }
      const res = await api.ai(action, targetId);
      if (res.ok === false) {
        aiResult.textContent = res.text || res.error || "Action IA indisponible.";
        aiResult.style.color = "var(--red)";
        return;
      }
      aiResult.style.color = "";
      if (res.text) {
        aiResult.textContent = res.text;
      } else if (res.tasks) {
        aiResult.textContent = res.tasks.map((t: any) => "- " + t.task).join("\n") || "Aucune tâche.";
      } else if (res.moves) {
        aiResult.textContent = `${res.moves.length} note(s) rangée(s).`;
        await refresh();
      } else {
        aiResult.textContent = JSON.stringify(res);
      }
    } catch (e) {
      aiResult.textContent = "Erreur IA : " + String(e);
      aiResult.style.color = "var(--red)";
    }
  }

  function init() {
    if (btnAdd) btnAdd.addEventListener("click", () => { clearEdit(); contentInput?.focus(); });
    if (btnSave) btnSave.addEventListener("click", saveNote);
    if (btnDel) btnDel.addEventListener("click", deleteNote);
    if (btnCancel) btnCancel.addEventListener("click", clearEdit);
    if (searchInput) {
      searchInput.addEventListener("input", () => { clearTimeout((searchInput as any)._t); (searchInput as any)._t = setTimeout(refresh, 300); });
    }
    const btnClearSearch = $("btn-notes-clear-search") as HTMLButtonElement | null;
    if (btnClearSearch) btnClearSearch.addEventListener("click", () => { if (searchInput) { searchInput.value = ""; refresh(); } });
    if (folderSelect) folderSelect.addEventListener("change", refresh);
    if (favoriteCb) favoriteCb.addEventListener("change", refresh);
    const aiBtns = document.querySelectorAll<HTMLElement>(".ai-btn");
    for (const b of aiBtns) {
      b.addEventListener("click", () => runAI(b.dataset.action || ""));
    }
    refresh();
  }

  function dispose() {
    disposed = true;
  }

  return { init, dispose, refresh };
}
