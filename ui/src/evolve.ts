/**
 * Stanley — Espace 04 Évolution (auto-amélioration encadrée).
 */

interface ProposalSummary {
  id: string;
  created_at: string;
  prompt: string;
  tier: string;
  summary: string;
  status: string;
  files: string[];
  base_commit: string;
  applied_commit?: string | null;
  revert_commit?: string | null;
  needs_restart?: boolean;
  error?: string | null;
}

interface ProposalDetail extends ProposalSummary {
  diff?: string;
  check_log?: string;
}

interface SelfImproveStatus {
  enabled: boolean;
  tier: "safe" | "extended";
  head_commit: string;
  clean_git: boolean;
  allowlist: { exact: string[]; prefixes: string[] };
  denylist: { exact: string[]; prefixes: string[] };
  pending_boot: Record<string, unknown> | null;
  proposals: ProposalSummary[];
}

export interface EvolveController {
  init: () => void;
  refresh: () => Promise<void>;
}

const STATUS_META: Record<string, { label: string; cls: string }> = {
  ready: { label: "Tests OK", cls: "ready" },
  failed_checks: { label: "Échec tests", cls: "failed" },
  applied: { label: "Appliqué", cls: "applied" },
  rolled_back: { label: "Annulé", cls: "rolled" },
  discarded: { label: "Écarté", cls: "discarded" },
};

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderDiff(diff: string): string {
  if (!diff.trim()) return '<div class="evolve-empty">Aucun diff disponible.</div>';
  return diff
    .split("\n")
    .map((line) => {
      let cls = "diff-ctx";
      if (line.startsWith("+") && !line.startsWith("+++")) cls = "diff-add";
      else if (line.startsWith("-") && !line.startsWith("---")) cls = "diff-del";
      else if (line.startsWith("@@") || line.startsWith("diff --git") || line.startsWith("index ")) cls = "diff-hunk";
      return `<div class="${cls}">${escapeHtml(line) || " "}</div>`;
    })
    .join("");
}

export function createEvolve(
  root: HTMLElement,
  opts: { toast: (msg: string, kind?: "info" | "success" | "warn") => void },
): EvolveController {
  let initialized = false;
  let busy = false;
  let status: SelfImproveStatus | null = null;
  let selectedId: string | null = null;
  let selectedDetail: ProposalDetail | null = null;

  let headBadge!: HTMLElement;
  let tierSelect!: HTMLSelectElement;
  let rollbackLastBtn!: HTMLButtonElement;
  let restartBtn!: HTMLButtonElement;
  let promptInput!: HTMLTextAreaElement;
  let filesInput!: HTMLInputElement;
  let proposeBtn!: HTMLButtonElement;
  let listEl!: HTMLElement;
  let detailEl!: HTMLElement;

  async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...init,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(String(data?.error || `HTTP ${res.status}`));
    }
    return data as T;
  }

  function renderList(): void {
    const proposals = status?.proposals ?? [];
    if (!proposals.length) {
      listEl.innerHTML = '<div class="evolve-empty">Aucune proposition pour l’instant.</div>';
      return;
    }
    listEl.innerHTML = proposals
      .map((p) => {
        const meta = STATUS_META[p.status] ?? { label: p.status, cls: "discarded" };
        const active = p.id === selectedId ? " is-selected" : "";
        return (
          `<button type="button" class="evolve-item${active}" data-id="${escapeHtml(p.id)}">` +
          `<div class="evolve-item-top">` +
          `<span class="evolve-badge ${meta.cls}">${escapeHtml(meta.label)}</span>` +
          `<span class="evolve-item-id">${escapeHtml(p.id)}</span>` +
          `</div>` +
          `<div class="evolve-item-summary">${escapeHtml(p.summary || p.prompt)}</div>` +
          `<div class="evolve-item-files">${escapeHtml(p.files.join(", "))}</div>` +
          `</button>`
        );
      })
      .join("");
    listEl.querySelectorAll<HTMLButtonElement>(".evolve-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.id;
        if (id) void selectProposal(id);
      });
    });
  }

  function renderDetail(): void {
    const p = selectedDetail;
    if (!p) {
      detailEl.innerHTML = '<div class="evolve-empty">Sélectionne une proposition pour voir le diff et les tests.</div>';
      return;
    }
    const meta = STATUS_META[p.status] ?? { label: p.status, cls: "discarded" };
    const tags = p.files.map((f) => `<span class="evolve-file-tag">${escapeHtml(f)}</span>`).join("");
    const restartHint = p.needs_restart
      ? '<div class="evolve-note">Modifie du code Python : un redémarrage de Stanley est nécessaire après application ou rollback.</div>'
      : "";
    const actions: string[] = [];
    if (p.status === "ready") {
      actions.push(`<button type="button" class="primary" id="btn-evolve-apply">✓ Appliquer ce patch</button>`);
    }
    if (p.status === "applied") {
      actions.push(`<button type="button" class="ghost danger" id="btn-evolve-rollback">↩ Rollback ce patch</button>`);
    }
    if (p.status === "ready" || p.status === "failed_checks") {
      actions.push(`<button type="button" class="ghost" id="btn-evolve-discard">✕ Écarter</button>`);
    }
    detailEl.innerHTML =
      `<div class="evolve-detail-head">` +
      `<div><span class="evolve-badge ${meta.cls}">${escapeHtml(meta.label)}</span> <strong>${escapeHtml(p.summary)}</strong></div>` +
      `<div class="evolve-detail-actions">${actions.join("")}</div>` +
      `</div>` +
      `<div class="evolve-file-tags">${tags}</div>` +
      restartHint +
      `<div class="evolve-diff" aria-label="Diff unifié">${renderDiff(p.diff || "")}</div>` +
      `<details class="evolve-log"${p.status === "failed_checks" ? " open" : ""}>` +
      `<summary>Journal des vérifications (${escapeHtml(p.id)})</summary>` +
      `<pre>${escapeHtml(p.check_log || "Aucune sortie.")}</pre>` +
      `</details>`;

    detailEl.querySelector<HTMLButtonElement>("#btn-evolve-apply")?.addEventListener("click", () => {
      void applyProposal(p);
    });
    detailEl.querySelector<HTMLButtonElement>("#btn-evolve-rollback")?.addEventListener("click", () => {
      void rollbackProposal(p.id);
    });
    detailEl.querySelector<HTMLButtonElement>("#btn-evolve-discard")?.addEventListener("click", () => {
      void discardProposal(p.id);
    });
  }

  function renderStatusBar(): void {
    if (!status) return;
    headBadge.textContent = `HEAD ${status.head_commit || "?"}${status.clean_git ? "" : " · modifs locales"}`;
    tierSelect.value = status.tier;
    const hasApplied = status.proposals.some((p) => p.status === "applied");
    rollbackLastBtn.disabled = busy || !hasApplied;
    proposeBtn.disabled = busy;
    proposeBtn.textContent = busy ? "Génération & tests…" : "Générer & tester (worktree isolé)";
  }

  async function selectProposal(id: string): Promise<void> {
    selectedId = id;
    renderList();
    try {
      selectedDetail = await apiJson<ProposalDetail>(`/api/self-improve/proposals/${encodeURIComponent(id)}`);
    } catch (err) {
      opts.toast(`Chargement impossible : ${String(err)}`, "warn");
      selectedDetail = null;
    }
    renderDetail();
  }

  async function refresh(): Promise<void> {
    try {
      status = await apiJson<SelfImproveStatus>("/api/self-improve/status");
    } catch (err) {
      opts.toast(`Statut Évolution indisponible : ${String(err)}`, "warn");
      return;
    }
    renderStatusBar();
    if (!selectedId && status.proposals.length > 0) {
      selectedId = status.proposals[0].id;
    }
    if (selectedId && !status.proposals.some((p) => p.id === selectedId)) {
      selectedId = status.proposals[0]?.id ?? null;
      selectedDetail = null;
    }
    renderList();
    if (selectedId) {
      try {
        selectedDetail = await apiJson<ProposalDetail>(`/api/self-improve/proposals/${encodeURIComponent(selectedId)}`);
      } catch {
        selectedDetail = null;
      }
    } else {
      selectedDetail = null;
    }
    renderDetail();
  }

  async function handlePropose(): Promise<void> {
    const prompt = promptInput.value.trim();
    if (prompt.length < 4) {
      opts.toast("Décris la modification souhaitée (4 caractères min).", "warn");
      return;
    }
    const rawTargets = filesInput.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    busy = true;
    renderStatusBar();
    try {
      const res = await apiJson<{ ok: boolean; proposal: ProposalDetail }>("/api/self-improve/propose", {
        method: "POST",
        body: JSON.stringify({
          prompt,
          target_files: rawTargets.length ? rawTargets : undefined,
          tier: tierSelect.value,
        }),
      });
      selectedId = res.proposal.id;
      selectedDetail = res.proposal;
      promptInput.value = "";
      opts.toast(
        res.proposal.status === "ready"
          ? "Proposition testée et prête à appliquer."
          : "Proposition générée, mais des tests ont échoué.",
        res.proposal.status === "ready" ? "success" : "warn",
      );
      await refresh();
    } catch (err) {
      opts.toast(`Échec génération : ${err instanceof Error ? err.message : String(err)}`, "warn");
    } finally {
      busy = false;
      renderStatusBar();
    }
  }

  async function applyProposal(p: ProposalDetail): Promise<void> {
    if (!confirm(`Appliquer et commiter le patch « ${p.summary} » (${p.files.join(", ")}) ?`)) return;
    busy = true;
    renderStatusBar();
    try {
      const res = await apiJson<{ ok: boolean; proposal: ProposalDetail }>(
        `/api/self-improve/apply/${encodeURIComponent(p.id)}`,
        { method: "POST", body: JSON.stringify({ confirm: true }) },
      );
      selectedDetail = res.proposal;
      opts.toast(
        res.proposal.needs_restart
          ? "Patch appliqué. Redémarre Stanley pour activer le code Python."
          : "Patch appliqué et commité.",
        "success",
      );
      await refresh();
    } catch (err) {
      opts.toast(`Application refusée : ${err instanceof Error ? err.message : String(err)}`, "warn");
    } finally {
      busy = false;
      renderStatusBar();
    }
  }

  async function rollbackProposal(proposalId?: string): Promise<void> {
    const label = proposalId ? `le patch ${proposalId}` : "le dernier patch appliqué";
    if (!confirm(`Annuler (git revert) ${label} ?`)) return;
    busy = true;
    renderStatusBar();
    try {
      const res = await apiJson<{ ok: boolean; proposal: ProposalDetail }>("/api/self-improve/rollback", {
        method: "POST",
        body: JSON.stringify(proposalId ? { proposal_id: proposalId } : {}),
      });
      selectedId = res.proposal.id;
      selectedDetail = res.proposal;
      opts.toast("Rollback effectué.", "success");
      await refresh();
    } catch (err) {
      opts.toast(`Échec rollback : ${err instanceof Error ? err.message : String(err)}`, "warn");
    } finally {
      busy = false;
      renderStatusBar();
    }
  }

  async function discardProposal(proposalId: string): Promise<void> {
    try {
      await apiJson(`/api/self-improve/discard/${encodeURIComponent(proposalId)}`, { method: "POST" });
      opts.toast("Proposition écartée.", "info");
      await refresh();
    } catch (err) {
      opts.toast(`Échec : ${err instanceof Error ? err.message : String(err)}`, "warn");
    }
  }

  function init(): void {
    if (initialized) return;
    initialized = true;
    root.innerHTML =
      `<div class="evolve-toolbar">` +
      `<span class="evolve-head-badge" id="evolve-head">HEAD …</span>` +
      `<label class="evolve-tier">Périmètre <select id="evolve-tier">` +
      `<option value="safe">Sûr (UI, Scène 3D, Tests)</option>` +
      `<option value="extended">Étendu (+ Brain, Services)</option>` +
      `</select></label>` +
      `<div class="evolve-toolbar-actions">` +
      `<button type="button" class="ghost danger" id="btn-evolve-rollback-last" disabled>↩ Rollback dernier patch</button>` +
      `<button type="button" class="ghost" id="btn-evolve-restart">⟳ Redémarrer Stanley</button>` +
      `</div>` +
      `</div>` +
      `<div class="evolve-form">` +
      `<textarea id="evolve-prompt" rows="2" placeholder="Ex : change la couleur de l'accent en ambre, ou ajoute un modèle 3D de lampe…"></textarea>` +
      `<div class="evolve-form-row">` +
      `<input type="text" id="evolve-files" placeholder="Fichiers ciblés optionnels (ex : ui/src/style.css, ui/index.html)" />` +
      `<button type="button" class="primary" id="btn-evolve-propose">Générer &amp; tester (worktree isolé)</button>` +
      `</div>` +
      `</div>` +
      `<div class="evolve-split">` +
      `<div class="evolve-list" id="evolve-list"></div>` +
      `<div class="evolve-detail" id="evolve-detail"></div>` +
      `</div>`;

    headBadge = root.querySelector<HTMLElement>("#evolve-head")!;
    tierSelect = root.querySelector<HTMLSelectElement>("#evolve-tier")!;
    rollbackLastBtn = root.querySelector<HTMLButtonElement>("#btn-evolve-rollback-last")!;
    restartBtn = root.querySelector<HTMLButtonElement>("#btn-evolve-restart")!;
    promptInput = root.querySelector<HTMLTextAreaElement>("#evolve-prompt")!;
    filesInput = root.querySelector<HTMLInputElement>("#evolve-files")!;
    proposeBtn = root.querySelector<HTMLButtonElement>("#btn-evolve-propose")!;
    listEl = root.querySelector<HTMLElement>("#evolve-list")!;
    detailEl = root.querySelector<HTMLElement>("#evolve-detail")!;

    tierSelect.addEventListener("change", async () => {
      try {
        await apiJson("/api/self-improve/tier", {
          method: "POST",
          body: JSON.stringify({ tier: tierSelect.value }),
        });
        opts.toast(`Périmètre : ${tierSelect.value === "extended" ? "Étendu" : "Sûr"}`, "info");
        await refresh();
      } catch (err) {
        opts.toast(`Échec changement périmètre : ${String(err)}`, "warn");
      }
    });
    proposeBtn.addEventListener("click", () => void handlePropose());
    rollbackLastBtn.addEventListener("click", () => void rollbackProposal());
    restartBtn.addEventListener("click", async () => {
      if (!confirm("Redémarrer Stanley maintenant ?")) return;
      try {
        await apiJson("/api/self-improve/restart", { method: "POST" });
        opts.toast("Redémarrage demandé…", "info");
      } catch (err) {
        opts.toast(`Redémarrage impossible : ${String(err)}`, "warn");
      }
    });
  }

  return { init, refresh };
}
