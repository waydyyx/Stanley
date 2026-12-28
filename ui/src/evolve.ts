/**
 * Stanley — Centre 04 Évolution (5 onglets : Apprentissage, Code, Skills & Routines, Voix & Mots, Studio Web).
 */

type TabId = "learning" | "code" | "skills" | "voice" | "web";

interface ProposalSummary {
  id: string;
  created_at: string;
  prompt: string;
  tier: string;
  summary: string;
  status: string;
  files: string[];
  base_commit: string;
  needs_restart?: boolean;
}
interface ProposalDetail extends ProposalSummary {
  diff?: string;
  check_log?: string;
}
interface FailureEntry {
  id: string;
  ts: string;
  source: string;
  tool: string;
  error: string;
  user_text: string;
}
interface SelfImproveStatus {
  enabled: boolean;
  tier: "safe" | "extended" | "full";
  head_commit: string;
  clean_git: boolean;
  recent_failures: FailureEntry[];
  proposals: ProposalSummary[];
}
interface Episode {
  id: number;
  domain: string;
  trigger_text: string;
  failure_kind: string;
  lesson: string;
  utility_score: number;
  times_applied: number;
  promoted: boolean;
  pinned: boolean;
  active: boolean;
}
interface ProviderStat {
  provider: string;
  domain: string;
  successes: number;
  failures: number;
  rate: number;
  avg_latency_ms: number;
}
interface LearningSummary {
  active_episodes: number;
  promoted_count: number;
  pruned_count: number;
  golden_count: number;
  provider_stats: ProviderStat[];
  recent_episodes: Episode[];
}
interface GoldenCase {
  id: string;
  input_text: string;
  domain: string;
  expected_tool?: string | null;
  forbidden_tool?: string | null;
  note?: string;
}
interface SkillSummary {
  slug: string;
  name: string;
  triggers: string[];
  enabled: boolean;
  versions: number;
  preview: string;
}
interface SkillDetail extends SkillSummary {
  instructions: string;
}
interface RoutineEntry {
  id: string;
  name: string;
  trigger: string;
  steps: string[];
}
interface Recipe3D {
  id: string;
  name: string;
  english_prompt: string;
  scale: number;
  color?: string | null;
}
interface VoiceLexiconState {
  vocabulary: string[];
  replacements: Record<string, string>;
  recent_transcripts: Array<{ ts: number; raw: string; corrected: string; confidence: number }>;
}
interface WebProject {
  slug: string;
  name: string;
  summary: string;
  versions: number;
  files: string[];
  preview_url: string;
  audit: { score: number; warnings: string[] };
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

function esc(text: string): string {
  return String(text ?? "")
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
      return `<div class="${cls}">${esc(line) || " "}</div>`;
    })
    .join("");
}

export function createEvolve(
  root: HTMLElement,
  opts: { toast: (msg: string, kind?: "info" | "success" | "warn") => void },
): EvolveController {
  let initialized = false;
  let activeTab: TabId = "learning";
  let busy = false;

  let status: SelfImproveStatus | null = null;
  let selectedProposalId: string | null = null;
  let selectedProposal: ProposalDetail | null = null;
  let learning: LearningSummary | null = null;
  let goldenCases: GoldenCase[] = [];
  let skills: SkillSummary[] = [];
  let selectedSkill: SkillDetail | null = null;
  let routines: RoutineEntry[] = [];
  let recipes: Recipe3D[] = [];
  let lexicon: VoiceLexiconState | null = null;
  let webProjects: WebProject[] = [];
  let selectedWebSlug: string | undefined = undefined;
  let webViewport: "desktop" | "mobile" = "desktop";

  let bodyEl!: HTMLElement;

  async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
    const res = await fetch(url, { headers: { "Content-Type": "application/json" }, ...init });
    const data = await res.json();
    if (!res.ok) throw new Error(String(data?.error || `HTTP ${res.status}`));
    return data as T;
  }

  function errToast(prefix: string, err: unknown): void {
    opts.toast(`${prefix} : ${err instanceof Error ? err.message : String(err)}`, "warn");
  }

  function setActiveTab(tab: TabId): void {
    activeTab = tab;
    root.querySelectorAll<HTMLButtonElement>(".evolve-subtab").forEach((btn) => {
      const on = btn.dataset.tab === tab;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", String(on));
    });
    void refresh();
  }

  // ------------------------------------------------------- 1. Apprentissage
  function renderLearning(): void {
    const l = learning;
    const stats = l?.provider_stats ?? [];
    const episodes = l?.recent_episodes ?? [];
    const failures = status?.recent_failures ?? [];
    bodyEl.innerHTML =
      `<div class="evolve-cards">` +
      `<div class="evolve-stat-card"><span>Leçons actives</span><b>${l?.active_episodes ?? 0}</b></div>` +
      `<div class="evolve-stat-card"><span>Promues en Skills</span><b>${l?.promoted_count ?? 0}</b></div>` +
      `<div class="evolve-stat-card"><span>Élaguées (oubli)</span><b>${l?.pruned_count ?? 0}</b></div>` +
      `<div class="evolve-stat-card"><span>Tests Golden</span><b>${l?.golden_count ?? 0}</b></div>` +
      `</div>` +
      `<div class="evolve-toolbar">` +
      `<button type="button" class="primary" id="btn-learn-consolidate">Consolider (Mode Sommeil)</button>` +
      `<button type="button" class="ghost" id="btn-learn-fix-last" ${failures.length ? "" : "disabled"}>Analyser &amp; réparer dernière erreur (${failures.length})</button>` +
      `</div>` +
      `<div class="evolve-split">` +
      `<div class="evolve-list">` +
      `<div class="block-head"><span>Leçons anti-récidive</span></div>` +
      `<div class="evolve-form-row">` +
      `<input type="text" id="in-learn-lesson" placeholder="Ex : pour une forêt, utilise generate_3d_model" />` +
      `<button type="button" class="primary small" id="btn-learn-add">+</button>` +
      `</div>` +
      (episodes.length
        ? episodes
            .map(
              (ep) =>
                `<div class="evolve-item">` +
                `<div class="evolve-item-top"><span class="evolve-badge ${ep.active ? "ready" : "discarded"}">${esc(ep.domain)} · ${ep.utility_score}</span>` +
                `<span class="evolve-item-id">${ep.promoted ? "promue" : ep.pinned ? "épinglée" : ep.failure_kind}</span></div>` +
                `<div class="evolve-item-summary">${esc(ep.lesson)}</div>` +
                `<div class="evolve-row-actions">` +
                `<button type="button" class="ghost small" data-pin="${ep.id}" data-val="${ep.pinned ? "0" : "1"}">${ep.pinned ? "Désépingler" : "Épingler"}</button>` +
                `<button type="button" class="ghost danger small" data-del-ep="${ep.id}">✕</button>` +
                `</div></div>`,
            )
            .join("")
        : '<div class="evolve-empty">Aucune leçon encore enregistrée.</div>') +
      `</div>` +
      `<div class="evolve-detail">` +
      `<div class="block-head"><span>Fiabilité des modèles LLM par domaine</span></div>` +
      (stats.length
        ? `<table class="evolve-table"><thead><tr><th>Domaine</th><th>Modèle</th><th>Succès</th><th>Échecs</th><th>Taux</th><th>Latence</th></tr></thead><tbody>` +
          stats
            .map(
              (s) =>
                `<tr><td>${esc(s.domain)}</td><td>${esc(s.provider)}</td><td>${s.successes}</td><td>${s.failures}</td><td>${Math.round(s.rate * 100)}%</td><td>${Math.round(s.avg_latency_ms)} ms</td></tr>`,
            )
            .join("") +
          `</tbody></table>`
        : '<div class="evolve-empty">Pas encore assez de métriques pour le routage adaptatif.</div>') +
      `<div class="block-head" style="margin-top:8px;"><span>Tests Golden anti-régression</span></div>` +
      (goldenCases.length
        ? goldenCases
            .map(
              (c) =>
                `<div class="evolve-item"><div class="evolve-item-top"><span class="evolve-badge applied">${esc(c.domain)}</span>` +
                `<button type="button" class="ghost danger small" data-del-gc="${esc(c.id)}">✕</button></div>` +
                `<div class="evolve-item-summary">${esc(c.input_text)}</div>` +
                `<div class="evolve-item-files">${esc(c.note || c.expected_tool || "")}</div></div>`,
            )
            .join("")
        : '<div class="evolve-empty">Aucun cas Golden. Les corrections vocales et manuelles les créent ici.</div>') +
      `</div></div>`;

    bodyEl.querySelector("#btn-learn-consolidate")?.addEventListener("click", async () => {
      try {
        const rep = await apiJson<{ promoted: number; pruned: number }>("/api/learning/consolidate", { method: "POST" });
        opts.toast(`Consolidation : ${rep.promoted} promue(s), ${rep.pruned} élaguée(s).`, "success");
        await refresh();
      } catch (e) {
        errToast("Consolidation échouée", e);
      }
    });
    bodyEl.querySelector("#btn-learn-fix-last")?.addEventListener("click", async () => {
      try {
        const res = await apiJson<{ proposal: ProposalDetail }>("/api/self-improve/fix-last-failure", { method: "POST", body: "{}" });
        selectedProposalId = res.proposal.id;
        selectedProposal = res.proposal;
        opts.toast("Correctif proposé dans l'onglet Code & Patchs.", "success");
        setActiveTab("code");
      } catch (e) {
        errToast("Diagnostic échoué", e);
      }
    });
    bodyEl.querySelector("#btn-learn-add")?.addEventListener("click", async () => {
      const inp = bodyEl.querySelector<HTMLInputElement>("#in-learn-lesson");
      const lesson = inp?.value.trim() ?? "";
      if (lesson.length < 4) return;
      try {
        await apiJson("/api/learning/episodes", { method: "POST", body: JSON.stringify({ lesson, pinned: true }) });
        opts.toast("Leçon ajoutée.", "success");
        await refresh();
      } catch (e) {
        errToast("Ajout échoué", e);
      }
    });
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-pin]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await apiJson(`/api/learning/episodes/${btn.dataset.pin}/pin`, {
          method: "POST",
          body: JSON.stringify({ pinned: btn.dataset.val === "1" }),
        });
        await refresh();
      }),
    );
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-del-ep]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await apiJson(`/api/learning/episodes/${btn.dataset.delEp}`, { method: "DELETE" });
        await refresh();
      }),
    );
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-del-gc]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await apiJson(`/api/learning/golden/${encodeURIComponent(btn.dataset.delGc || "")}`, { method: "DELETE" });
        await refresh();
      }),
    );
  }

  // ------------------------------------------------------- 2. Code & Patchs
  function renderCode(): void {
    const proposals = status?.proposals ?? [];
    const hasApplied = proposals.some((p) => p.status === "applied");
    const failures = status?.recent_failures ?? [];
    const p = selectedProposal;
    const pMeta = p ? STATUS_META[p.status] ?? { label: p.status, cls: "discarded" } : null;

    const failBanner = failures.length
      ? `<div class="evolve-note"><span>Dernière erreur : <strong>${esc(failures[0].tool || failures[0].source)}</strong> — ${esc(failures[0].error)}</span> ` +
        `<button type="button" class="ghost small" id="btn-code-fix-err">Réparer cette erreur</button></div>`
      : "";

    bodyEl.innerHTML =
      `<div class="evolve-toolbar">` +
      `<span class="evolve-head-badge">HEAD ${esc(status?.head_commit || "?")}${status?.clean_git ? "" : " · modifs locales"}</span>` +
      `<label class="evolve-tier">Périmètre <select id="evolve-tier">` +
      `<option value="safe"${status?.tier === "safe" ? " selected" : ""}>Sûr (UI, Scène 3D, Tests)</option>` +
      `<option value="extended"${status?.tier === "extended" ? " selected" : ""}>Étendu (+ Brain, Services)</option>` +
      `<option value="full"${status?.tier === "full" ? " selected" : ""}>Complet (+ Audio, Vision, Agent, Skills)</option>` +
      `</select></label>` +
      `<div class="evolve-toolbar-actions">` +
      `<button type="button" class="ghost danger" id="btn-evolve-rollback-last" ${busy || !hasApplied ? "disabled" : ""}>↩ Rollback dernier</button>` +
      `<button type="button" class="ghost" id="btn-evolve-restart">⟳ Redémarrer</button>` +
      `</div></div>` +
      failBanner +
      `<div class="evolve-form">` +
      `<textarea id="evolve-prompt" rows="2" placeholder="Ex : améliore la tolérance de détection de pincement, ou change la couleur d'accent..."></textarea>` +
      `<div class="evolve-form-row">` +
      `<input type="text" id="evolve-files" placeholder="Fichiers ciblés optionnels (ex : src/stanley/audio/stt.py)" />` +
      `<button type="button" class="primary" id="btn-evolve-propose" ${busy ? "disabled" : ""}>${busy ? "Génération & tests…" : "Générer & tester (worktree isolé)"}</button>` +
      `</div></div>` +
      `<div class="evolve-split">` +
      `<div class="evolve-list">` +
      (proposals.length
        ? proposals
            .map((item) => {
              const meta = STATUS_META[item.status] ?? { label: item.status, cls: "discarded" };
              return (
                `<button type="button" class="evolve-item${item.id === selectedProposalId ? " is-selected" : ""}" data-prop="${esc(item.id)}">` +
                `<div class="evolve-item-top"><span class="evolve-badge ${meta.cls}">${esc(meta.label)}</span>` +
                `<span class="evolve-item-id">${esc(item.id)}</span></div>` +
                `<div class="evolve-item-summary">${esc(item.summary || item.prompt)}</div>` +
                `<div class="evolve-item-files">${esc(item.files.join(", "))}</div></button>`
              );
            })
            .join("")
        : '<div class="evolve-empty">Aucune proposition pour l’instant.</div>') +
      `</div>` +
      `<div class="evolve-detail">` +
      (p && pMeta
        ? `<div class="evolve-detail-head">` +
          `<div><span class="evolve-badge ${pMeta.cls}">${esc(pMeta.label)}</span> <strong>${esc(p.summary)}</strong></div>` +
          `<div class="evolve-detail-actions">` +
          (p.status === "ready" ? `<button type="button" class="primary" id="btn-evolve-apply">✓ Appliquer</button>` : "") +
          (p.status === "applied" ? `<button type="button" class="ghost danger" id="btn-evolve-rollback">↩ Rollback</button>` : "") +
          (p.status === "ready" || p.status === "failed_checks" ? `<button type="button" class="ghost" id="btn-evolve-discard">✕ Écarter</button>` : "") +
          `</div></div>` +
          `<div class="evolve-file-tags">${p.files.map((f) => `<span class="evolve-file-tag">${esc(f)}</span>`).join("")}</div>` +
          (p.needs_restart ? '<div class="evolve-note">Modifie du code Python : redémarrage requis après application ou rollback.</div>' : "") +
          `<div class="evolve-diff">${renderDiff(p.diff || "")}</div>` +
          `<details class="evolve-log"${p.status === "failed_checks" ? " open" : ""}><summary>Journal des vérifications</summary><pre>${esc(p.check_log || "Aucune sortie.")}</pre></details>`
        : '<div class="evolve-empty">Sélectionne une proposition pour inspecter le diff et les tests.</div>') +
      `</div></div>`;

    bodyEl.querySelector<HTMLSelectElement>("#evolve-tier")?.addEventListener("change", async (ev) => {
      const val = (ev.target as HTMLSelectElement).value;
      try {
        await apiJson("/api/self-improve/tier", { method: "POST", body: JSON.stringify({ tier: val }) });
        opts.toast(`Périmètre : ${val}`, "info");
        await refresh();
      } catch (e) {
        errToast("Périmètre refusé", e);
      }
    });
    bodyEl.querySelector("#btn-code-fix-err")?.addEventListener("click", async () => {
      busy = true;
      renderCode();
      try {
        const res = await apiJson<{ proposal: ProposalDetail }>("/api/self-improve/fix-last-failure", {
          method: "POST",
          body: JSON.stringify({ failure_id: failures[0].id }),
        });
        selectedProposalId = res.proposal.id;
        selectedProposal = res.proposal;
        opts.toast("Correctif généré en worktree isolé.", "success");
      } catch (e) {
        errToast("Échec réparation", e);
      } finally {
        busy = false;
        await refresh();
      }
    });
    bodyEl.querySelector("#btn-evolve-propose")?.addEventListener("click", async () => {
      const prompt = bodyEl.querySelector<HTMLTextAreaElement>("#evolve-prompt")?.value.trim() ?? "";
      if (prompt.length < 4) return opts.toast("Décris la modification (4 caractères min).", "warn");
      const filesRaw = bodyEl.querySelector<HTMLInputElement>("#evolve-files")?.value ?? "";
      const target_files = filesRaw.split(",").map((s) => s.trim()).filter(Boolean);
      const tier = bodyEl.querySelector<HTMLSelectElement>("#evolve-tier")?.value;
      busy = true;
      renderCode();
      try {
        const res = await apiJson<{ proposal: ProposalDetail }>("/api/self-improve/propose", {
          method: "POST",
          body: JSON.stringify({ prompt, target_files: target_files.length ? target_files : undefined, tier }),
        });
        selectedProposalId = res.proposal.id;
        selectedProposal = res.proposal;
        opts.toast(
          res.proposal.status === "ready" ? "Proposition prête et validée." : "Tests échoués — vérifie le journal.",
          res.proposal.status === "ready" ? "success" : "warn",
        );
      } catch (e) {
        errToast("Échec génération", e);
      } finally {
        busy = false;
        await refresh();
      }
    });
    bodyEl.querySelector("#btn-evolve-rollback-last")?.addEventListener("click", async () => {
      if (!confirm("Annuler (git revert) le dernier patch appliqué ?")) return;
      try {
        await apiJson("/api/self-improve/rollback", { method: "POST", body: "{}" });
        opts.toast("Rollback effectué.", "success");
        await refresh();
      } catch (e) {
        errToast("Échec rollback", e);
      }
    });
    bodyEl.querySelector("#btn-evolve-restart")?.addEventListener("click", async () => {
      if (!confirm("Redémarrer Stanley maintenant ?")) return;
      await apiJson("/api/self-improve/restart", { method: "POST" });
      opts.toast("Redémarrage demandé…", "info");
    });
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-prop]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        selectedProposalId = btn.dataset.prop || null;
        if (selectedProposalId) {
          selectedProposal = await apiJson<ProposalDetail>(`/api/self-improve/proposals/${encodeURIComponent(selectedProposalId)}`);
        }
        renderCode();
      }),
    );
    bodyEl.querySelector("#btn-evolve-apply")?.addEventListener("click", async () => {
      if (!p || !confirm(`Appliquer et commiter « ${p.summary} » (${p.files.join(", ")}) ?`)) return;
      try {
        const res = await apiJson<{ proposal: ProposalDetail }>(`/api/self-improve/apply/${encodeURIComponent(p.id)}`, {
          method: "POST",
          body: JSON.stringify({ confirm: true }),
        });
        selectedProposal = res.proposal;
        opts.toast(res.proposal.needs_restart ? "Appliqué. Redémarre Stanley." : "Appliqué et commité.", "success");
        await refresh();
      } catch (e) {
        errToast("Application refusée", e);
      }
    });
    bodyEl.querySelector("#btn-evolve-rollback")?.addEventListener("click", async () => {
      if (!p || !confirm(`Annuler (git revert) ${p.id} ?`)) return;
      try {
        await apiJson("/api/self-improve/rollback", { method: "POST", body: JSON.stringify({ proposal_id: p.id }) });
        opts.toast("Rollback effectué.", "success");
        await refresh();
      } catch (e) {
        errToast("Échec rollback", e);
      }
    });
    bodyEl.querySelector("#btn-evolve-discard")?.addEventListener("click", async () => {
      if (!p) return;
      await apiJson(`/api/self-improve/discard/${encodeURIComponent(p.id)}`, { method: "POST" });
      await refresh();
    });
  }

  // ------------------------------------------------------- 3. Skills & Routines
  function renderSkills(): void {
    const sk = selectedSkill;
    bodyEl.innerHTML =
      `<div class="evolve-split">` +
      `<div class="evolve-list">` +
      `<div class="block-head"><span>Skills actifs (SKILL.md)</span><button type="button" class="ghost small" id="btn-skill-new">+ Nouveau</button></div>` +
      skills
        .map(
          (s) =>
            `<div class="evolve-item${sk?.slug === s.slug ? " is-selected" : ""}">` +
            `<div class="evolve-item-top">` +
            `<label class="check"><input type="checkbox" data-toggle-skill="${esc(s.slug)}" ${s.enabled ? "checked" : ""} /> <strong>${esc(s.name)}</strong></label>` +
            `<button type="button" class="ghost small" data-open-skill="${esc(s.slug)}">Éditer</button>` +
            `</div><div class="evolve-item-files">${esc(s.triggers.join(", "))} · v+${s.versions}</div></div>`,
        )
        .join("") +
      `<div class="block-head" style="margin-top:8px;"><span>Routines vocales</span></div>` +
      `<div class="evolve-form-row"><input type="text" id="in-rt-trig" placeholder="Déclencheur (mode studio)" /><input type="text" id="in-rt-steps" placeholder="Étapes séparées par ;" /><button type="button" class="primary small" id="btn-rt-add">+</button></div>` +
      routines
        .map(
          (r) =>
            `<div class="evolve-item"><div class="evolve-item-top"><strong>« ${esc(r.trigger)} »</strong><button type="button" class="ghost danger small" data-del-rt="${esc(r.id)}">✕</button></div><div class="evolve-item-files">${esc(r.steps.join(" → "))}</div></div>`,
        )
        .join("") +
      `<div class="block-head" style="margin-top:8px;"><span>Recettes 3D gagnantes</span></div>` +
      `<div class="evolve-form-row"><input type="text" id="in-rc-name" placeholder="Nom (montagne)" /><input type="text" id="in-rc-prompt" placeholder="Prompt anglais TRELLIS.2" /><button type="button" class="primary small" id="btn-rc-add">+</button></div>` +
      recipes
        .map(
          (r) =>
            `<div class="evolve-item"><div class="evolve-item-top"><strong>${esc(r.name)}</strong><button type="button" class="ghost danger small" data-del-rc="${esc(r.id)}">✕</button></div><div class="evolve-item-files">${esc(r.english_prompt)}</div></div>`,
        )
        .join("") +
      `</div>` +
      `<div class="evolve-detail">` +
      `<div class="evolve-form-row">` +
      `<input type="text" id="in-skill-name" placeholder="Nom du skill" value="${esc(sk?.name || "")}" />` +
      `<input type="text" id="in-skill-triggers" placeholder="Déclencheurs séparés par virgules" value="${esc((sk?.triggers || []).join(", "))}" />` +
      `</div>` +
      `<textarea id="in-skill-body" class="evolve-skill-editor" placeholder="Instructions Markdown du skill...">${esc(sk?.instructions || "")}</textarea>` +
      `<div class="evolve-detail-actions">` +
      `<button type="button" class="primary" id="btn-skill-save">Enregistrer</button>` +
      `<button type="button" class="ghost" id="btn-skill-ai">Améliorer via IA (Replay A/B)</button>` +
      `<button type="button" class="ghost danger" id="btn-skill-rollback" ${sk && sk.versions > 0 ? "" : "disabled"}>↩ Version v-1</button>` +
      `</div></div></div>`;

    bodyEl.querySelector("#btn-skill-new")?.addEventListener("click", () => {
      selectedSkill = { slug: "", name: "", triggers: [], enabled: true, versions: 0, preview: "", instructions: "# Nouveau Skill\n- " };
      renderSkills();
    });
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-open-skill]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        selectedSkill = await apiJson<SkillDetail>(`/api/skills/${encodeURIComponent(btn.dataset.openSkill || "")}`);
        renderSkills();
      }),
    );
    bodyEl.querySelectorAll<HTMLInputElement>("[data-toggle-skill]").forEach((cb) =>
      cb.addEventListener("change", async () => {
        await apiJson(`/api/skills/${encodeURIComponent(cb.dataset.toggleSkill || "")}/toggle`, {
          method: "POST",
          body: JSON.stringify({ enabled: cb.checked }),
        });
        await refresh();
      }),
    );
    bodyEl.querySelector("#btn-skill-save")?.addEventListener("click", async () => {
      const name = bodyEl.querySelector<HTMLInputElement>("#in-skill-name")?.value.trim() ?? "";
      const triggers = bodyEl.querySelector<HTMLInputElement>("#in-skill-triggers")?.value ?? "";
      const instructions = bodyEl.querySelector<HTMLTextAreaElement>("#in-skill-body")?.value ?? "";
      try {
        const res = await apiJson<{ skill: SkillDetail }>("/api/skills", {
          method: "POST",
          body: JSON.stringify({
            name,
            triggers,
            instructions,
            slug: sk?.slug || undefined,
            enabled: sk?.enabled ?? true,
          }),
        });
        selectedSkill = res.skill;
        opts.toast("Skill enregistré à chaud.", "success");
        await refresh();
      } catch (e) {
        errToast("Enregistrement refusé", e);
      }
    });
    bodyEl.querySelector("#btn-skill-ai")?.addEventListener("click", async () => {
      const goal = prompt("Comment améliorer ce skill ?");
      if (!goal) return;
      try {
        const res = await apiJson<{ skill: SkillDetail }>("/api/skills/generate", {
          method: "POST",
          body: JSON.stringify({ prompt: goal, slug: sk?.slug || undefined }),
        });
        selectedSkill = res.skill;
        opts.toast("Skill amélioré et validé (Replay A/B OK).", "success");
        await refresh();
      } catch (e) {
        errToast("Amélioration refusée", e);
      }
    });
    bodyEl.querySelector("#btn-skill-rollback")?.addEventListener("click", async () => {
      if (!sk?.slug) return;
      try {
        const res = await apiJson<{ skill: SkillDetail }>(`/api/skills/${encodeURIComponent(sk.slug)}/rollback`, { method: "POST" });
        selectedSkill = res.skill;
        opts.toast("Skill restauré (v-1).", "success");
        await refresh();
      } catch (e) {
        errToast("Rollback impossible", e);
      }
    });
    bodyEl.querySelector("#btn-rt-add")?.addEventListener("click", async () => {
      const trigger = bodyEl.querySelector<HTMLInputElement>("#in-rt-trig")?.value.trim() ?? "";
      const steps = bodyEl.querySelector<HTMLInputElement>("#in-rt-steps")?.value ?? "";
      if (!trigger || !steps) return;
      try {
        await apiJson("/api/routines", { method: "POST", body: JSON.stringify({ trigger, steps }) });
        opts.toast("Routine créée.", "success");
        await refresh();
      } catch (e) {
        errToast("Routine invalide", e);
      }
    });
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-del-rt]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await apiJson(`/api/routines/${encodeURIComponent(btn.dataset.delRt || "")}`, { method: "DELETE" });
        await refresh();
      }),
    );
    bodyEl.querySelector("#btn-rc-add")?.addEventListener("click", async () => {
      const name = bodyEl.querySelector<HTMLInputElement>("#in-rc-name")?.value.trim() ?? "";
      const english_prompt = bodyEl.querySelector<HTMLInputElement>("#in-rc-prompt")?.value.trim() ?? "";
      if (!name || !english_prompt) return;
      try {
        await apiJson("/api/recipes-3d", { method: "POST", body: JSON.stringify({ name, english_prompt }) });
        opts.toast("Recette 3D enregistrée.", "success");
        await refresh();
      } catch (e) {
        errToast("Recette invalide", e);
      }
    });
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-del-rc]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await apiJson(`/api/recipes-3d/${encodeURIComponent(btn.dataset.delRc || "")}`, { method: "DELETE" });
        await refresh();
      }),
    );
  }

  // ------------------------------------------------------- 4. Voix & Mots
  function renderVoice(): void {
    const vocab = lexicon?.vocabulary ?? [];
    const repl = Object.entries(lexicon?.replacements ?? {});
    const recents = lexicon?.recent_transcripts ?? [];
    bodyEl.innerHTML =
      `<div class="evolve-split">` +
      `<div class="evolve-list">` +
      `<div class="block-head"><span>Dernières transcriptions (RAM uniquement)</span></div>` +
      (recents.length
        ? recents
            .map(
              (r) =>
                `<div class="evolve-item"><div class="evolve-item-top"><strong>${esc(r.raw)}</strong>` +
                `<button type="button" class="ghost small" data-fix-raw="${esc(r.raw)}">Corriger</button></div>` +
                `<div class="evolve-item-files">Confiance ${Math.round(r.confidence * 100)}%${r.corrected !== r.raw ? ` · → ${esc(r.corrected)}` : ""}</div></div>`,
            )
            .join("")
        : '<div class="evolve-empty">Parle au micro pour voir les phrases récentes ici.</div>') +
      `</div>` +
      `<div class="evolve-detail">` +
      `<div class="block-head"><span>Vocabulaire Whisper (actif sans redémarrage)</span></div>` +
      `<div class="evolve-form-row"><input type="text" id="in-lex-word" placeholder="Nouveau mot technique ou prénom..." /><button type="button" class="primary small" id="btn-lex-word-add">Ajouter</button></div>` +
      `<div class="evolve-chips">${vocab.map((w) => `<span class="evolve-chip">${esc(w)} <button type="button" data-del-word="${esc(w)}">×</button></span>`).join("")}</div>` +
      `<div class="block-head" style="margin-top:10px;"><span>Corrections automatiques (Entendu → Voulu)</span></div>` +
      `<div class="evolve-form-row"><input type="text" id="in-lex-heard" placeholder="Entendu (ex : trélisse)" /><input type="text" id="in-lex-meant" placeholder="Voulu (ex : TRELLIS)" /><button type="button" class="primary small" id="btn-lex-repl-add">+</button></div>` +
      (repl.length
        ? repl
            .map(
              ([k, v]) =>
                `<div class="evolve-item"><div class="evolve-item-top"><span>« ${esc(k)} » → <strong>« ${esc(v)} »</strong></span>` +
                `<button type="button" class="ghost danger small" data-del-repl="${esc(k)}">✕</button></div></div>`,
            )
            .join("")
        : '<div class="evolve-empty">Aucune règle de correction.</div>') +
      `</div></div>`;

    bodyEl.querySelectorAll<HTMLButtonElement>("[data-fix-raw]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        const heard = btn.dataset.fixRaw || "";
        const meant = prompt(`Correction pour « ${heard} » :`, heard);
        if (!meant || meant.trim().toLowerCase() === heard.trim().toLowerCase()) return;
        try {
          await apiJson("/api/voice/lexicon/replace", { method: "POST", body: JSON.stringify({ heard, meant: meant.trim() }) });
          opts.toast("Correction apprise immédiatement.", "success");
          await refresh();
        } catch (e) {
          errToast("Erreur", e);
        }
      }),
    );
    bodyEl.querySelector("#btn-lex-word-add")?.addEventListener("click", async () => {
      const word = bodyEl.querySelector<HTMLInputElement>("#in-lex-word")?.value.trim() ?? "";
      if (!word) return;
      try {
        await apiJson("/api/voice/lexicon/word", { method: "POST", body: JSON.stringify({ word }) });
        opts.toast(`Mot « ${word} » ajouté.`, "success");
        await refresh();
      } catch (e) {
        errToast("Erreur", e);
      }
    });
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-del-word]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await apiJson("/api/voice/lexicon/word", { method: "DELETE", body: JSON.stringify({ word: btn.dataset.delWord }) });
        await refresh();
      }),
    );
    bodyEl.querySelector("#btn-lex-repl-add")?.addEventListener("click", async () => {
      const heard = bodyEl.querySelector<HTMLInputElement>("#in-lex-heard")?.value.trim() ?? "";
      const meant = bodyEl.querySelector<HTMLInputElement>("#in-lex-meant")?.value.trim() ?? "";
      if (!heard || !meant) return;
      try {
        await apiJson("/api/voice/lexicon/replace", { method: "POST", body: JSON.stringify({ heard, meant }) });
        opts.toast("Alias enregistré.", "success");
        await refresh();
      } catch (e) {
        errToast("Erreur", e);
      }
    });
    bodyEl.querySelectorAll<HTMLButtonElement>("[data-del-repl]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        await apiJson("/api/voice/lexicon/replace", { method: "DELETE", body: JSON.stringify({ heard: btn.dataset.delRepl }) });
        await refresh();
      }),
    );
  }

  // ------------------------------------------------------- 5. Studio Web
  function renderWeb(): void {
    if (selectedWebSlug === undefined && webProjects.length > 0) {
      selectedWebSlug = webProjects[0].slug;
    }
    const cur = selectedWebSlug ? (webProjects.find((p) => p.slug === selectedWebSlug) ?? null) : null;
    const score = cur?.audit?.score ?? 0;
    const warnings = cur?.audit?.warnings ?? [];

    bodyEl.innerHTML =
      `<div class="evolve-toolbar">` +
      `<select id="web-project-select"><option value="">+ Nouveau projet</option>` +
      webProjects.map((p) => `<option value="${esc(p.slug)}"${cur?.slug === p.slug ? " selected" : ""}>${esc(p.name)} (v+${p.versions})</option>`).join("") +
      `</select>` +
      (cur ? `<span class="evolve-badge ${score >= 80 ? "ready" : "failed"}" title="${esc(warnings.join(" | ") || "Audit OK")}">Audit ${score}/100</span>` : "") +
      `<div class="evolve-toolbar-actions">` +
      `<button type="button" class="ghost small${webViewport === "desktop" ? " active" : ""}" id="btn-web-desk">Desktop</button>` +
      `<button type="button" class="ghost small${webViewport === "mobile" ? " active" : ""}" id="btn-web-mob">Mobile</button>` +
      (cur ? `<button type="button" class="ghost danger small" id="btn-web-rollback" ${cur.versions > 0 ? "" : "disabled"}>↩ v-1</button>` : "") +
      (cur ? `<a class="ghost small evolve-link-btn" href="/api/web-studio/${encodeURIComponent(cur.slug)}/export.zip">⬇ ZIP</a>` : "") +
      `</div></div>` +
      `<div class="evolve-form-row">` +
      `<input type="text" id="in-web-prompt" placeholder="Ex : crée un portfolio minimaliste sombre avec grille de projets..." />` +
      `<button type="button" class="primary" id="btn-web-gen" ${busy ? "disabled" : ""}>${busy ? "Génération…" : cur ? "Améliorer ce site" : "Créer le site"}</button>` +
      `</div>` +
      (warnings.length ? `<div class="evolve-note">Audit : ${esc(warnings.join(" · "))}</div>` : "") +
      `<div class="evolve-web-wrap">` +
      (cur
        ? `<iframe class="evolve-web-frame ${webViewport}" sandbox="allow-scripts" src="${esc(cur.preview_url)}?t=${Date.now()}" title="Aperçu Studio Web"></iframe>`
        : '<div class="evolve-empty">Décris un site ou une interface pour lancer le Studio Web sandboxé.</div>') +
      `</div>`;

    bodyEl.querySelector<HTMLSelectElement>("#web-project-select")?.addEventListener("change", (ev) => {
      selectedWebSlug = (ev.target as HTMLSelectElement).value;
      renderWeb();
    });
    bodyEl.querySelector("#btn-web-desk")?.addEventListener("click", () => {
      webViewport = "desktop";
      renderWeb();
    });
    bodyEl.querySelector("#btn-web-mob")?.addEventListener("click", () => {
      webViewport = "mobile";
      renderWeb();
    });
    bodyEl.querySelector("#btn-web-gen")?.addEventListener("click", async () => {
      const promptText = bodyEl.querySelector<HTMLInputElement>("#in-web-prompt")?.value.trim() ?? "";
      if (promptText.length < 4) return opts.toast("Décris le site souhaité (4 caractères min).", "warn");
      busy = true;
      renderWeb();
      try {
        const selVal = bodyEl.querySelector<HTMLSelectElement>("#web-project-select")?.value || undefined;
        const res = await apiJson<{ project: WebProject }>("/api/web-studio/generate", {
          method: "POST",
          body: JSON.stringify({ prompt: promptText, slug: selVal }),
        });
        selectedWebSlug = res.project.slug;
        opts.toast(`Site « ${res.project.name} » prêt (audit ${res.project.audit.score}/100).`, "success");
      } catch (e) {
        errToast("Échec Studio Web", e);
      } finally {
        busy = false;
        await refresh();
      }
    });
    bodyEl.querySelector("#btn-web-rollback")?.addEventListener("click", async () => {
      if (!cur) return;
      try {
        await apiJson(`/api/web-studio/${encodeURIComponent(cur.slug)}/rollback`, { method: "POST" });
        opts.toast("Version précédente restaurée.", "success");
        await refresh();
      } catch (e) {
        errToast("Rollback impossible", e);
      }
    });
  }

  async function refresh(): Promise<void> {
    try {
      const [st, lr, gc, sk, rt, rc, lx, wp] = await Promise.all([
        apiJson<SelfImproveStatus>("/api/self-improve/status"),
        apiJson<LearningSummary>("/api/learning/summary"),
        apiJson<{ cases: GoldenCase[] }>("/api/learning/golden"),
        apiJson<{ skills: SkillSummary[] }>("/api/skills"),
        apiJson<{ routines: RoutineEntry[] }>("/api/routines"),
        apiJson<{ recipes: Recipe3D[] }>("/api/recipes-3d"),
        apiJson<VoiceLexiconState>("/api/voice/lexicon"),
        apiJson<{ projects: WebProject[] }>("/api/web-studio/projects"),
      ]);
      status = st;
      learning = lr;
      goldenCases = gc.cases;
      skills = sk.skills;
      routines = rt.routines;
      recipes = rc.recipes;
      lexicon = lx;
      webProjects = wp.projects;

      if (!selectedProposalId && status.proposals.length > 0) selectedProposalId = status.proposals[0].id;
      if (selectedProposalId && activeTab === "code") {
        selectedProposal = await apiJson<ProposalDetail>(`/api/self-improve/proposals/${encodeURIComponent(selectedProposalId)}`).catch(() => null);
      }
      if (!selectedSkill && skills.length > 0) {
        selectedSkill = await apiJson<SkillDetail>(`/api/skills/${encodeURIComponent(skills[0].slug)}`).catch(() => null);
      } else if (selectedSkill?.slug) {
        const summary = skills.find((s) => s.slug === selectedSkill?.slug);
        if (summary && summary.versions !== selectedSkill.versions) {
          selectedSkill = await apiJson<SkillDetail>(`/api/skills/${encodeURIComponent(selectedSkill.slug)}`).catch(() => selectedSkill);
        }
      }
    } catch (err) {
      errToast("Chargement Évolution impossible", err);
      return;
    }

    if (activeTab === "learning") renderLearning();
    else if (activeTab === "code") renderCode();
    else if (activeTab === "skills") renderSkills();
    else if (activeTab === "voice") renderVoice();
    else renderWeb();
  }

  function init(): void {
    if (initialized) return;
    initialized = true;
    root.innerHTML =
      `<div class="evolve-subtabs" role="tablist">` +
      `<button type="button" class="evolve-subtab active" role="tab" aria-selected="true" data-tab="learning">Apprentissage &amp; Bilan</button>` +
      `<button type="button" class="evolve-subtab" role="tab" aria-selected="false" data-tab="code">Code &amp; Patchs</button>` +
      `<button type="button" class="evolve-subtab" role="tab" aria-selected="false" data-tab="skills">Skills &amp; Routines</button>` +
      `<button type="button" class="evolve-subtab" role="tab" aria-selected="false" data-tab="voice">Voix &amp; Mots</button>` +
      `<button type="button" class="evolve-subtab" role="tab" aria-selected="false" data-tab="web">Studio Web</button>` +
      `</div>` +
      `<div id="evolve-body" class="evolve-body"></div>`;
    bodyEl = root.querySelector<HTMLElement>("#evolve-body")!;
    root.querySelectorAll<HTMLButtonElement>(".evolve-subtab").forEach((btn) => {
      btn.addEventListener("click", () => setActiveTab(btn.dataset.tab as TabId));
    });
  }

  return { init, refresh };
}
