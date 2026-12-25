/**
 * Stanley — Panneaux redimensionnables de la page Scène 3D (P3).
 *
 * - Largeurs gauche/droite persistées dans localStorage, double-clic = défaut.
 * - Réduction en rail accessible (boutons clavier/ARIA).
 * - Splitters role="separator" pilotables au clavier (flèches, Début/Fin).
 * - Mode étroit : panneaux en tiroirs superposés avec fond cliquable.
 * - Barre d'outils secondaire repliable.
 */

export type ScenePanelsController = {
  init: () => void;
  dispose: () => void;
  refresh: () => void;
};

type Side = "left" | "right";

interface PanelState {
  leftWidth: number;
  rightWidth: number;
  leftCollapsed: boolean;
  rightCollapsed: boolean;
  toolbarCollapsed: boolean;
}

const STORAGE_KEY = "stanley.scene3d.panels.v1";
const LIMITS: Record<Side, { min: number; max: number; def: number }> = {
  left: { min: 180, max: 520, def: 260 },
  right: { min: 200, max: 560, def: 300 },
};
const NARROW_QUERY = "(max-width: 1020px)";
const CENTER_MIN = 280;

const DEFAULT_STATE: PanelState = {
  leftWidth: LIMITS.left.def,
  rightWidth: LIMITS.right.def,
  leftCollapsed: false,
  rightCollapsed: false,
  toolbarCollapsed: false,
};

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function loadState(): PanelState {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_STATE };
    const parsed = JSON.parse(raw) as Partial<PanelState>;
    return {
      leftWidth: clamp(Number(parsed.leftWidth) || LIMITS.left.def, LIMITS.left.min, LIMITS.left.max),
      rightWidth: clamp(Number(parsed.rightWidth) || LIMITS.right.def, LIMITS.right.min, LIMITS.right.max),
      leftCollapsed: Boolean(parsed.leftCollapsed),
      rightCollapsed: Boolean(parsed.rightCollapsed),
      toolbarCollapsed: Boolean(parsed.toolbarCollapsed),
    };
  } catch {
    return { ...DEFAULT_STATE };
  }
}

export function createScenePanels(opts: { onChange?: () => void } = {}): ScenePanelsController {
  let initialized = false;
  let disposed = false;
  let state: PanelState = loadState();
  let narrow = false;
  let drawer: Side | null = null;
  let drag: { side: Side; startX: number; startWidth: number } | null = null;
  let ac: AbortController | null = null;
  let mediaQuery: MediaQueryList | null = null;
  let resizeObserver: ResizeObserver | null = null;
  let changeRaf = 0;

  const page = () => document.querySelector<HTMLElement>(".scene3d-page");
  const split = () => document.querySelector<HTMLElement>(".scene3d-split");
  const panel = (side: Side) => document.getElementById(side === "left" ? "scene-left-panel" : "scene-right-panel");
  const splitter = (side: Side) => document.getElementById(side === "left" ? "scene-splitter-left" : "scene-splitter-right");
  const collapseBtn = (side: Side) =>
    document.getElementById(side === "left" ? "btn-scene-left-collapse" : "btn-scene-right-collapse");
  const railBtn = (side: Side) =>
    document.getElementById(side === "left" ? "btn-scene-left-rail" : "btn-scene-right-rail");
  const drawerBtn = (side: Side) =>
    document.getElementById(side === "left" ? "btn-scene-left-toggle" : "btn-scene-right-toggle");
  const secondary = () => document.getElementById("scene-toolbar-secondary");
  const moreBtn = () => document.getElementById("btn-scene-toolbar-more");
  const backdrop = () => document.getElementById("scene-drawer-backdrop");

  function maxFor(side: Side): number {
    const bounds = LIMITS[side];
    const total = split()?.clientWidth || window.innerWidth;
    const otherSide: Side = side === "left" ? "right" : "left";
    const otherWidth = otherSide === "left"
      ? (state.leftCollapsed ? 38 : state.leftWidth)
      : (state.rightCollapsed ? 38 : state.rightWidth);
    const available = total - otherWidth - CENTER_MIN - 48;
    return Math.max(bounds.min, Math.min(bounds.max, available));
  }

  function clampState(): void {
    const maxLeft = maxFor("left");
    const maxRight = maxFor("right");
    state.leftWidth = clamp(state.leftWidth, LIMITS.left.min, maxLeft);
    state.rightWidth = clamp(state.rightWidth, LIMITS.right.min, maxRight);
  }

  function notifyChange(): void {
    if (changeRaf) cancelAnimationFrame(changeRaf);
    changeRaf = requestAnimationFrame(() => {
      changeRaf = 0;
      if (!disposed) opts.onChange?.();
    });
  }

  function persist(): void {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      /* stockage indisponible : largeurs gardées en mémoire */
    }
  }

  function isNarrow(): boolean {
    return Boolean(mediaQuery?.matches);
  }

  function applyWidths(): void {
    const root = page();
    if (!root) return;
    root.style.setProperty("--scene-left-w", `${state.leftWidth}px`);
    root.style.setProperty("--scene-right-w", `${state.rightWidth}px`);
  }

  function applyCollapse(): void {
    for (const side of ["left", "right"] as const) {
      const collapsed = side === "left" ? state.leftCollapsed : state.rightCollapsed;
      const p = panel(side);
      if (p) p.classList.toggle("is-collapsed", collapsed);
      const c = collapseBtn(side);
      if (c) {
        c.setAttribute("aria-expanded", String(!collapsed));
        c.title = collapsed ? "Déplier le panneau" : "Réduire en rail";
      }
      const r = railBtn(side);
      if (r) {
        r.setAttribute("aria-expanded", "false");
        r.title = side === "left" ? "Déplier la hiérarchie" : "Déplier les propriétés";
      }
      const s = splitter(side);
      if (s) {
        const disabled = collapsed || narrow;
        s.classList.toggle("is-disabled", disabled);
        s.setAttribute("aria-hidden", String(disabled));
        s.tabIndex = disabled ? -1 : 0;
      }
    }
    const root = page();
    root?.classList.toggle("left-collapsed", state.leftCollapsed);
    root?.classList.toggle("right-collapsed", state.rightCollapsed);
  }

  function applySplitterAria(): void {
    for (const side of ["left", "right"] as const) {
      const s = splitter(side);
      if (!s) continue;
      const value = side === "left" ? state.leftWidth : state.rightWidth;
      s.setAttribute("aria-valuemin", String(LIMITS[side].min));
      s.setAttribute("aria-valuemax", String(Math.round(maxFor(side))));
      s.setAttribute("aria-valuenow", String(Math.round(value)));
      s.setAttribute("aria-valuetext", `${Math.round(value)} pixels`);
    }
  }

  function applyDrawers(): void {
    if (!narrow) drawer = null;
    for (const side of ["left", "right"] as const) {
      const p = panel(side);
      const open = narrow && drawer === side;
      if (p) {
        p.classList.toggle("drawer-open", open);
        p.setAttribute("aria-hidden", String(narrow && !open));
      }
      const toggle = drawerBtn(side);
      if (toggle) {
        toggle.setAttribute("aria-expanded", String(open));
        toggle.textContent = side === "left" ? "☰ Hiérarchie" : "Propriétés ☰";
      }
    }
    const bd = backdrop();
    if (bd) bd.hidden = !(narrow && drawer !== null);
    page()?.classList.toggle("drawer-active", narrow && drawer !== null);
  }

  function applyToolbar(): void {
    const sec = secondary();
    if (sec) sec.classList.toggle("collapsed", state.toolbarCollapsed);
    const more = moreBtn();
    if (more) {
      more.setAttribute("aria-expanded", String(!state.toolbarCollapsed));
      more.textContent = state.toolbarCollapsed ? "⋯ Actions" : "⋯ Masquer";
      more.title = state.toolbarCollapsed ? "Afficher les actions secondaires" : "Masquer les actions secondaires";
    }
  }

  function applyAll(): void {
    applyWidths();
    applyCollapse();
    applyToolbar();
    applyDrawers();
    applySplitterAria();
  }

  function closeDrawer(): void {
    if (!drawer) return;
    drawer = null;
    applyDrawers();
  }

  function openDrawer(side: Side): void {
    if (!narrow) return;
    drawer = drawer === side ? null : side;
    applyDrawers();
  }

  function toggleCollapse(side: Side): void {
    if (narrow) return;
    if (side === "left") state.leftCollapsed = !state.leftCollapsed;
    else state.rightCollapsed = !state.rightCollapsed;
    applyWidths();
    applyCollapse();
    applySplitterAria();
    persist();
    notifyChange();
  }

  function resetWidth(side: Side): void {
    if (side === "left") state.leftWidth = LIMITS.left.def;
    else state.rightWidth = LIMITS.right.def;
    clampState();
    applyWidths();
    applySplitterAria();
    persist();
    notifyChange();
  }

  function setWidthFromKeyboard(side: Side, absolute?: number, delta = 0): void {
    if (narrow || drag) return;
    const base = side === "left" ? state.leftWidth : state.rightWidth;
    const next = absolute !== undefined ? absolute : base + delta;
    const bounded = clamp(next, LIMITS[side].min, maxFor(side));
    if (side === "left") state.leftWidth = bounded;
    else state.rightWidth = bounded;
    applyWidths();
    applySplitterAria();
    persist();
    notifyChange();
  }

  function onKeyDownSplitter(side: Side, ev: KeyboardEvent): void {
    const step = ev.shiftKey ? 30 : 10;
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      toggleCollapse(side);
      return;
    }
    let handled = true;
    // Pour le panneau droit, déplacer le séparateur vers la gauche l'agrandit.
    const growKey = side === "left" ? "ArrowRight" : "ArrowLeft";
    const shrinkKey = side === "left" ? "ArrowLeft" : "ArrowRight";
    if (ev.key === growKey) setWidthFromKeyboard(side, undefined, step);
    else if (ev.key === shrinkKey) setWidthFromKeyboard(side, undefined, -step);
    else if (ev.key === "Home") setWidthFromKeyboard(side, LIMITS[side].min);
    else if (ev.key === "End") setWidthFromKeyboard(side, maxFor(side));
    else handled = false;
    if (handled) ev.preventDefault();
  }

  function bind(): void {
    if (!ac) ac = new AbortController();
    const signal = ac.signal;

    for (const side of ["left", "right"] as const) {
      collapseBtn(side)?.addEventListener("click", () => toggleCollapse(side), { signal });
      railBtn(side)?.addEventListener("click", () => toggleCollapse(side), { signal });
      drawerBtn(side)?.addEventListener("click", () => openDrawer(side), { signal });

      const s = splitter(side);
      if (!s) continue;
      s.addEventListener("pointerdown", (ev) => {
        if (narrow || ev.button !== 0) return;
        const collapsed = side === "left" ? state.leftCollapsed : state.rightCollapsed;
        if (collapsed) return;
        ev.preventDefault();
        drag = {
          side,
          startX: ev.clientX,
          startWidth: side === "left" ? state.leftWidth : state.rightWidth,
        };
        s.setPointerCapture?.(ev.pointerId);
        s.classList.add("dragging");
        page()?.classList.add("is-resizing");
      }, { signal });
      s.addEventListener("pointermove", (ev) => {
        if (!drag || drag.side !== side) return;
        const delta = ev.clientX - drag.startX;
        const raw = side === "left" ? drag.startWidth + delta : drag.startWidth - delta;
        const next = clamp(raw, LIMITS[side].min, maxFor(side));
        if (side === "left") state.leftWidth = next;
        else state.rightWidth = next;
        applyWidths();
        applySplitterAria();
      }, { signal });
      const endDrag = (ev: PointerEvent) => {
        if (!drag || drag.side !== side) return;
        try { s.releasePointerCapture?.(ev.pointerId); } catch { /* ignoré */ }
        drag = null;
        s.classList.remove("dragging");
        page()?.classList.remove("is-resizing");
        persist();
        notifyChange();
      };
      s.addEventListener("pointerup", endDrag, { signal });
      s.addEventListener("pointercancel", endDrag, { signal });
      s.addEventListener("dblclick", (ev) => {
        ev.preventDefault();
        resetWidth(side);
      }, { signal });
      s.addEventListener("keydown", (ev) => onKeyDownSplitter(side, ev), { signal });
    }

    moreBtn()?.addEventListener("click", () => {
      state.toolbarCollapsed = !state.toolbarCollapsed;
      applyToolbar();
      persist();
      notifyChange();
    }, { signal });

    backdrop()?.addEventListener("click", () => closeDrawer(), { signal });

    // En mode tiroir, sélectionner un objet referme le tiroir pour libérer la vue 3D.
    panel("left")?.addEventListener("click", (ev) => {
      if (!narrow || !drawer) return;
      const target = ev.target as HTMLElement | null;
      if (target?.closest(".hier-item")) closeDrawer();
    }, { signal });

    // Échap ferme d'abord un tiroir ouvert, avant de quitter la page.
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && narrow && drawer) {
        ev.preventDefault();
        ev.stopPropagation();
        closeDrawer();
      }
    }, { capture: true, signal });

    window.addEventListener("resize", () => refresh(), { signal });
  }

  function refresh(): void {
    if (disposed) return;
    narrow = isNarrow();
    clampState();
    applyAll();
  }

  function onMediaChange(): void {
    const wasNarrow = narrow;
    narrow = isNarrow();
    if (wasNarrow !== narrow) drawer = null;
    clampState();
    applyAll();
    notifyChange();
  }

  function init(): void {
    if (initialized) return;
    initialized = true;
    mediaQuery = window.matchMedia ? window.matchMedia(NARROW_QUERY) : null;
    narrow = isNarrow();
    mediaQuery?.addEventListener?.("change", onMediaChange);
    bind();
    if (typeof ResizeObserver !== "undefined") {
      const observed = page();
      if (observed) {
        resizeObserver = new ResizeObserver(() => {
          if (drag) return;
          const beforeLeft = state.leftWidth;
          const beforeRight = state.rightWidth;
          clampState();
          if (beforeLeft !== state.leftWidth || beforeRight !== state.rightWidth) {
            applyWidths();
            applySplitterAria();
          } else {
            applySplitterAria();
          }
        });
        resizeObserver.observe(observed);
      }
    }
    refresh();
  }

  function dispose(): void {
    disposed = true;
    initialized = false;
    ac?.abort();
    ac = null;
    mediaQuery?.removeEventListener?.("change", onMediaChange);
    mediaQuery = null;
    resizeObserver?.disconnect();
    resizeObserver = null;
    if (changeRaf) cancelAnimationFrame(changeRaf);
    changeRaf = 0;
  }

  return { init, dispose, refresh };
}
