/**
 * Stanley — Hologramme Canvas2D original (sans dépendance).
 *
 * Affiche un noyau lumineux animé sur la page Assistant et un petit HUD dans
 * la barre supérieure. L'onde vocale et la « bouche » réagissent à l'enveloppe
 * réelle du TTS (événement WebSocket voice_level) et au niveau micro.
 * Respecte prefers-reduced-motion, l'onglet caché et l'option d'apparence.
 */

export type HologramController = {
  init: () => void;
  dispose: () => void;
  setState: (state: string) => void;
  setPaused: (paused: boolean) => void;
  setLevel: (level: number) => void;
  setMicLevel: (level: number) => void;
  setSubtitle: (text: string) => void;
  setEnabled: (enabled: boolean) => void;
  setTheme: (theme: string) => void;
};

type Palette = { rgb: [number, number, number]; label: string };

const PALETTES: Record<string, Palette> = {
  off: { rgb: [119, 147, 161], label: "hors ligne" },
  idle: { rgb: [100, 193, 221], label: "veille" },
  listening: { rgb: [116, 210, 235], label: "écoute" },
  transcribing: { rgb: [93, 179, 207], label: "transcription" },
  thinking: { rgb: [93, 179, 207], label: "réflexion" },
  speaking: { rgb: [157, 229, 246], label: "parole" },
  error: { rgb: [255, 109, 122], label: "erreur" },
};

type Target = {
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  wrap: HTMLElement | null;
  cssW: number;
  cssH: number;
  dpr: number;
};

const clamp = (value: number, min: number, max: number): number => Math.max(min, Math.min(max, value));
const lerp = (current: number, target: number, factor: number): number => current + (target - current) * factor;

export function createHologram(opts: { isAssistantPage: () => boolean }): HologramController {
  let mainTarget: Target | null = null;
  let hudTarget: Target | null = null;
  let initialized = false;
  let enabled = true;
  let state = "off";
  let paused = false;
  let targetVoice = 0;
  let targetMic = 0;
  let voiceLevel = 0;
  let micLevel = 0;
  let t = 0;
  let raf = 0;
  let lastTs = 0;
  let dirty = true;
  let reducedMotion = false;
  let mediaQuery: MediaQueryList | null = null;
  let resizeObserver: ResizeObserver | null = null;
  let showMainNow: boolean | null = null;
  let bpsrTheme = false;

  const hudStateEl = () => document.getElementById("holo-hud-state");
  const mainStateEl = () => document.getElementById("assistant-holo-state");
  const subtitleEl = () => document.getElementById("assistant-holo-subtitle");

  function palette(): Palette {
    if (bpsrTheme && state === "idle") return { rgb: [131, 185, 232], label: "veille" };
    return PALETTES[state] ?? PALETTES.idle;
  }

  function displayLabel(): string {
    const base = palette().label;
    return paused ? `${base} · pause` : base;
  }

  function updateLabels(): void {
    const label = displayLabel();
    const hs = hudStateEl();
    if (hs) hs.textContent = label;
    const ms = mainStateEl();
    if (ms) ms.textContent = label;
    const stage = document.getElementById("stage");
    stage?.classList.toggle("voice-speaking", state === "speaking" && !paused);
    stage?.classList.toggle("voice-listening", state === "listening" && !paused);
    const hud = document.getElementById("holo-hud");
    if (hud) {
      hud.classList.toggle("is-speaking", state === "speaking" && !paused);
      hud.classList.toggle("is-listening", state === "listening" && !paused);
      hud.classList.toggle("is-paused", paused);
      hud.dataset.state = state;
    }
  }

  function measure(target: Target): boolean {
    const cssW = Math.round(target.canvas.clientWidth || target.wrap?.clientWidth || 0);
    const cssH = Math.round(target.canvas.clientHeight || target.wrap?.clientHeight || 0);
    if (cssW <= 0 || cssH <= 0) return false;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    target.cssW = cssW;
    target.cssH = cssH;
    target.dpr = dpr;
    const width = Math.max(1, Math.round(cssW * dpr));
    const height = Math.max(1, Math.round(cssH * dpr));
    if (target.canvas.width !== width || target.canvas.height !== height) {
      target.canvas.width = width;
      target.canvas.height = height;
    }
    target.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return true;
  }

  function clear(target: Target): void {
    const { ctx, canvas } = target;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.restore();
    ctx.setTransform(target.dpr, 0, 0, target.dpr, 0, 0);
  }

  function rgba(rgb: [number, number, number], alpha: number): string {
    return `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${clamp(alpha, 0, 1).toFixed(3)})`;
  }

  function energyFor(stateName: string): number {
    if (paused) return 0.08;
    switch (stateName) {
      case "speaking":
        return Math.max(0.16, voiceLevel);
      case "listening":
        return Math.max(0.1, clamp(micLevel * 2.4, 0, 1));
      case "thinking":
      case "transcribing":
        return 0.34;
      case "error":
        return 0.28;
      case "idle":
        return 0.11;
      default:
        return 0.04;
    }
  }

  function drawCore(target: Target, detailed: boolean): void {
    if (!measure(target)) return;
    clear(target);
    const { ctx, cssW: w, cssH: h } = target;
    const cx = w / 2;
    const cy = h / 2;
    const R = Math.min(w, h) * 0.5;
    const pal = palette();
    const [r, g, b] = pal.rgb;
    const energy = energyFor(state);
    const animated = !reducedMotion;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.globalCompositeOperation = "lighter";

    // Halo ambiant
    const halo = ctx.createRadialGradient(0, 0, R * 0.06, 0, 0, R);
    halo.addColorStop(0, rgba(pal.rgb, 0.2 + energy * 0.14));
    halo.addColorStop(0.55, rgba(pal.rgb, 0.06 + energy * 0.05));
    halo.addColorStop(1, rgba(pal.rgb, 0));
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(0, 0, R, 0, Math.PI * 2);
    ctx.fill();

    // Anneau extérieur pointillé
    ctx.save();
    ctx.rotate(t * 0.14);
    ctx.strokeStyle = rgba(pal.rgb, 0.34 + energy * 0.18);
    ctx.lineWidth = detailed ? 1.2 : 1;
    ctx.setLineDash(detailed ? [2, 9] : [1.5, 5]);
    ctx.beginPath();
    ctx.arc(0, 0, R * 0.86, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // Segments orbitaux contra-rotatifs
    const arcs = detailed ? 4 : 2;
    for (let i = 0; i < arcs; i++) {
      const radius = R * (0.64 + i * 0.075);
      const direction = i % 2 === 0 ? 1 : -1;
      const rotation = t * direction * (0.22 + i * 0.08) + i * 0.9;
      const span = Math.PI * (0.28 + (i % 3) * 0.12);
      ctx.save();
      ctx.rotate(rotation);
      ctx.strokeStyle = rgba(pal.rgb, 0.48 - i * 0.07 + energy * 0.16);
      ctx.lineWidth = detailed ? (i === 0 ? 2.6 : 1.4) : 1.4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(0, 0, radius, 0, span);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(0, 0, radius, Math.PI, Math.PI + span * 0.7);
      ctx.stroke();
      ctx.restore();
    }

    // Orbites elliptiques et particules déterministes (pas de tirage aléatoire)
    if (detailed) {
      for (const [tilt, alpha] of [
        [0.52, 0.14],
        [-0.7, 0.1],
      ] as Array<[number, number]>) {
        ctx.save();
        ctx.rotate(tilt);
        ctx.strokeStyle = rgba(pal.rgb, alpha + energy * 0.08);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.ellipse(0, 0, R * 0.9, R * 0.32, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
      const particles = 42;
      for (let p = 0; p < particles; p++) {
        const seed = (p * 137.508) % 360;
        const angle = (seed * Math.PI) / 180 + t * (0.28 + (p % 5) * 0.09);
        const orbit = R * (0.36 + ((p * 7) % 11) / 22);
        const tilt = 0.52;
        const px = Math.cos(angle) * orbit;
        const py = Math.sin(angle) * orbit * Math.sin(tilt);
        const depth = 0.55 + 0.45 * Math.sin(angle + p);
        const size = 1 + (p % 3) * 0.6;
        ctx.fillStyle = rgba(pal.rgb, (0.22 + depth * 0.55) * (0.65 + energy * 0.35));
        ctx.beginPath();
        ctx.arc(px, py, size, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Noyau lumineux
    const coreR = R * (0.3 + energy * 0.055);
    const core = ctx.createRadialGradient(-coreR * 0.25, -coreR * 0.3, coreR * 0.08, 0, 0, coreR);
    core.addColorStop(0, rgba(pal.rgb, 0.78 + energy * 0.14));
    core.addColorStop(0.45, rgba(pal.rgb, 0.24 + energy * 0.18));
    core.addColorStop(1, rgba(pal.rgb, 0));
    ctx.fillStyle = core;
    ctx.beginPath();
    ctx.arc(0, 0, coreR, 0, Math.PI * 2);
    ctx.fill();

    // Anneau du noyau (marqueur d'état)
    ctx.strokeStyle = rgba(pal.rgb, 0.72 + energy * 0.22);
    ctx.lineWidth = detailed ? 1.6 : 1.2;
    ctx.beginPath();
    ctx.arc(0, 0, R * 0.42, 0, Math.PI * 2);
    ctx.stroke();

    // « Bouche » : barres audio réelles, réagissant à l'enveloppe TTS / micro
    const bars = detailed ? 15 : 5;
    const mouthWidth = R * (detailed ? 0.6 : 0.5);
    const mouthY = R * 0.13;
    const speaking = state === "speaking";
    const listening = state === "listening";
    const active = (speaking || listening) && !paused ? 1 : 0.32;
    const maxHeight = R * (detailed ? 0.32 : 0.26) * active;
    ctx.strokeStyle = rgba(pal.rgb, 0.86);
    ctx.lineWidth = detailed ? Math.max(2, R * 0.022) : 1.7;
    ctx.lineCap = "round";
    const bob = animated ? Math.sin(t * 5.2) * 0.18 : 0;
    for (let i = 0; i < bars; i++) {
      const u = i / (bars - 1) - 0.5;
      const window = Math.pow(Math.cos(u * Math.PI), 1.4);
      const wave = 0.45 + 0.55 * Math.abs(Math.sin(i * 1.83 + t * 7.4 + bob));
      const height = Math.max(1.5, maxHeight * window * wave * (speaking ? 0.85 + voiceLevel * 0.65 : 0.75 + energy * 0.5));
      const x = u * mouthWidth;
      ctx.beginPath();
      ctx.moveTo(x, mouthY - height / 2);
      ctx.lineTo(x, mouthY + height / 2);
      ctx.stroke();
    }

    // Petit point central de veille
    if (!speaking && !listening) {
      ctx.fillStyle = rgba(pal.rgb, 0.85);
      ctx.beginPath();
      ctx.arc(0, R * 0.13, Math.max(1.6, R * 0.018), 0, Math.PI * 2);
      ctx.fill();
    }

    if (detailed) {
      // Ligne de balayage douce
      const sweep = animated ? (Math.sin(t * 0.7) * 0.5 + 0.5) * R * 0.78 : R * 0.2;
      const line = ctx.createLinearGradient(-R * 0.5, 0, R * 0.5, 0);
      line.addColorStop(0, rgba(pal.rgb, 0));
      line.addColorStop(0.5, rgba(pal.rgb, 0.22 + energy * 0.12));
      line.addColorStop(1, rgba(pal.rgb, 0));
      ctx.strokeStyle = line;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(-R * 0.52, sweep);
      ctx.lineTo(R * 0.52, sweep);
      ctx.stroke();
    }

    ctx.restore();
  }

  function drawVisible(): void {
    const onAssistant = opts.isAssistantPage();
    if (showMainNow !== onAssistant) {
      showMainNow = onAssistant;
      mainTarget?.wrap?.classList.toggle("holo-visible", onAssistant);
      hudTarget?.wrap?.classList.toggle("holo-visible", !onAssistant);
    }
    if (onAssistant) {
      if (mainTarget) drawCore(mainTarget, true);
    } else if (hudTarget) {
      drawCore(hudTarget, false);
    }
  }

  function step(dt: number): void {
    const activeVoiceTarget = state === "speaking" && !paused ? clamp(targetVoice, 0, 1) : 0;
    const activeMicTarget = state === "listening" && !paused ? clamp(targetMic, 0, 1) : 0;
    voiceLevel = lerp(voiceLevel, activeVoiceTarget, activeVoiceTarget > voiceLevel ? 0.5 : 0.12);
    if (voiceLevel < 0.004) voiceLevel = 0;
    micLevel = lerp(micLevel, activeMicTarget, activeMicTarget > micLevel ? 0.45 : 0.1);
    if (micLevel < 0.004) micLevel = 0;
    if (!reducedMotion) {
      const speed = 0.35 + energyFor(state) * 1.1;
      t += dt * speed;
    }
  }

  function frame(now: number): void {
    raf = requestAnimationFrame(frame);
    if (!initialized) return;
    const dt = lastTs ? Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000)) : 0.016;
    lastTs = now;
    if (!enabled) return;
    if (document.hidden) return;
    if (showMainNow !== opts.isAssistantPage()) dirty = true;
    if (reducedMotion) {
      if (dirty) {
        step(0.016);
        drawVisible();
        dirty = false;
      }
      return;
    }
    step(dt);
    drawVisible();
  }

  function refreshMotionPreference(): void {
    reducedMotion = Boolean(mediaQuery?.matches);
    dirty = true;
  }

  function init(): void {
    if (initialized) return;
    const mainCanvas = document.getElementById("assistant-holo-canvas") as HTMLCanvasElement | null;
    const hudCanvas = document.getElementById("holo-hud-canvas") as HTMLCanvasElement | null;
    const mainCtx = mainCanvas?.getContext("2d") ?? null;
    const hudCtx = hudCanvas?.getContext("2d") ?? null;
    if (mainCanvas && mainCtx) {
      mainTarget = {
        canvas: mainCanvas,
        ctx: mainCtx,
        wrap: document.getElementById("assistant-holo"),
        cssW: 0,
        cssH: 0,
        dpr: 1,
      };
    }
    if (hudCanvas && hudCtx) {
      hudTarget = {
        canvas: hudCanvas,
        ctx: hudCtx,
        wrap: document.getElementById("holo-hud"),
        cssW: 0,
        cssH: 0,
        dpr: 1,
      };
    }
    mediaQuery = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
    refreshMotionPreference();
    mediaQuery?.addEventListener?.("change", refreshMotionPreference);
    if (typeof ResizeObserver !== "undefined") {
      resizeObserver = new ResizeObserver(() => {
        dirty = true;
      });
      if (mainTarget?.wrap) resizeObserver.observe(mainTarget.wrap);
      if (hudTarget?.wrap) resizeObserver.observe(hudTarget.wrap);
    }
    window.addEventListener("resize", onWindowResize);
    document.addEventListener("visibilitychange", onVisibility);
    initialized = true;
    updateLabels();
    applyVisibility();
    raf = requestAnimationFrame(frame);
  }

  function onWindowResize(): void {
    dirty = true;
  }

  function onVisibility(): void {
    dirty = true;
    lastTs = 0;
  }

  function applyVisibility(): void {
    showMainNow = null;
    if (!enabled) {
      mainTarget?.wrap?.classList.remove("holo-visible");
      hudTarget?.wrap?.classList.remove("holo-visible");
      return;
    }
    drawVisible();
  }

  function dispose(): void {
    initialized = false;
    cancelAnimationFrame(raf);
    mediaQuery?.removeEventListener?.("change", refreshMotionPreference);
    resizeObserver?.disconnect();
    resizeObserver = null;
    window.removeEventListener("resize", onWindowResize);
    document.removeEventListener("visibilitychange", onVisibility);
  }

  return {
    init,
    dispose,
    setState(value: string) {
      const next = value in PALETTES ? value : "idle";
      if (next === state) return;
      state = next;
      if (state !== "speaking") targetVoice = 0;
      if (state !== "listening") targetMic = 0;
      dirty = true;
      updateLabels();
    },
    setPaused(value: boolean) {
      const next = Boolean(value);
      if (next === paused) return;
      paused = next;
      dirty = true;
      updateLabels();
    },
    setLevel(level: number) {
      const value = Number(level);
      targetVoice = Number.isFinite(value) ? clamp(value, 0, 1) : 0;
      if (reducedMotion) dirty = true;
    },
    setMicLevel(level: number) {
      const value = Number(level);
      targetMic = Number.isFinite(value) ? clamp(value, 0, 1) : 0;
      if (reducedMotion) dirty = true;
    },
    setSubtitle(text: string) {
      const el = subtitleEl();
      if (!el) return;
      el.textContent = text || "";
      el.classList.toggle("has-subtitle", Boolean(text));
    },
    setEnabled(value: boolean) {
      const next = Boolean(value);
      if (next === enabled) return;
      enabled = next;
      dirty = true;
      applyVisibility();
    },
    setTheme(theme: string) {
      bpsrTheme = theme === "bpsr";
      dirty = true;
    },
  };
}
