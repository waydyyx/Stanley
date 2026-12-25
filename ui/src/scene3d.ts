/* eslint-disable */
/**
 * Stanley — Éditeur de scène 3D (Three.js r188, natif, pas de React/R3F).
 *
 * Trois modes partageant le même magasin d'objets/IDs/transformes/materials :
 *  - LAB        : éditeur 3D classique (viewport, grille, hiérarchie, propriétés).
 *  - AR CAM     : flux webcam en arrière-plan + objets 3D superposés, ancrage ArUco.
 *  - AR SCREEN  : espace de travail spatial avec panneau caméra intégré.
 *
 * Honnêteté technique : pas de vraie profondeur monoculaire, ancrage ArUco
 * approximatif (solvePnP), badge "ancrage incertain" quand le repère est perdu.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { OBJLoader } from "three/examples/jsm/loaders/OBJLoader.js";
import { GLTFExporter } from "three/examples/jsm/exporters/GLTFExporter.js";

const PRIMITIVE_SIZES: Record<string, [number, number, number]> = {
  box: [1, 1, 1],
  sphere: [1, 1, 1],
  cylinder: [1, 1, 1],
  cone: [1, 1, 1],
  plane: [1, 0.05, 1],
  torus: [1, 0.3, 1],
};

const TREE_STORAGE_KEY = "stanley.scene3d.tree.v1";
const SHAPE_ICONS: Record<string, string> = {
  group: "▣",
  box: "■",
  sphere: "●",
  cylinder: "▮",
  cone: "▲",
  plane: "▬",
  torus: "◎",
  imported: "⬡",
};

function shapeIcon(kind: string): string {
  return SHAPE_ICONS[kind] ?? "◇";
}

function escapeHtml(value: unknown): string {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch] as string
  ));
}

interface Scene3DObject {
  id: number;
  name: string;
  kind: string;
  parent_id: number | null;
  position: [number, number, number];
  rotation: [number, number, number];
  scale: [number, number, number];
  size: [number, number, number];
  material: {
    color: string; metalness: number; roughness: number; opacity: number;
    emissive: string; emissive_intensity: number;
  };
  model_url?: string;
  template?: string;
  note?: string;
  created_at?: string;
  updated_at?: string;
}

interface Scene3DState {
  mode: string;
  objects: Scene3DObject[];
  selected_id: number | null;
  revision: number;
  scene: string;
}

export interface Scene3DApi {
  getState: () => Promise<Scene3DState>;
  post: (path: string, body?: any) => Promise<any>;
  patch: (path: string, body?: any) => Promise<any>;
  del: (path: string) => Promise<any>;
  postAnchor?: () => Promise<any>;
}

export interface Scene3DInstance {
  init: () => void;
  dispose: () => void;
  handleHands: (hands: any[]) => void;
  setMode: (mode: string) => Promise<void>;
  updateState: (state: Scene3DState) => void;
  selectObject: (id: number | null) => void;
  resize: () => void;
  handlePointer: (nx: number, ny: number, isPinch: boolean) => void;
  setApi: (api: Scene3DApi) => void;
  getSelectedId: () => number | null;
}

const RAD = Math.PI / 180;

function hex(color: string | undefined): number {
  if (!color) return 0x3fe3ff;
  const c = String(color).replace("#", "");
  if (!/^[0-9a-fA-F]{6}$/.test(c)) return 0x3fe3ff;
  return parseInt(c, 16);
}

function vec3(v: any, def = [0, 0, 0]): [number, number, number] {
  if (!Array.isArray(v) || v.length !== 3) return def as [number, number, number];
  return [Number(v[0]) || 0, Number(v[1]) || 0, Number(v[2]) || 0] as [number, number, number];
}

function matFrom(obj: Scene3DObject): THREE.Material {
  const m = obj.material;
  const mat = new THREE.MeshStandardMaterial({
    color: hex(m.color),
    metalness: m.metalness ?? 0,
    roughness: m.roughness ?? 0.7,
    transparent: (m.opacity ?? 1) < 1,
    opacity: m.opacity ?? 1,
    emissive: hex(m.emissive),
    emissiveIntensity: m.emissive_intensity ?? 0,
  });
  mat.userData = { color: m.color, metalness: m.metalness, roughness: m.roughness, opacity: m.opacity, emissive: m.emissive, emissive_intensity: m.emissive_intensity };
  return mat;
}

function buildMesh(obj: Scene3DObject): THREE.Mesh | null {
  const [lx, ly, lz] = vec3(obj.size, [1, 1, 1]);
  const kind = obj.kind;
  let geo: THREE.BufferGeometry | null = null;
  if (kind === "box") geo = new THREE.BoxGeometry(lx, ly, lz);
  else if (kind === "sphere") geo = new THREE.SphereGeometry(Math.max(lx, ly, lz) / 2, 32, 32);
  else if (kind === "cylinder") geo = new THREE.CylinderGeometry(lx / 2, lx / 2, ly, 32);
  else if (kind === "cone" && obj.name?.includes("toit")) {
    // Toit : pyramide à 4 pans, taille [largeur, hauteur, profondeur]
    geo = new THREE.ConeGeometry(Math.SQRT1_2, ly, 4);
    geo.rotateY(Math.PI / 4);
    geo.scale(lx, 1, lz);
  }
  else if (kind === "cone") geo = new THREE.ConeGeometry(Math.max(lx, lz) / 2, ly, 32);
  else if (kind === "plane") geo = new THREE.PlaneGeometry(lx, lz);
  else if (kind === "torus") geo = new THREE.TorusGeometry(Math.max(lx, ly) / 2, Math.max(lx, ly) * 0.3, 16, 32);
  else if (kind === "group") {
    const g = new THREE.Group();
    g.name = obj.name;
    g.userData = { id: obj.id, kind: "group", serverId: obj.id };
    g.position.set(...vec3(obj.position));
    g.rotation.set(obj.rotation[0] * RAD, obj.rotation[1] * RAD, obj.rotation[2] * RAD);
    g.scale.set(...vec3(obj.scale, [1, 1, 1]));
    return g as unknown as THREE.Mesh;
  } else {
    geo = new THREE.BoxGeometry(lx, ly, lz);
  }
  if (!geo) return null;
  const mat = matFrom(obj);
  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = obj.name;
  mesh.userData = { id: obj.id, kind, serverId: obj.id, material: mFromObj(obj.material) };
  mesh.position.set(...vec3(obj.position));
  mesh.rotation.set(obj.rotation[0] * RAD, obj.rotation[1] * RAD, obj.rotation[2] * RAD);
  mesh.scale.set(...vec3(obj.scale, [1, 1, 1]));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function mFromObj(m: any) {
  return { color: m.color, metalness: m.metalness, roughness: m.roughness, opacity: m.opacity, emissive: m.emissive, emissive_intensity: m.emissive_intensity };
}

export function createScene3D(
  viewportEl: HTMLElement,
  opts: { onSelect?: (id: number | null) => void; onObjectAdded?: () => void; api?: Scene3DApi },
): Scene3DInstance {
  let disposed = false;
  let camImg: HTMLImageElement | null = null;
  let viewportObserver: ResizeObserver | null = null;
  let api: Scene3DApi | null = opts.api ?? null;
  let currentMode = "lab";
  let lastState: Scene3DState | null = null;
  let contextTargetId: number | null = null;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x02050a);
  scene.fog = new THREE.FogExp2(0x02050a, 0.04);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 2000);
  camera.position.set(3, 2, 4);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, premultipliedAlpha: false, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio ?? 1, 2));
  renderer.setSize(viewportEl.clientWidth || 400, viewportEl.clientHeight || 300);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  viewportEl.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.screenSpacePanning = false;
  controls.minDistance = 0.5;
  controls.maxDistance = 100;

  const transformControls = new TransformControls(camera, renderer.domElement);
  transformControls.setSize(0.5);
  transformControls.space = "world";

  // Lumière + environnement
  const ambient = new THREE.AmbientLight(0xffffff, 0.4);
  scene.add(ambient);
  const dir = new THREE.DirectionalLight(0xffffff, 0.9);
  dir.position.set(3, 6, 3);
  dir.castShadow = true;
  dir.shadow.camera.left = -6; dir.shadow.camera.right = 6;
  dir.shadow.camera.top = 6; dir.shadow.camera.bottom = -6;
  scene.add(dir);

  // Grille + repères (LAB uniquement)
  const grid = new THREE.GridHelper(40, 40, 0x3fe3ff, 0x112233);
  grid.material.depthWrite = false;
  const axes = new THREE.AxesHelper(1.5);
  scene.add(grid, axes);

  // Fond vidéo AR CAM (texture vidéo via MJPEG)
  let videoEl: HTMLVideoElement | null = null;
  let videoTexture: THREE.Texture | null = null;
  let videoMesh: THREE.Mesh | null = null;
  let arCamera: THREE.PerspectiveCamera | null = null;

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const objectsMap = new Map<number, THREE.Object3D>();
  let selectedId: number | null = null;
  let root = scene;
  let anchorObject: THREE.Object3D | null = null;
  let anchorStatus = "searching"; // anchored | uncertain | lost | searching

  // ---------- Arborescence P4 ----------
  let collapsedTreeIds = new Set<number>();
  let treeSceneKey = "";
  let focusedTreeId: number | null = null;
  let addShapeTargetId: number | null = null;
  let addMenuBound = false;
  const treeRowEls = new Map<number, HTMLElement>();
  const visibleTreeParent = new Map<number, number | null>();
  let visibleTreeIds: number[] = [];

  function loadTreeCollapsed(sceneKey: string): void {
    treeSceneKey = sceneKey;
    const ids = new Set<number>();
    try {
      const raw = window.localStorage.getItem(TREE_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        const list = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed[sceneKey] : null;
        if (Array.isArray(list)) {
          for (const value of list) {
            const n = Number(value);
            if (Number.isInteger(n)) ids.add(n);
          }
        }
      }
    } catch {
      /* stockage indisponible ou corrompu */
    }
    collapsedTreeIds = ids;
  }

  function persistTreeCollapsed(): void {
    if (!treeSceneKey) return;
    try {
      let all: Record<string, number[]> = {};
      try {
        const raw = window.localStorage.getItem(TREE_STORAGE_KEY);
        const parsed = raw ? JSON.parse(raw) : null;
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          all = parsed as Record<string, number[]>;
        }
      } catch {
        all = {};
      }
      all[treeSceneKey] = Array.from(collapsedTreeIds);
      const keys = Object.keys(all);
      for (const stale of keys.slice(0, Math.max(0, keys.length - 24))) delete all[stale];
      window.localStorage.setItem(TREE_STORAGE_KEY, JSON.stringify(all));
    } catch {
      /* stockage indisponible : l'état reste en mémoire */
    }
  }

  function setTreeExpanded(id: number, expanded: boolean): void {
    if (expanded) {
      if (collapsedTreeIds.delete(id)) persistTreeCollapsed();
    } else if (!collapsedTreeIds.has(id)) {
      collapsedTreeIds.add(id);
      persistTreeCollapsed();
    }
  }

  // Déplie les ancêtres (et éventuellement le nœud cible) pour rendre la sélection visible.
  function expandLineage(id: number | null, includeSelf: boolean): void {
    const state = lastState;
    if (id == null || !state) return;
    const byId = new Map<number, Scene3DObject>();
    for (const o of state.objects) byId.set(o.id, o);
    const seen = new Set<number>();
    let current = byId.get(id);
    if (current && !includeSelf) {
      current = current.parent_id != null ? byId.get(current.parent_id) : undefined;
    }
    let changed = false;
    while (current && !seen.has(current.id)) {
      seen.add(current.id);
      if (collapsedTreeIds.delete(current.id)) changed = true;
      current = current.parent_id != null ? byId.get(current.parent_id) : undefined;
    }
    if (changed) persistTreeCollapsed();
  }

  function focusTreeRow(id: number | null): boolean {
    if (id == null) return false;
    const el = treeRowEls.get(id);
    if (!el) return false;
    for (const [rowId, rowEl] of treeRowEls) rowEl.tabIndex = rowId === id ? 0 : -1;
    focusedTreeId = id;
    el.focus();
    return true;
  }

  function focusTreeRelative(id: number, delta: number): void {
    const idx = visibleTreeIds.indexOf(id);
    if (idx < 0) return;
    const next = visibleTreeIds[idx + delta];
    if (next != null) focusTreeRow(next);
  }

  function hideAddShapeMenu(restoreFocus = false): void {
    const menu = document.getElementById("scene-add-shape-menu");
    const wasOpen = Boolean(menu && !menu.hidden);
    if (menu) menu.hidden = true;
    const target = addShapeTargetId;
    addShapeTargetId = null;
    if (wasOpen && restoreFocus && target != null) focusTreeRow(target);
  }

  function showAddShapeMenu(anchor: HTMLElement, group: Scene3DObject): void {
    const menu = document.getElementById("scene-add-shape-menu");
    if (!menu) return;
    hideContextMenu();
    const rect = anchor.getBoundingClientRect();
    addShapeTargetId = group.id;
    const title = document.getElementById("scene-add-shape-title");
    if (title) title.textContent = `Ajouter dans ${group.name}`;
    menu.hidden = false;
    const items = menu.querySelectorAll("button[data-kind]").length;
    const menuWidth = 190;
    const menuHeight = 38 + items * 31 + 12;
    const left = Math.max(4, Math.min(rect.left, window.innerWidth - menuWidth - 4));
    const below = rect.bottom + 4;
    const top = below + menuHeight <= window.innerHeight - 4
      ? below
      : Math.max(4, rect.top - menuHeight - 4);
    menu.style.left = `${left}px`;
    menu.style.top = `${top}px`;
    menu.querySelector<HTMLButtonElement>("button[data-kind]")?.focus();
  }

  function bindAddShapeMenu(): void {
    if (addMenuBound) return;
    const menu = document.getElementById("scene-add-shape-menu");
    if (!menu) return;
    addMenuBound = true;
    menu.addEventListener("contextmenu", (ev) => ev.preventDefault());
    for (const btn of menu.querySelectorAll<HTMLButtonElement>("button[data-kind]")) {
      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const kind = btn.dataset.kind;
        const groupId = addShapeTargetId;
        hideAddShapeMenu(true);
        if (kind && groupId != null) void addPrimitive(kind, undefined, undefined, groupId);
      });
    }
    menu.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
        const items = Array.from(menu.querySelectorAll<HTMLButtonElement>("button[data-kind]"));
        const idx = items.indexOf(document.activeElement as HTMLButtonElement);
        if (idx < 0 || !items.length) return;
        ev.preventDefault();
        const step = ev.key === "ArrowDown" ? 1 : items.length - 1;
        items[(idx + step) % items.length].focus();
      } else if (ev.key === "Tab") {
        ev.preventDefault();
        hideAddShapeMenu(true);
      }
    });
  }

  // ---------- AR CAM vidéo background ----------
  function startARVideo() {
    if (camImg) return;
    camImg = document.createElement("img");
    camImg.src = `/api/camera/preview.mjpeg?t=${Date.now()}`;
    camImg.style.cssText = "position:absolute;inset:0;width:100%;height:100%;object-fit:cover";
    renderer.domElement.style.position = "relative";
    viewportEl.prepend(camImg);
  }

  function stopARVideo() {
    camImg?.removeAttribute("src");
    camImg?.remove();
    camImg = null;
  }

  function startARScreenPanel() {
    const panel = document.getElementById("scene-ar-panel");
    const img = document.getElementById("scene-ar-cam") as HTMLImageElement | null;
    if (!panel || !img) return;
    panel.hidden = false;
    img.src = `/api/camera/preview.mjpeg?t=${Date.now()}`;
  }

  function stopARScreenPanel() {
    const panel = document.getElementById("scene-ar-panel");
    const img = document.getElementById("scene-ar-cam") as HTMLImageElement | null;
    if (!panel) return;
    panel.hidden = true;
    if (img) img.removeAttribute("src");
  }

  // ---------- Cycle de vie ----------
  function init() {
    scene.add(transformControls.getHelper());
    document.getElementById("scene3d-loading")?.remove();
    bindAddShapeMenu();
    window.addEventListener("resize", onResize);
    if (typeof ResizeObserver !== "undefined") {
      viewportObserver = new ResizeObserver(() => onResize());
      viewportObserver.observe(viewportEl);
    }
    onResize();
    animate();
  }

  function dispose() {
    disposed = true;
    window.removeEventListener("resize", onResize);
    viewportObserver?.disconnect();
    viewportObserver = null;
    stopARVideo();
    stopARScreenPanel();
    transformControls.detach();
    while (scene.children.length > 0) scene.remove(scene.children[0]);
    objectsMap.clear();
    renderer.dispose();
    controls.dispose();
    transformControls.dispose();
    if (renderer.domElement.parentNode === viewportEl) viewportEl.removeChild(renderer.domElement);
  }

  function onResize() {
    hideAddShapeMenu(false);
    const w = viewportEl.clientWidth || 400;
    const h = viewportEl.clientHeight || 300;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
    transformControls.setSize(0.5);
  }

  // ---------- Mode ----------
  async function setMode(mode: string) {
    const modeChanged = mode !== currentMode;
    currentMode = mode;
    grid.visible = mode === "lab";
    axes.visible = mode === "lab";
    const ar = mode === "ar_cam" || mode === "ar_screen";
    scene.background = ar ? null : new THREE.Color(0x02050a);
    renderer.setClearColor(0x000000, ar ? 0 : 1);
    renderer.domElement.style.backgroundColor = ar ? "transparent" : "";
    scene.fog = ar ? null : (mode === "lab" ? new THREE.FogExp2(0x02050a, 0.04) : new THREE.FogExp2(0x02050a, 0.02));

    // On ne recadre la caméra que si le mode change vraiment, sinon on
    // effacerait le zoom/dezoom de l'utilisateur à chaque mise à jour d'objet.
    if (modeChanged) {
      if (mode === "ar_cam") {
        stopARScreenPanel();
        startARVideo();
        // Vue depuis la caméra réelle : on place la Three caméra en avant du repère.
        camera.position.set(0, 2.5, 10);
        camera.lookAt(0, 1.8, 0);
        controls.enabled = false;
      } else if (mode === "ar_screen") {
        stopARVideo();
        startARScreenPanel();
        camera.position.set(3, 2, 4);
        camera.lookAt(0, 0, 0);
        controls.enabled = true;
      } else {
        // LAB
        stopARVideo();
        stopARScreenPanel();
        camera.position.set(3, 2, 4);
        camera.lookAt(0, 0, 0);
        controls.enabled = true;
      }
    }
    updateSelectionUI();
    setModeUI(mode);
  }

  // ---------- État backend -> Three.js ----------
  let rebuilding = false;
  function updateState(state: Scene3DState) {
    if (grab) return; // pas de reconstruction pendant une prise
    if (rebuilding) return;
    rebuilding = true;
    const previousSelectedId = selectedId;
    const nextSceneKey = String(state.scene || "default");
    const sceneChanged = nextSceneKey !== treeSceneKey;
    if (sceneChanged) loadTreeCollapsed(nextSceneKey);
    lastState = state;
    try {
      currentMode = state.mode || currentMode;
      setModeUI(state.mode || currentMode);

      // Supprimer anciens objets (sauf caméra/grille/lumière persistants)
      const toRemove = scene.children.filter(c => c.userData && c.userData.serverId !== undefined);
      toRemove.forEach(c => {
        scene.remove(c);
        c.traverse((n: any) => {
          n.geometry?.dispose();
          for (const m of [n.material].flat()) m?.dispose?.();
        });
      });
      transformControls.detach();
      objectsMap.clear();

      const roots: Scene3DObject[] = [];
      const byId = new Map<number, Scene3DObject>();
      for (const o of state.objects) byId.set(o.id, o);
      const childrenByParent = new Map<number, Scene3DObject[]>();
      for (const o of state.objects) {
        const pid = o.parent_id;
        if (pid != null && pid !== o.id && byId.has(pid)) {
          const list = childrenByParent.get(pid);
          if (list) list.push(o);
          else childrenByParent.set(pid, [o]);
        } else {
          roots.push(o);
        }
      }

      const added = new Set<number>();
      function add(obj: Scene3DObject, parent?: THREE.Object3D) {
        if (added.has(obj.id)) return;
        added.add(obj.id);
        const mesh = buildMesh(obj);
        if (!mesh) return;
        const host = parent ?? scene;
        host.add(mesh);
        objectsMap.set(obj.id, mesh);
        for (const ch of childrenByParent.get(obj.id) ?? []) add(ch, mesh);
      }
      for (const o of roots) add(o);
      // Objets orphelins ou cycles de parent_id : rendus à la racine, sans boucle infinie.
      for (const o of state.objects) if (!added.has(o.id)) add(o);

      // Sélection
      if (state.selected_id != null && objectsMap.has(state.selected_id)) {
        selectedId = state.selected_id;
        if (selectedId !== previousSelectedId || sceneChanged) expandLineage(selectedId, false);
        const target = objectsMap.get(selectedId)!;
        transformControls.attach(target);
        if (opts.onSelect) opts.onSelect(selectedId);
      } else {
        selectedId = null;
        transformControls.detach();
        if (opts.onSelect) opts.onSelect(null);
      }
      updateSelectionUI();
    } finally {
      rebuilding = false;
    }
  }

  function setModeUI(mode: string) {
    currentMode = mode;
    document.querySelectorAll<HTMLElement>(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  }

  // ---------- Sélection ----------
  function selectObject(id: number | null) {
    selectedId = id;
    if (id != null && objectsMap.has(id)) {
      expandLineage(id, false);
      const target = objectsMap.get(id)!;
      transformControls.attach(target);
    } else {
      transformControls.detach();
    }
    if (opts.onSelect) opts.onSelect(selectedId);
    updateSelectionUI();
  }

  function updateSelectionUI() {
    const state = lastState;
    const hierarchy = document.getElementById("scene-hierarchy");
    if (hierarchy && state) {
      const hadTreeFocus = hierarchy.contains(document.activeElement);
      hierarchy.innerHTML = "";
      treeRowEls.clear();
      visibleTreeParent.clear();
      visibleTreeIds = [];
      if (!state.objects.length) {
        const empty = document.createElement("div");
        empty.className = "hier-empty";
        empty.textContent = "Scène vide";
        hierarchy.appendChild(empty);
      }

      const byId = new Map<number, Scene3DObject>();
      for (const o of state.objects) byId.set(o.id, o);
      const childrenByParent = new Map<number, Scene3DObject[]>();
      const roots: Scene3DObject[] = [];
      for (const o of state.objects) {
        const pid = o.parent_id;
        if (pid != null && pid !== o.id && byId.has(pid)) {
          const list = childrenByParent.get(pid);
          if (list) list.push(o);
          else childrenByParent.set(pid, [o]);
        } else {
          roots.push(o);
        }
      }

      const rendered = new Set<number>();
      const renderNode = (obj: Scene3DObject, depth: number, parentId: number | null): void => {
        if (rendered.has(obj.id)) return;
        rendered.add(obj.id);
        const childNodes = (childrenByParent.get(obj.id) ?? []).filter((c) => !rendered.has(c.id));
        const hasChildren = childNodes.length > 0;
        const expanded = hasChildren && !collapsedTreeIds.has(obj.id);
        const row = document.createElement("div");
        row.className = "hier-item" + (obj.id === selectedId ? " selected" : "") + (obj.kind === "group" ? " is-group" : "");
        row.dataset.id = String(obj.id);
        row.dataset.kind = obj.kind;
        row.setAttribute("role", "treeitem");
        row.setAttribute("aria-level", String(depth + 1));
        row.setAttribute("aria-selected", String(obj.id === selectedId));
        if (hasChildren) row.setAttribute("aria-expanded", String(expanded));
        row.style.setProperty("--depth", String(Math.min(depth, 10)));
        row.tabIndex = -1;

        if (hasChildren) {
          const toggle = document.createElement("button");
          toggle.type = "button";
          toggle.className = "hier-toggle";
          toggle.setAttribute("aria-label", `${expanded ? "Replier" : "Déplier"} ${obj.name}`);
          toggle.title = expanded ? "Replier le groupe" : "Déplier le groupe";
          toggle.textContent = expanded ? "▾" : "▸";
          toggle.tabIndex = 0;
          toggle.addEventListener("click", (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            hideAddShapeMenu(false);
            setTreeExpanded(obj.id, !expanded);
            updateSelectionUI();
            focusTreeRow(obj.id);
          });
          row.appendChild(toggle);
        } else {
          const spacer = document.createElement("span");
          spacer.className = "hier-toggle-spacer";
          spacer.setAttribute("aria-hidden", "true");
          row.appendChild(spacer);
        }

        const icon = document.createElement("span");
        icon.className = "hier-icon";
        icon.setAttribute("aria-hidden", "true");
        icon.textContent = shapeIcon(obj.kind);
        row.appendChild(icon);

        const name = document.createElement("span");
        name.className = "hier-name";
        name.textContent = obj.name;
        row.appendChild(name);

        if (obj.kind === "group") {
          const add = document.createElement("button");
          add.type = "button";
          add.className = "hier-add";
          add.setAttribute("aria-label", `Ajouter une forme dans ${obj.name}`);
          add.title = "Ajouter une forme dans ce groupe";
          add.textContent = "+";
          add.tabIndex = 0;
          add.addEventListener("click", (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            showAddShapeMenu(add, obj);
          });
          row.appendChild(add);
        }

        row.addEventListener("click", () => selectObject(obj.id));
        row.addEventListener("contextmenu", (ev) => {
          ev.preventDefault();
          selectObject(obj.id);
          showContextMenu(ev.clientX, ev.clientY, obj.id);
        });
        row.addEventListener("focus", () => {
          focusedTreeId = obj.id;
          for (const [rowId, rowEl] of treeRowEls) rowEl.tabIndex = rowId === obj.id ? 0 : -1;
        });
        row.addEventListener("keydown", (ev) => {
          if (ev.target !== row) return;
          switch (ev.key) {
            case "ArrowDown":
              ev.preventDefault();
              focusTreeRelative(obj.id, 1);
              break;
            case "ArrowUp":
              ev.preventDefault();
              focusTreeRelative(obj.id, -1);
              break;
            case "Home":
              ev.preventDefault();
              if (visibleTreeIds.length) focusTreeRow(visibleTreeIds[0]);
              break;
            case "End":
              ev.preventDefault();
              if (visibleTreeIds.length) focusTreeRow(visibleTreeIds[visibleTreeIds.length - 1]);
              break;
            case "Enter":
            case " ":
              ev.preventDefault();
              selectObject(obj.id);
              focusTreeRow(obj.id);
              break;
            case "ArrowRight": {
              ev.preventDefault();
              if (!hasChildren) break;
              if (!expanded) {
                setTreeExpanded(obj.id, true);
                updateSelectionUI();
                focusTreeRow(obj.id);
              } else {
                const idx = visibleTreeIds.indexOf(obj.id);
                const next = visibleTreeIds[idx + 1];
                if (next != null && visibleTreeParent.get(next) === obj.id) focusTreeRow(next);
              }
              break;
            }
            case "ArrowLeft": {
              ev.preventDefault();
              if (hasChildren && expanded) {
                setTreeExpanded(obj.id, false);
                updateSelectionUI();
                focusTreeRow(obj.id);
              } else {
                const parent = visibleTreeParent.get(obj.id);
                if (parent != null) focusTreeRow(parent);
              }
              break;
            }
          }
        });

        treeRowEls.set(obj.id, row);
        visibleTreeIds.push(obj.id);
        visibleTreeParent.set(obj.id, parentId);
        hierarchy.appendChild(row);
        if (expanded) {
          for (const child of childNodes) renderNode(child, depth + 1, obj.id);
        }
      };

      for (const rootObj of roots) renderNode(rootObj, 0, null);
      // Cycles ou parents invalides : rendus à la racine sans disparaître ni boucler.
      for (const o of state.objects) if (!rendered.has(o.id)) renderNode(o, 0, null);

      const tabStop = focusedTreeId != null && treeRowEls.has(focusedTreeId)
        ? focusedTreeId
        : selectedId != null && treeRowEls.has(selectedId)
          ? selectedId
          : visibleTreeIds[0] ?? null;
      for (const [rowId, rowEl] of treeRowEls) rowEl.tabIndex = rowId === tabStop ? 0 : -1;
      if (hadTreeFocus && tabStop != null) treeRowEls.get(tabStop)?.focus({ preventScroll: true });
    }
    const props = document.getElementById("scene-properties");
    if (props) {
      const obj = state?.objects.find((o) => o.id === selectedId) || null;
      if (!obj) {
        props.innerHTML = `<div class="prop-empty">Aucun objet sélectionné.</div>`;
      } else {
        const pos = obj.position.map((v) => v.toFixed(2)).join(", ");
        const rot = obj.rotation.map((v) => Math.round(v)).join(", ");
        const scl = obj.scale.map((v) => v.toFixed(2)).join(", ");
        const rawColor = String(obj.material?.color || "");
        const color = /^#[0-9a-fA-F]{3,8}$/.test(rawColor)
          ? rawColor
          : getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#c5c24d";
        const name = escapeHtml(obj.name);
        const kind = escapeHtml(obj.kind);
        props.innerHTML = `
          <div class="prop-row"><span>Nom</span><b>${name}</b></div>
          <div class="prop-row"><span>Type</span><b>${kind}</b></div>
          <div class="prop-row"><span>ID</span><b>${obj.id}</b></div>
          <div class="prop-row"><span>Position</span><b>${pos}</b></div>
          <div class="prop-row"><span>Rotation (°)</span><b>${rot}</b></div>
          <div class="prop-row"><span>Échelle</span><b>${scl}</b></div>
          <div class="prop-row"><span>Couleur</span><b><i class="prop-swatch" style="background:${color}"></i>${rawColor ? escapeHtml(rawColor) : "–"}</b></div>
          <button id="btn-prop-delete" class="ghost danger small">🗑 Supprimer cet objet</button>`;
        document.getElementById("btn-prop-delete")?.addEventListener("click", () => { void deleteSelected(); });
      }
    }
    document.querySelectorAll<HTMLElement>(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === currentMode));
  }

  function showContextMenu(x: number, y: number, id: number | null) {
    hideAddShapeMenu(false);
    const menu = document.getElementById("scene-context-menu");
    if (!menu) return;
    contextTargetId = id;
    menu.hidden = false;
    menu.style.left = `${Math.max(4, Math.min(x, window.innerWidth - 180))}px`;
    menu.style.top = `${Math.max(4, Math.min(y, window.innerHeight - 80))}px`;
  }

  function hideContextMenu() {
    const menu = document.getElementById("scene-context-menu");
    if (menu) menu.hidden = true;
  }

  function pickObjectAtClient(clientX: number, clientY: number): number | null {
    const rect = renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const nx = (clientX - rect.left) / rect.width;
    const ny = (clientY - rect.top) / rect.height;
    pointer.set(nx * 2 - 1, -(ny * 2 - 1));
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(Array.from(objectsMap.values()), true)[0];
    if (!hit) return null;
    let node: THREE.Object3D | null = hit.object;
    while (node) {
      if (node.userData?.serverId !== undefined) return node.userData.serverId as number;
      node = node.parent;
    }
    return null;
  }

  renderer.domElement.addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
    const id = pickObjectAtClient(ev.clientX, ev.clientY);
    if (id != null) selectObject(id);
    showContextMenu(ev.clientX, ev.clientY, id ?? selectedId);
  });
  document.addEventListener("click", (ev) => {
    const menu = document.getElementById("scene-context-menu");
    if (menu && !menu.contains(ev.target as Node)) hideContextMenu();
    const addMenu = document.getElementById("scene-add-shape-menu");
    if (addMenu && !addMenu.hidden && !addMenu.contains(ev.target as Node)) hideAddShapeMenu(false);
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key !== "Escape") return;
    const addMenu = document.getElementById("scene-add-shape-menu");
    const contextMenu = document.getElementById("scene-context-menu");
    const addOpen = Boolean(addMenu && !addMenu.hidden);
    const contextOpen = Boolean(contextMenu && !contextMenu.hidden);
    if (!addOpen && !contextOpen) return;
    if (addOpen) hideAddShapeMenu(true);
    if (contextOpen) hideContextMenu();
    ev.preventDefault();
    ev.stopPropagation();
  });
  document.getElementById("scene-ctx-delete")?.addEventListener("click", () => {
    const id = contextTargetId ?? selectedId;
    hideContextMenu();
    if (id != null) void deleteObjectById(id);
  });

  function getSelectedId(): number | null { return selectedId; }

  // ---------- Raycast + interaction pointeur (mains) ----------
  function handlePointer(nx: number, ny: number, isPinch: boolean) {
    // nx, ny : coordonnées normalisées 0..1 de l'index (x vers la droite, y vers le bas)
    pointer.set(nx * 2 - 1, -(ny * 2 - 1));
    raycaster.setFromCamera(pointer, camera);

    const intersectables = Array.from(objectsMap.values());
    const intersects = raycaster.intersectObjects(intersectables, true);
    if (intersects.length > 0) {
      // Remonter depuis l'objet frappé jusqu'au premier ancêtre portant un serverId.
      let node: THREE.Object3D | null = intersects[0].object;
      let sid: number | undefined;
      while (node) {
        const u = (node as any).userData;
        if (u && u.serverId !== undefined) { sid = u.serverId; break; }
        node = node.parent;
      }
      if (isPinch && sid !== undefined) {
        selectObject(sid);
      } else if (!isPinch && selectedId != null && sid !== undefined && sid === selectedId) {
        moveSelectedByPointer(nx, ny);
      }
    } else if (!isPinch && selectedId != null) {
      moveSelectedByPointer(nx, ny);
    }
  }

  function moveSelectedByPointer(nx: number, ny: number) {
    if (!selectedId) return;
    const obj = objectsMap.get(selectedId);
    if (!obj) return;
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    raycaster.setFromCamera(pointer, camera);
    const target = new THREE.Vector3();
    raycaster.ray.intersectPlane(plane, target);
    if (target) {
      obj.position.set(target.x, obj.position.y, target.z);
      // Ne pas écrire en backend à chaque frame (trop fréquent) ; on laisse l'éditeur/la voix écrire.
    }
  }

  // ---------- Manipulation à une ou deux mains ----------
  const pinched = [false, false];
  const dots: HTMLDivElement[] = [];
  let grab: { n: number; obj: THREE.Object3D; pos: THREE.Vector3; scale: THREE.Vector3; rotZ: number; hit: THREE.Vector3; dist: number; angle: number; lastPx?: THREE.Vector2 } | null = null;

  // Point de l'image caméra -> pixels du viewport (l'image est recadrée en "cover").
  function toPixels(p: number[]): THREE.Vector2 {
    const W = renderer.domElement.clientWidth, H = renderer.domElement.clientHeight;
    const nw = camImg?.naturalWidth || W, nh = camImg?.naturalHeight || H;
    const k = Math.max(W / nw, H / nh);
    return new THREE.Vector2((W - nw * k) / 2 + p[0] * nw * k, (H - nh * k) / 2 + p[1] * nh * k);
  }

  function aim(px: THREE.Vector2) {
    pointer.set((px.x / renderer.domElement.clientWidth) * 2 - 1, 1 - (px.y / renderer.domElement.clientHeight) * 2);
    raycaster.setFromCamera(pointer, camera);
  }

  // Objet entier sous le doigt (une maison groupée se saisit d'un bloc).
  function objectAt(px: THREE.Vector2): THREE.Object3D | null {
    aim(px);
    let node: THREE.Object3D | null = raycaster.intersectObjects(Array.from(objectsMap.values()), true)[0]?.object ?? null;
    let top: THREE.Object3D | null = null;
    for (; node; node = node.parent) if (node.userData?.serverId !== undefined) top = node;
    return top;
  }

  function pointOnPlane(px: THREE.Vector2, through: THREE.Vector3): THREE.Vector3 {
    aim(px);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), through);
    return raycaster.ray.intersectPlane(plane, new THREE.Vector3()) ?? through.clone();
  }

  function release() {
    if (!grab) return;
    const o = grab.obj;
    const px = grab.lastPx;
    const trash = document.getElementById("scene-trash");
    const sid = o.userData.serverId as number | undefined;
    if (px && trash && sid != null) {
      const rr = trash.getBoundingClientRect();
      const vr = renderer.domElement.getBoundingClientRect();
      const cx = vr.left + px.x;
      const cy = vr.top + px.y;
      if (cx >= rr.left && cx <= rr.right && cy >= rr.top && cy <= rr.bottom) {
        grab = null;
        void deleteObjectById(sid);
        return;
      }
    }
    grab = null;
    void api?.patch(`/api/scene3d/objects/${o.userData.serverId}`, {
      position: o.position.toArray(),
      scale: o.scale.toArray(),
      rotation: [o.rotation.x, o.rotation.y, o.rotation.z].map(THREE.MathUtils.radToDeg),
    }).catch((e: unknown) => console.warn("sauvegarde objet", e));
  }

  function handleHands(hands: any[]) {
    viewportEl.style.position = "relative";
    const sorted = [...hands].sort((a, b) => a.pointer[0] - b.pointer[0]).slice(0, 2);
    const active: THREE.Vector2[] = [];
    for (let i = 0; i < 2; i++) {
      let dot = dots[i];
      if (!dot) {
        dot = dots[i] = document.createElement("div");
        dot.style.cssText = "position:absolute;z-index:2;width:18px;height:18px;margin:-9px;border-radius:50%;border:2px solid var(--accent);pointer-events:none";
        viewportEl.appendChild(dot);
      }
      const h = sorted[i];
      dot.style.display = h ? "block" : "none";
      // Deux seuils : évite que la prise clignote.
      pinched[i] = !!h && h.pinch_ratio < (pinched[i] ? 0.45 : 0.3);
      if (!h) continue;
      const px = toPixels(h.pointer);
      dot.style.left = `${px.x}px`;
      dot.style.top = `${px.y}px`;
      dot.style.background = pinched[i] ? "#58ffb0" : "transparent";
      if (pinched[i]) active.push(px);
    }
    if (!active.length) return release();

    const two = active.length === 2;
    const mid = two ? active[0].clone().add(active[1]).multiplyScalar(0.5) : active[0];
    const d = two ? active[1].clone().sub(active[0]) : new THREE.Vector2();
    const dist = Math.max(d.length(), 30);
    const angle = Math.atan2(-d.y, d.x);

    if (!grab || grab.n !== active.length) {
      let obj = grab?.obj ?? objectAt(mid);
      if (!obj && two) obj = objectAt(active[0]) ?? objectAt(active[1]) ?? (selectedId != null ? objectsMap.get(selectedId) ?? null : null);
      if (!obj) return;
      if (!grab) selectObject(obj.userData.serverId);
      grab = { n: active.length, obj, pos: obj.position.clone(), scale: obj.scale.clone(), rotZ: obj.rotation.z, hit: pointOnPlane(mid, obj.position), dist, angle, lastPx: mid.clone() };
      return;
    }
    grab.lastPx = mid.clone();
    const o = grab.obj;
    o.position.copy(grab.pos).add(pointOnPlane(mid, grab.pos).sub(grab.hit));
    if (two) {
      o.scale.copy(grab.scale).multiplyScalar(THREE.MathUtils.clamp(dist / grab.dist, 0.2, 5));
      o.rotation.z = grab.rotZ + angle - grab.angle;
    }
  }

  // ---------- Ancrage AR CAM ----------
  function setAnchor(status: string, pose?: any) {
    anchorStatus = status;
    const elBadge = document.getElementById("scene-anchor-badge");
    const elLabel = document.getElementById("anchor-label");
    if (elBadge) {
      elBadge.className = "anchor-badge " + (status === "anchored" ? "anchored" : status === "uncertain" ? "uncertain" : status === "lost" ? "lost" : "searching");
    }
    if (elLabel) elLabel.textContent = "Ancrage : " + (status === "anchored" ? "stable" : status === "uncertain" ? "incertain" : status === "lost" ? "perdu" : "recherche");
    if (!anchorObject) {
      anchorObject = new THREE.Object3D();
      scene.add(anchorObject);
    }
    if (pose && status === "anchored") {
      anchorObject.position.set(pose.x ?? 0, pose.y ?? 0, pose.z ?? 0);
      anchorObject.visible = true;
    } else if (status === "lost") {
      anchorObject.visible = false;
    }
  }

  // ---------- Actions ----------
  async function addPrimitive(kind: string, name?: string, color?: string, parentId?: number | null) {
    if (!api) return;
    try {
      const payload: Record<string, any> = {
        kind, name, color,
        position: parentId != null ? [0, 0.5, 0] : [0, 0.5, -1],
        scale: [1, 1, 1],
        size: PRIMITIVE_SIZES[kind] || [1, 1, 1],
      };
      if (parentId != null) payload.parent = parentId;
      const r = await api.post("/api/scene3d/objects", payload);
      if (r.ok) {
        if (parentId != null) expandLineage(parentId, true);
        if (opts.onObjectAdded) opts.onObjectAdded();
      }
    } catch (e) { console.warn("addPrimitive", e); }
  }

  async function deleteObjectById(id: number) {
    if (!api || id == null) return;
    try {
      await api.del(`/api/scene3d/objects/${id}`);
      if (opts.onObjectAdded) opts.onObjectAdded();
      if (selectedId === id) selectObject(null);
    } catch (e) { console.warn("deleteObjectById", e); }
  }

  async function deleteSelected() {
    if (selectedId == null) return;
    await deleteObjectById(selectedId);
  }

  async function clearScene() {
    if (!api) return;
    const state = await api.getState();
    if (!state.objects.length) return;
    try {
      await api.post("/api/scene3d/action", { action: "reset" });
      if (opts.onObjectAdded) opts.onObjectAdded();
      selectObject(null);
    } catch (e) { console.warn("clearScene", e); }
  }

  async function undoRedo(action: "undo" | "redo") {
    if (!api) return;
    try {
      await api.post("/api/scene3d/action", { action });
      if (opts.onObjectAdded) opts.onObjectAdded();
    } catch (e) { console.warn(action, e); }
  }

  async function importFile(file: File, name?: string) {
    if (!api) return;
    const ab = await file.arrayBuffer();
    const bytes = new Uint8Array(ab);
    let b64 = "";
    for (let i = 0; i < bytes.length; i++) b64 += String.fromCharCode(bytes[i]);
    const data = btoa(b64);
    try {
      const r = await api.post("/api/scene3d/import", { filename: file.name, data_base64: data, name: name || file.name });
      if (opts.onObjectAdded) opts.onObjectAdded();
    } catch (e) { console.warn("importFile", e); }
  }

  async function exportGLB() {
    const exporter = new GLTFExporter;
    const sceneClone = scene.clone();
    exporter.parse(sceneClone, (result: any) => {
      if (result instanceof ArrayBuffer) {
        const blob = new Blob([result], { type: "model/gltf-binary" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url; a.download = "stanley_scene.glb"; a.click();
        URL.revokeObjectURL(url);
      }
    }, null, { binary: true });
  }

  async function exportJSON() {
    if (!api) return;
    try {
      const state = await api.getState();
      const blob = new Blob([JSON.stringify(state, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url; a.download = `stanley_${state.scene || "scene"}.json`; a.click();
      URL.revokeObjectURL(url);
    } catch (e) { console.warn("exportJSON", e); }
  }

  async function loadScene(name: string) {
    if (!api) return;
    try {
      await api.post("/api/scene3d/scenes/load", { name });
    } catch (e) { console.warn("loadScene", e); }
  }

  async function saveScene(name?: string) {
    if (!api) return;
    try {
      await api.post("/api/scene3d/scenes/save", { name });
    } catch (e) { console.warn("saveScene", e); }
  }

  // ---------- Boucle de rendu ----------
  let rafId: number;
  function animate() {
    if (disposed) return;
    rafId = requestAnimationFrame(animate);
    if (document.hidden || viewportEl.offsetParent === null) return; // page masquée : aucun rendu
    controls.update();
    transformControls.update();

    renderer.render(scene, camera);
  }

  const publicAPI: Scene3DInstance = {
    init,
    dispose,
    handleHands,
    setMode,
    updateState,
    selectObject,
    resize: onResize,
    handlePointer,
    setApi: (a) => { api = a; },
    getSelectedId: (() => selectedId) as any,
  };
  (publicAPI as any).getSelectedId = getSelectedId;
  (publicAPI as any).addPrimitive = addPrimitive;
  (publicAPI as any).deleteSelected = deleteSelected;
  (publicAPI as any).deleteObjectById = deleteObjectById;
  (publicAPI as any).clearScene = clearScene;
  (publicAPI as any).undoRedo = undoRedo;
  (publicAPI as any).importFile = importFile;
  (publicAPI as any).exportGLB = exportGLB;
  (publicAPI as any).exportJSON = exportJSON;
  (publicAPI as any).loadScene = loadScene;
  (publicAPI as any).saveScene = saveScene;
  (publicAPI as any).setAnchor = setAnchor;
  return publicAPI;
}
