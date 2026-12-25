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
      for (const o of state.objects) {
        if (!o.parent_id) roots.push(o);
      }

      function add(obj: Scene3DObject, parent?: THREE.Object3D) {
        const mesh = buildMesh(obj);
        if (!mesh) return;
        const host = parent ?? scene;
        host.add(mesh);
        objectsMap.set(obj.id, mesh);
        const children = state.objects.filter(c => c.parent_id === obj.id);
        for (const ch of children) add(ch, mesh);
      }
      for (const o of roots) add(o);

      // Sélection
      if (state.selected_id != null && objectsMap.has(state.selected_id)) {
        selectedId = state.selected_id;
        const target = objectsMap.get(state.selected_id)!;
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
      hierarchy.innerHTML = "";
      if (!state.objects.length) {
        const empty = document.createElement("div");
        empty.className = "hier-empty";
        empty.textContent = "Scène vide";
        hierarchy.appendChild(empty);
      }
      for (const o of state.objects) {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "hier-item" + (o.id === selectedId ? " selected" : "");
        row.dataset.id = String(o.id);
        row.innerHTML = `<span class="hier-kind">${o.kind}</span><span>${o.name}</span>`;
        row.addEventListener("click", () => selectObject(o.id));
        row.addEventListener("contextmenu", (ev) => {
          ev.preventDefault();
          selectObject(o.id);
          showContextMenu(ev.clientX, ev.clientY, o.id);
        });
        hierarchy.appendChild(row);
      }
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
        props.innerHTML = `
          <div class="prop-row"><span>Nom</span><b>${obj.name}</b></div>
          <div class="prop-row"><span>Type</span><b>${obj.kind}</b></div>
          <div class="prop-row"><span>ID</span><b>${obj.id}</b></div>
          <div class="prop-row"><span>Position</span><b>${pos}</b></div>
          <div class="prop-row"><span>Rotation (°)</span><b>${rot}</b></div>
          <div class="prop-row"><span>Échelle</span><b>${scl}</b></div>
          <div class="prop-row"><span>Couleur</span><b><i class="prop-swatch" style="background:${obj.material?.color || "#3fe3ff"}"></i>${obj.material?.color || "–"}</b></div>
          <button id="btn-prop-delete" class="ghost danger small">🗑 Supprimer cet objet</button>`;
        document.getElementById("btn-prop-delete")?.addEventListener("click", () => { void deleteSelected(); });
      }
    }
    document.querySelectorAll<HTMLElement>(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === currentMode));
  }

  function showContextMenu(x: number, y: number, id: number | null) {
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
        dot.style.cssText = "position:absolute;z-index:2;width:18px;height:18px;margin:-9px;border-radius:50%;border:2px solid #3fe3ff;pointer-events:none";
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
  async function addPrimitive(kind: string, name?: string, color?: string) {
    if (!api) return;
    try {
      const r = await api.post("/api/scene3d/objects", {
        kind, name, color,
        position: [0, 0.5, -1],
        scale: [1, 1, 1],
        size: PRIMITIVE_SIZES[kind] || [1, 1, 1],
      });
      if (r.ok && opts.onObjectAdded) opts.onObjectAdded();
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
