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
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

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

interface Scene3DAnimation {
  kind: "none" | "rotate" | "bob" | "pulse";
  speed: number;
  amplitude: number;
  axis: "x" | "y" | "z";
}

interface Scene3DLight {
  id: number;
  name: string;
  kind: "ambient" | "directional" | "point" | "spot";
  color: string;
  intensity: number;
  position: [number, number, number];
  cast_shadow: boolean;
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
  animation?: Scene3DAnimation;
  model_url?: string;
  template?: string;
  note?: string;
  created_at?: string;
  updated_at?: string;
}

interface Scene3DState {
  mode: string;
  objects: Scene3DObject[];
  lights?: Scene3DLight[];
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
  handleHands: (hands: any[], thresholds?: { enter?: number; exit?: number }) => void;
  setMode: (mode: string) => Promise<void>;
  updateState: (state: Scene3DState) => void;
  selectObject: (id: number | null) => void;
  resize: () => void;
  handlePointer: (nx: number, ny: number, isPinch: boolean) => void;
  setApi: (api: Scene3DApi) => void;
  getSelectedId: () => number | null;
  setTransformMode: (mode: "translate" | "rotate" | "scale") => void;
  frameSelection: () => void;
  resetView: () => void;
  setAnimeStyle: (enabled: boolean) => void;
  setSnapEnabled: (enabled: boolean) => void;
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

// Palette cel-shading 4 bandes (style anime Blue Protocol / Genshin Impact / Wuthering Waves).
function createAnimeGradientMap(): THREE.DataTexture {
  const data = new Uint8Array([
    115, 115, 115, 255,
    165, 165, 165, 255,
    220, 220, 220, 255,
    255, 255, 255, 255,
  ]);
  const tex = new THREE.DataTexture(data, 4, 1, THREE.RGBAFormat);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

const ANIME_GRADIENT_MAP = createAnimeGradientMap();

function applyMeshStyle(rootObj: THREE.Object3D, animeMode: boolean): void {
  rootObj.traverse((child: any) => {
    if (!child.isMesh || !child.material) return;
    if (child.geometry && !child.geometry.attributes?.normal) {
      child.geometry.computeVertexNormals();
    }
    child.castShadow = !animeMode;
    child.receiveShadow = !animeMode;
    if (!child.userData.origMaterial) {
      child.userData.origMaterial = child.material;
    }
    const orig = child.userData.origMaterial;
    if (Array.isArray(orig)) return;
    if (!animeMode) {
      child.material = orig;
      return;
    }
    if (!child.userData.toonMaterial) {
      const hasMap = Boolean(orig.map);
      child.userData.toonMaterial = new THREE.MeshToonMaterial({
        color: hasMap ? 0xffffff : (orig.color ? orig.color.clone() : 0xffffff),
        map: orig.map || null,
        gradientMap: ANIME_GRADIENT_MAP,
        side: orig.side ?? THREE.FrontSide,
        alphaTest: orig.alphaTest ?? 0,
        vertexColors: Boolean(orig.vertexColors),
        transparent: Boolean(orig.transparent),
        opacity: orig.opacity ?? 1,
        emissive: orig.emissive ? orig.emissive.clone() : new THREE.Color(0x000000),
        emissiveIntensity: orig.emissiveIntensity ?? 0,
      });
    }
    child.material = child.userData.toonMaterial;
  });
}

function disposeTree(node: THREE.Object3D): void {
  for (const child of [...node.children]) disposeTree(child);
  const mesh = node as THREE.Mesh;
  mesh.geometry?.dispose?.();
  const mats: any[] = [];
  if (Array.isArray(mesh.material)) mats.push(...mesh.material);
  else if (mesh.material) mats.push(mesh.material);
  if ((mesh as any).userData?.origMaterial && !Array.isArray((mesh as any).userData.origMaterial)) {
    mats.push((mesh as any).userData.origMaterial);
  }
  if ((mesh as any).userData?.toonMaterial) {
    mats.push((mesh as any).userData.toonMaterial);
  }
  const seen = new Set<any>();
  for (const m of mats) {
    if (!m || seen.has(m)) continue;
    seen.add(m);
    for (const key of ["map", "normalMap", "roughnessMap", "metalnessMap", "emissiveMap", "aoMap"]) {
      m[key]?.dispose?.();
    }
    m.dispose?.();
  }
}

  function loadImportedModel(group: THREE.Group, obj: Scene3DObject, isAnime: () => boolean, onLoaded?: () => boolean) {
    const url = obj.model_url;
    if (!url) return;
    const isObj = url.toLowerCase().endsWith(".obj");
    const finalize = (rootObj: THREE.Object3D) => {
      if (onLoaded && !onLoaded()) return;
      const box = new THREE.Box3().setFromObject(rootObj);
      if (!box.isEmpty()) {
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);
        if (maxDim > 0) rootObj.scale.multiplyScalar(2.4 / maxDim);
        box.setFromObject(rootObj);
        const center = box.getCenter(new THREE.Vector3());
        rootObj.position.sub(new THREE.Vector3(center.x, box.min.y, center.z));
      }
      applyMeshStyle(rootObj, isAnime());
      group.clear();
      group.add(rootObj);
    };
    const onError = (err: unknown) => console.warn("import 3D", url, err);
    if (isObj) {
      new OBJLoader().load(url, finalize, undefined, onError);
    } else {
      new GLTFLoader().load(url, (gltf) => finalize(gltf.scene), undefined, onError);
    }
  }

  function buildMesh(obj: Scene3DObject, isAnime: () => boolean, onLoaded?: () => boolean): THREE.Object3D | null {
    const [lx, ly, lz] = vec3(obj.size, [1, 1, 1]);
    const kind = obj.kind;
    if (kind === "imported" && obj.model_url) {
      const g = new THREE.Group();
      g.name = obj.name;
      g.userData = { id: obj.id, kind: "imported", serverId: obj.id };
      g.position.set(...vec3(obj.position));
      g.rotation.set(obj.rotation[0] * RAD, obj.rotation[1] * RAD, obj.rotation[2] * RAD);
      g.scale.set(...vec3(obj.scale, [1, 1, 1]));
      loadImportedModel(g, obj, isAnime, onLoaded);
      return g;
    }
  let geo: THREE.BufferGeometry | null = null;
  if (kind === "box") geo = new THREE.BoxGeometry(lx, ly, lz);
  else if (kind === "sphere") geo = new THREE.SphereGeometry(Math.max(lx, ly, lz) / 2, 20, 16);
  else if (kind === "cylinder") geo = new THREE.CylinderGeometry(lx / 2, lx / 2, ly, 20);
  else if (kind === "cone" && obj.name?.includes("toit")) {
    // Toit : pyramide à 4 pans, taille [largeur, hauteur, profondeur]
    geo = new THREE.ConeGeometry(Math.SQRT1_2, ly, 4);
    geo.rotateY(Math.PI / 4);
    geo.scale(lx, 1, lz);
  }
  else if (kind === "cone") geo = new THREE.ConeGeometry(Math.max(lx, lz) / 2, ly, 20);
  else if (kind === "plane") geo = new THREE.PlaneGeometry(lx, lz);
  else if (kind === "torus") geo = new THREE.TorusGeometry(Math.max(lx, ly) / 2, Math.max(lx, ly) * 0.3, 12, 24);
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

  let animeStyle = true;
  const camera = new THREE.PerspectiveCamera(45, 1, 0.03, 2000);
  camera.position.set(3, 2, 4);

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, premultipliedAlpha: false, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio ?? 1, 1.25));
  renderer.setSize(viewportEl.clientWidth || 400, viewportEl.clientHeight || 300);
  renderer.shadowMap.enabled = false;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.22;
  viewportEl.appendChild(renderer.domElement);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environment = envTex;
  pmrem.dispose();

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.screenSpacePanning = true;
  controls.minDistance = 0.12;
  controls.maxDistance = 80;
  controls.zoomSpeed = 1.6;
  controls.panSpeed = 1.2;
  controls.rotateSpeed = 0.9;
  (controls as any).zoomToCursor = true;

  const transformControls = new TransformControls(camera, renderer.domElement);
  transformControls.setSize(0.75);
  transformControls.space = "world";
  let isDraggingTransform = false;
  let snapEnabled = true;
  let applyingSnap = false;
  const SNAP_THRESHOLD = 0.14;
  const snapGuideMat = new THREE.LineBasicMaterial({ color: 0xff4fd8, transparent: true, opacity: 0.9, depthTest: false });
  const snapGuides = new THREE.LineSegments(new THREE.BufferGeometry(), snapGuideMat);
  snapGuides.visible = false;
  snapGuides.renderOrder = 999;
  snapGuides.frustumCulled = false;
  scene.add(snapGuides);

  function clearSnapGuides() {
    snapGuides.visible = false;
  }

  function isDescendantOf(node: THREE.Object3D, ancestor: THREE.Object3D): boolean {
    for (let p = node.parent; p; p = p.parent) {
      if (p === ancestor) return true;
    }
    return false;
  }

  function applySnap(obj: THREE.Object3D) {
    if (!snapEnabled || applyingSnap) {
      if (!snapEnabled) clearSnapGuides();
      return;
    }
    applyingSnap = true;
    try {
      obj.updateWorldMatrix(true, true);
      const movingBox = new THREE.Box3().setFromObject(obj);
      if (movingBox.isEmpty()) {
        clearSnapGuides();
        return;
      }
      const otherBoxes: THREE.Box3[] = [];
      for (const node of pickableRoots()) {
        if (node === obj || isDescendantOf(node, obj)) continue;
        node.updateWorldMatrix(true, true);
        const b = new THREE.Box3().setFromObject(node);
        if (!b.isEmpty()) otherBoxes.push(b);
      }

      const mMin = movingBox.min;
      const mMax = movingBox.max;
      const mCtr = movingBox.getCenter(new THREE.Vector3());
      const axes = ["x", "y", "z"] as const;
      const worldDelta = new THREE.Vector3();
      const snapped: { axis: "x" | "y" | "z"; targetVal: number; refBox: THREE.Box3 | null }[] = [];

      for (const a of axes) {
        let bestDelta = Infinity;
        let bestTarget = 0;
        let bestRef: THREE.Box3 | null = null;
        const consider = (delta: number, targetVal: number, refBox: THREE.Box3 | null) => {
          const ad = Math.abs(delta);
          if (ad <= SNAP_THRESHOLD && ad < Math.abs(bestDelta)) {
            bestDelta = delta;
            bestTarget = targetVal;
            bestRef = refBox;
          }
        };
        if (a === "y") consider(0 - mMin.y, 0, null);
        for (const oBox of otherBoxes) {
          const oMin = oBox.min;
          const oMax = oBox.max;
          const oCtr = oBox.getCenter(new THREE.Vector3());
          consider(oMax[a] - mMin[a], oMax[a], oBox);
          consider(oMin[a] - mMax[a], oMin[a], oBox);
          consider(oMin[a] - mMin[a], oMin[a], oBox);
          consider(oMax[a] - mMax[a], oMax[a], oBox);
          consider(oCtr[a] - mCtr[a], oCtr[a], oBox);
        }
        if (bestDelta !== Infinity) {
          worldDelta[a] = bestDelta;
          snapped.push({ axis: a, targetVal: bestTarget, refBox: bestRef });
        }
      }

      if (!snapped.length) {
        clearSnapGuides();
        return;
      }

      if (obj.parent && obj.parent !== scene) {
        const inv = obj.parent.matrixWorld.clone().invert();
        const localDelta = worldDelta.clone().transformDirection(inv).multiplyScalar(worldDelta.length());
        if (worldDelta.lengthSq() > 0) obj.position.add(localDelta);
      } else {
        obj.position.add(worldDelta);
      }
      movingBox.translate(worldDelta);

      const verts: number[] = [];
      const pad = 0.25;
      for (const s of snapped) {
        const ref = s.refBox;
        if (s.axis === "x") {
          const minZ = ref ? Math.min(movingBox.min.z, ref.min.z) - pad : movingBox.min.z - 1.5;
          const maxZ = ref ? Math.max(movingBox.max.z, ref.max.z) + pad : movingBox.max.z + 1.5;
          const y = ref ? (movingBox.min.y + movingBox.max.y) * 0.5 : Math.max(0.01, movingBox.min.y);
          verts.push(s.targetVal, y, minZ, s.targetVal, y, maxZ);
        } else if (s.axis === "z") {
          const minX = ref ? Math.min(movingBox.min.x, ref.min.x) - pad : movingBox.min.x - 1.5;
          const maxX = ref ? Math.max(movingBox.max.x, ref.max.x) + pad : movingBox.max.x + 1.5;
          const y = ref ? (movingBox.min.y + movingBox.max.y) * 0.5 : Math.max(0.01, movingBox.min.y);
          verts.push(minX, y, s.targetVal, maxX, y, s.targetVal);
        } else {
          // y: cross guides at snapped height
          const minX = ref ? Math.min(movingBox.min.x, ref.min.x) - pad : movingBox.min.x - 1.5;
          const maxX = ref ? Math.max(movingBox.max.x, ref.max.x) + pad : movingBox.max.x + 1.5;
          const minZ = ref ? Math.min(movingBox.min.z, ref.min.z) - pad : movingBox.min.z - 1.5;
          const maxZ = ref ? Math.max(movingBox.max.z, ref.max.z) + pad : movingBox.max.z + 1.5;
          const cz = (movingBox.min.z + movingBox.max.z) * 0.5;
          const cx = (movingBox.min.x + movingBox.max.x) * 0.5;
          verts.push(minX, s.targetVal, cz, maxX, s.targetVal, cz);
          verts.push(cx, s.targetVal, minZ, cx, s.targetVal, maxZ);
        }
      }
      snapGuides.geometry.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
      snapGuides.geometry.computeBoundingSphere();
      snapGuides.visible = true;
    } finally {
      applyingSnap = false;
    }
  }

  controls.addEventListener("change", requestRender);
  transformControls.addEventListener("change", requestRender);
  transformControls.addEventListener("objectChange", () => {
    if (isDraggingTransform && transformControls.mode === "translate" && selectedId != null) {
      const o = objectsMap.get(selectedId);
      if (o) applySnap(o);
    }
  });
  transformControls.addEventListener("dragging-changed", (event: any) => {
    isDraggingTransform = Boolean(event.value);
    controls.enabled = !event.value && currentMode !== "ar_cam";
    if (!event.value) {
      clearSnapGuides();
      saveSelectedTransform();
    }
  });

  // Lumières dynamiques (synchronisées depuis state.lights)
  const lightsMap = new Map<number, THREE.Light>();
  const DEFAULT_LIGHTS: Scene3DLight[] = [
    { id: 1, name: "Ambiante", kind: "ambient", color: "#ffffff", intensity: 0.4, position: [0, 0, 0], cast_shadow: false },
    { id: 2, name: "Principale", kind: "directional", color: "#ffffff", intensity: 0.9, position: [3, 6, 3], cast_shadow: true },
  ];
  let hasAnimatedObjects = false;

  function buildLight(cfg: Scene3DLight): THREE.Light {
    const color = hex(cfg.color);
    const intensity = Number.isFinite(cfg.intensity) ? cfg.intensity : 1;
    let light: THREE.Light;
    if (cfg.kind === "ambient") {
      light = new THREE.AmbientLight(color, intensity);
    } else if (cfg.kind === "point") {
      light = new THREE.PointLight(color, intensity, 0, 1);
    } else if (cfg.kind === "spot") {
      const spot = new THREE.SpotLight(color, intensity, 0, Math.PI / 5, 0.35, 1);
      light = spot;
    } else {
      const dir = new THREE.DirectionalLight(color, intensity);
      dir.shadow.mapSize.set(512, 512);
      dir.shadow.camera.left = -6; dir.shadow.camera.right = 6;
      dir.shadow.camera.top = 6; dir.shadow.camera.bottom = -6;
      light = dir;
    }
    light.name = cfg.name;
    light.userData = { lightId: cfg.id, kind: cfg.kind };
    light.position.set(...vec3(cfg.position));
    if (cfg.kind !== "ambient") light.castShadow = Boolean(cfg.cast_shadow);
    return light;
  }

  function syncLights(list?: Scene3DLight[]) {
    const lights = Array.isArray(list) ? list : DEFAULT_LIGHTS;
    const validIds = new Set(lights.map((l) => l.id));
    for (const [id, node] of lightsMap) {
      if (!validIds.has(id)) {
        scene.remove(node);
        node.dispose?.();
        lightsMap.delete(id);
      }
    }
    for (const cfg of lights) {
      const existing = lightsMap.get(cfg.id);
      if (!existing || existing.userData?.kind !== cfg.kind) {
        if (existing) {
          scene.remove(existing);
          existing.dispose?.();
        }
        const created = buildLight(cfg);
        scene.add(created);
        lightsMap.set(cfg.id, created);
      } else {
        existing.name = cfg.name;
        existing.color.setHex(hex(cfg.color));
        existing.intensity = Number.isFinite(cfg.intensity) ? cfg.intensity : 1;
        existing.position.set(...vec3(cfg.position));
        if (cfg.kind !== "ambient") existing.castShadow = Boolean(cfg.cast_shadow);
      }
    }
  }
  syncLights(DEFAULT_LIGHTS);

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
  let rafId = 0;
  let selectedId: number | null = null;
  let root = scene;
  let anchorObject: THREE.Object3D | null = null;
  let anchorStatus = "searching"; // anchored | uncertain | lost | searching

  function pickableRoots(): THREE.Object3D[] {
    return [...objectsMap.values()].filter((node) => {
      const parentId = node.parent?.userData?.serverId;
      return parentId === undefined || !objectsMap.has(parentId);
    });
  }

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
    document.addEventListener("visibilitychange", onVisibilityChange);
    if (typeof ResizeObserver !== "undefined") {
      viewportObserver = new ResizeObserver(() => onResize());
      viewportObserver.observe(viewportEl);
    }
    onResize();
  }

  function dispose() {
    disposed = true;
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    window.removeEventListener("resize", onResize);
    document.removeEventListener("visibilitychange", onVisibilityChange);
    viewportObserver?.disconnect();
    viewportObserver = null;
    stopARVideo();
    stopARScreenPanel();
    transformControls.detach();
    while (scene.children.length > 0) scene.remove(scene.children[0]);
    objectsMap.clear();
    lightsMap.clear();
    envTex.dispose();
    scene.environment = null;
    snapGuides.geometry.dispose();
    snapGuideMat.dispose();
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
    transformControls.setSize(0.75);
    requestRender();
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
    requestRender();
  }

  // ---------- État backend -> Three.js ----------
  let rebuilding = false;
  function updateState(state: Scene3DState) {
    if (grab) return; // pas de reconstruction pendant une prise
    if (rebuilding) return;
    if (
      lastState && lastState.revision === state.revision &&
      lastState.selected_id === state.selected_id && lastState.scene === state.scene &&
      lastState.mode === state.mode
    ) return;
    rebuilding = true;
    const previousSelectedId = selectedId;
    const nextSceneKey = String(state.scene || "default");
    const sceneChanged = nextSceneKey !== treeSceneKey;
    if (sceneChanged) loadTreeCollapsed(nextSceneKey);
    lastState = state;
    try {
      currentMode = state.mode || currentMode;
      setModeUI(state.mode || currentMode);
      const byId = new Map<number, Scene3DObject>();
      for (const o of state.objects) byId.set(o.id, o);

      const staleIds = new Set([...objectsMap.keys()].filter(id => !byId.has(id)));
      function detachKeptChildren(node: THREE.Object3D) {
        for (const child of [...node.children]) {
          const childId = child.userData?.serverId;
          if (childId !== undefined && !staleIds.has(childId)) {
            node.remove(child);
            scene.add(child);
          } else {
            detachKeptChildren(child);
          }
        }
      }
      for (const id of staleIds) {
        const node = objectsMap.get(id);
        if (!node) continue;
        let parent = node.parent;
        let staleAncestor = false;
        while (parent && parent !== scene) {
          if (staleIds.has(parent.userData?.serverId)) { staleAncestor = true; break; }
          parent = parent.parent;
        }
        if (staleAncestor) continue;
        detachKeptChildren(node);
        node.parent?.remove(node);
        disposeTree(node);
      }
      for (const id of staleIds) objectsMap.delete(id);

      const renderKey = (obj: Scene3DObject) => JSON.stringify([
        obj.kind, obj.size, obj.material, obj.model_url ?? null,
      ]);
      for (const obj of state.objects) {
        const key = renderKey(obj);
        let node = objectsMap.get(obj.id);
        if (!node || node.userData?.renderKey !== key) {
          if (node) {
            for (const child of [...node.children]) node.remove(child);
            node.parent?.remove(node);
            disposeTree(node);
          }
          const createdNode = buildMesh(obj, () => animeStyle, () => {
            if (disposed || objectsMap.get(obj.id) !== createdNode) return false;
            window.setTimeout(() => requestRender(), 0);
            return true;
          });
          node = createdNode ?? undefined;
          if (!node) continue;
          if (obj.kind !== "imported" && obj.kind !== "group") applyMeshStyle(node, animeStyle);
          node.userData.renderKey = key;
          objectsMap.set(obj.id, node);
        }
        node.name = obj.name;
        node.userData.id = obj.id;
        node.userData.kind = obj.kind;
        node.userData.serverId = obj.id;
        const basePos = vec3(obj.position);
        const baseRot: [number, number, number] = [obj.rotation[0] * RAD, obj.rotation[1] * RAD, obj.rotation[2] * RAD];
        const baseScale = vec3(obj.scale, [1, 1, 1]);
        node.userData.baseTransform = { pos: basePos, rot: baseRot, scale: baseScale };
        node.userData.animation = obj.animation ?? { kind: "none", speed: 1, amplitude: 0.25, axis: "y" };
        node.position.set(...basePos);
        node.rotation.set(...baseRot);
        node.scale.set(...baseScale);
      }
      hasAnimatedObjects = state.objects.some((o) => o.animation && o.animation.kind !== "none");
      syncLights(state.lights);

      // Reparent only when necessary; transforms and selection updates keep the existing meshes.
      const attached = new Set<number>();
      function attachObject(obj: Scene3DObject, path = new Set<number>()) {
        if (attached.has(obj.id)) return;
        const node = objectsMap.get(obj.id);
        if (!node) return;
        let host: THREE.Object3D = scene;
        const parent = obj.parent_id == null ? undefined : byId.get(obj.parent_id);
        if (parent && parent.id !== obj.id && !path.has(parent.id)) {
          const nextPath = new Set(path);
          nextPath.add(obj.id);
          attachObject(parent, nextPath);
          const parentNode = objectsMap.get(parent.id);
          if (parentNode && attached.has(parent.id)) host = parentNode;
        }
        if (node.parent !== host) host.add(node);
        attached.add(obj.id);
      }
      for (const obj of state.objects) attachObject(obj);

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
      requestRender();
    } finally {
      rebuilding = false;
    }
  }

  function setModeUI(mode: string) {
    currentMode = mode;
    document.querySelectorAll<HTMLElement>(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  }

  function setTransformMode(mode: "translate" | "rotate" | "scale") {
    transformControls.setMode(mode);
    document.querySelectorAll<HTMLElement>(".transform-btn").forEach((button) => {
      const active = button.dataset.transformMode === mode;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", String(active));
    });
    requestRender();
  }

  function frameSelection() {
    if (selectedId == null) return;
    const target = objectsMap.get(selectedId);
    if (!target) return;
    const bounds = new THREE.Box3().setFromObject(target);
    if (bounds.isEmpty()) return;
    const center = bounds.getCenter(new THREE.Vector3());
    const size = bounds.getSize(new THREE.Vector3());
    const distance = Math.max(size.length() * 1.65, 1.5);
    const offset = new THREE.Vector3(1, 0.72, 1).normalize().multiplyScalar(distance);
    controls.target.copy(center);
    camera.position.copy(center).add(offset);
    camera.lookAt(center);
    controls.update();
    requestRender();
  }

  function resetView() {
    controls.target.set(0, 0, 0);
    camera.position.set(3, 2, 4);
    camera.lookAt(0, 0, 0);
    controls.update();
    requestRender();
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
    requestRender();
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
        const anim: Scene3DAnimation = obj.animation ?? { kind: "none", speed: 1, amplitude: 0.25, axis: "y" };
        props.innerHTML = `
          <div class="prop-row"><span>Nom</span><b>${name}</b></div>
          <div class="prop-row"><span>Type</span><b>${kind}</b></div>
          <div class="prop-row"><span>ID</span><b>${obj.id}</b></div>
          <div class="prop-row"><span>Position</span><b>${pos}</b></div>
          <div class="prop-row"><span>Rotation (°)</span><b>${rot}</b></div>
          <div class="prop-row"><span>Échelle</span><b>${scl}</b></div>
          <div class="prop-row"><span>Couleur</span><b><i class="prop-swatch" style="background:${color}"></i>${rawColor ? escapeHtml(rawColor) : "–"}</b></div>
          <div class="prop-group">
            <div class="prop-row"><span>Animation</span>
              <select id="prop-anim-kind">
                <option value="none"${anim.kind === "none" ? " selected" : ""}>Aucune</option>
                <option value="rotate"${anim.kind === "rotate" ? " selected" : ""}>Rotation</option>
                <option value="bob"${anim.kind === "bob" ? " selected" : ""}>Flottement</option>
                <option value="pulse"${anim.kind === "pulse" ? " selected" : ""}>Pulsation</option>
              </select>
            </div>
            <div class="prop-row"><span>Axe</span>
              <select id="prop-anim-axis">
                <option value="x"${anim.axis === "x" ? " selected" : ""}>X</option>
                <option value="y"${anim.axis === "y" ? " selected" : ""}>Y</option>
                <option value="z"${anim.axis === "z" ? " selected" : ""}>Z</option>
              </select>
            </div>
            <div class="prop-row"><span>Vitesse</span><input id="prop-anim-speed" type="number" min="0.05" max="20" step="0.1" value="${anim.speed}" /></div>
            <div class="prop-row"><span>Amplitude</span><input id="prop-anim-amp" type="number" min="0" max="10" step="0.05" value="${anim.amplitude}" /></div>
          </div>
          <button id="btn-prop-delete" class="ghost danger small">🗑 Supprimer cet objet</button>`;
        const patchAnim = () => {
          if (!api) return;
          const kindEl = document.getElementById("prop-anim-kind") as HTMLSelectElement | null;
          const axisEl = document.getElementById("prop-anim-axis") as HTMLSelectElement | null;
          const speedEl = document.getElementById("prop-anim-speed") as HTMLInputElement | null;
          const ampEl = document.getElementById("prop-anim-amp") as HTMLInputElement | null;
          void api.patch(`/api/scene3d/objects/${obj.id}`, {
            animation: {
              kind: kindEl?.value || "none",
              axis: axisEl?.value || "y",
              speed: Number(speedEl?.value ?? 1),
              amplitude: Number(ampEl?.value ?? 0.25),
            },
          }).then(() => opts.onObjectAdded?.()).catch((e) => console.warn("animation", e));
        };
        document.getElementById("prop-anim-kind")?.addEventListener("change", patchAnim);
        document.getElementById("prop-anim-axis")?.addEventListener("change", patchAnim);
        document.getElementById("prop-anim-speed")?.addEventListener("change", patchAnim);
        document.getElementById("prop-anim-amp")?.addEventListener("change", patchAnim);
        document.getElementById("btn-prop-delete")?.addEventListener("click", () => { void deleteSelected(); });
      }
    }
    const lightsEl = document.getElementById("scene-lights");
    if (lightsEl) {
      const lights = Array.isArray(state?.lights) ? state.lights : DEFAULT_LIGHTS;
      const rows = lights.map((l) => {
        const posInputs = l.kind === "ambient" ? "" : `
          <div class="light-pos">
            <input type="number" step="0.5" data-light-axis="0" data-light-id="${l.id}" value="${l.position[0]}" title="Position X" />
            <input type="number" step="0.5" data-light-axis="1" data-light-id="${l.id}" value="${l.position[1]}" title="Position Y" />
            <input type="number" step="0.5" data-light-axis="2" data-light-id="${l.id}" value="${l.position[2]}" title="Position Z" />
          </div>`;
        return `<div class="light-item" data-light-id="${l.id}">
          <div class="light-head">
            <b>${escapeHtml(l.name)}</b>
            <span class="hier-kind">${escapeHtml(l.kind)}</span>
            <button type="button" class="danger small" data-light-del="${l.id}" title="Supprimer">✕</button>
          </div>
          <div class="prop-row">
            <input type="color" data-light-color="${l.id}" value="${/^#[0-9a-fA-F]{6}$/.test(l.color) ? l.color : "#ffffff"}" title="Couleur" />
            <input type="number" min="0" max="20" step="0.1" data-light-intensity="${l.id}" value="${l.intensity}" title="Intensité" />
          </div>${posInputs}
        </div>`;
      }).join("");
      lightsEl.innerHTML = `${rows}
        <div class="prop-row light-add-row">
          <select id="light-add-kind">
            <option value="point">Point</option>
            <option value="spot">Spot</option>
            <option value="directional">Directionnelle</option>
            <option value="ambient">Ambiante</option>
          </select>
          <button type="button" id="btn-light-add">+ Ajouter</button>
        </div>`;
      lightsEl.querySelectorAll<HTMLInputElement>("[data-light-color]").forEach((inp) => {
        inp.addEventListener("change", () => {
          const id = Number(inp.dataset.lightColor);
          if (api) void api.patch(`/api/scene3d/lights/${id}`, { color: inp.value }).then(() => opts.onObjectAdded?.());
        });
      });
      lightsEl.querySelectorAll<HTMLInputElement>("[data-light-intensity]").forEach((inp) => {
        inp.addEventListener("change", () => {
          const id = Number(inp.dataset.lightIntensity);
          if (api) void api.patch(`/api/scene3d/lights/${id}`, { intensity: Number(inp.value) }).then(() => opts.onObjectAdded?.());
        });
      });
      lightsEl.querySelectorAll<HTMLInputElement>("[data-light-axis]").forEach((inp) => {
        inp.addEventListener("change", () => {
          const id = Number(inp.dataset.lightId);
          const item = lights.find((x) => x.id === id);
          if (!item || !api) return;
          const pos: [number, number, number] = [...item.position];
          pos[Number(inp.dataset.lightAxis)] = Number(inp.value) || 0;
          void api.patch(`/api/scene3d/lights/${id}`, { position: pos }).then(() => opts.onObjectAdded?.());
        });
      });
      lightsEl.querySelectorAll<HTMLButtonElement>("[data-light-del]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const id = Number(btn.dataset.lightDel);
          if (api) void api.del(`/api/scene3d/lights/${id}`).then(() => opts.onObjectAdded?.());
        });
      });
      document.getElementById("btn-light-add")?.addEventListener("click", () => {
        const kind = (document.getElementById("light-add-kind") as HTMLSelectElement | null)?.value || "point";
        if (api) void api.post("/api/scene3d/lights", { kind, color: "#ffffff", intensity: 1.0, position: [2, 4, 2] }).then(() => opts.onObjectAdded?.());
      });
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
    const hit = raycaster.intersectObjects(pickableRoots(), true)[0];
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
  renderer.domElement.addEventListener("dblclick", (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    pointer.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -(((ev.clientY - rect.top) / rect.height) * 2 - 1));
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(pickableRoots(), true)[0];
    if (!hit) return;
    const dist = Math.min(camera.position.distanceTo(hit.point), 1.6);
    const dir = camera.position.clone().sub(hit.point).normalize();
    controls.target.copy(hit.point);
    camera.position.copy(hit.point).addScaledVector(dir, Math.max(dist, 0.35));
    controls.update();
    requestRender();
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

    const intersectables = pickableRoots();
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
    requestRender();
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
  let nav: { n: number; startPx: THREE.Vector2; startDist: number; startCamPos: THREE.Vector3; startTarget: THREE.Vector3 } | null = null;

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
    let node: THREE.Object3D | null = raycaster.intersectObjects(pickableRoots(), true)[0]?.object ?? null;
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
    clearSnapGuides();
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
    saveObjectTransform(o);
  }

  function saveObjectTransform(object: THREE.Object3D) {
    const id = object.userData.serverId;
    if (id == null || !api) return;
    object.userData.baseTransform = {
      pos: object.position.toArray(),
      rot: [object.rotation.x, object.rotation.y, object.rotation.z],
      scale: object.scale.toArray(),
    };
    void api.patch(`/api/scene3d/objects/${id}`, {
      position: object.position.toArray(),
      scale: object.scale.toArray(),
      rotation: [object.rotation.x, object.rotation.y, object.rotation.z].map(THREE.MathUtils.radToDeg),
    }).catch((e: unknown) => console.warn("sauvegarde objet", e));
  }

  function saveSelectedTransform() {
    if (selectedId == null) return;
    const object = objectsMap.get(selectedId);
    if (object) saveObjectTransform(object);
  }

  function handleHands(hands: any[], thresholds?: { enter?: number; exit?: number }) {
    const enter = Number.isFinite(thresholds?.enter) && (thresholds!.enter as number) > 0 ? (thresholds!.enter as number) : 0.28;
    const exit = Number.isFinite(thresholds?.exit) && (thresholds!.exit as number) > enter ? (thresholds!.exit as number) : Math.max(0.38, enter + 0.05);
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
      pinched[i] = !!h && h.pinch_ratio < (pinched[i] ? exit : enter);
      if (!h) continue;
      const px = toPixels(h.pointer);
      dot.style.left = `${px.x}px`;
      dot.style.top = `${px.y}px`;
      dot.style.background = pinched[i] ? "#58ffb0" : "transparent";
      if (pinched[i]) active.push(px);
    }
    if (!active.length) {
      nav = null;
      return release();
    }

    const two = active.length === 2;
    const mid = two ? active[0].clone().add(active[1]).multiplyScalar(0.5) : active[0];
    const d = two ? active[1].clone().sub(active[0]) : new THREE.Vector2();
    const dist = Math.max(d.length(), 30);
    const angle = Math.atan2(-d.y, d.x);

    if (!grab || grab.n !== active.length) {
      let obj = grab?.obj ?? objectAt(mid);
      if (!obj && two && !grab) obj = objectAt(active[0]) ?? objectAt(active[1]);
      if (!obj) {
        if (currentMode === "ar_cam") return;
        if (!nav || nav.n !== active.length) {
          nav = {
            n: active.length,
            startPx: mid.clone(),
            startDist: dist,
            startCamPos: camera.position.clone(),
            startTarget: controls.target.clone(),
          };
          return;
        }
        const dx = mid.x - nav.startPx.x;
        const dy = mid.y - nav.startPx.y;
        const baseOffset = nav.startCamPos.clone().sub(nav.startTarget);
        if (nav.n === 1) {
          const sph = new THREE.Spherical().setFromVector3(baseOffset);
          sph.theta -= dx * 0.0065;
          sph.phi = THREE.MathUtils.clamp(sph.phi - dy * 0.0065, 0.08, Math.PI - 0.08);
          baseOffset.setFromSpherical(sph);
          camera.position.copy(nav.startTarget).add(baseOffset);
          controls.target.copy(nav.startTarget);
          camera.lookAt(controls.target);
          requestRender();
          return;
        }
        const baseRadius = Math.max(baseOffset.length(), controls.minDistance);
        const nextRadius = THREE.MathUtils.clamp(baseRadius * (nav.startDist / dist), controls.minDistance, controls.maxDistance);
        const dir = baseOffset.clone().normalize();
        const right = new THREE.Vector3().crossVectors(camera.up, dir).normalize();
        const up = new THREE.Vector3().crossVectors(dir, right).normalize();
        const panScale = nextRadius * 0.0018;
        const panOffset = right.multiplyScalar(-dx * panScale).addScaledVector(up, dy * panScale);
        controls.target.copy(nav.startTarget).add(panOffset);
        camera.position.copy(controls.target).addScaledVector(dir, nextRadius);
        camera.lookAt(controls.target);
        requestRender();
        return;
      }
      nav = null;
      if (!grab) selectObject(obj.userData.serverId);
      grab = { n: active.length, obj, pos: obj.position.clone(), scale: obj.scale.clone(), rotZ: obj.rotation.z, hit: pointOnPlane(mid, obj.position), dist, angle, lastPx: mid.clone() };
      return;
    }
    grab.lastPx = mid.clone();
    const o = grab.obj;
    o.position.copy(grab.pos).add(pointOnPlane(mid, grab.pos).sub(grab.hit));
    if (two) {
      clearSnapGuides();
      o.scale.copy(grab.scale).multiplyScalar(THREE.MathUtils.clamp(dist / grab.dist, 0.2, 5));
      o.rotation.z = grab.rotZ + angle - grab.angle;
    } else {
      applySnap(o);
    }
    requestRender();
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
    requestRender();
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
  function requestRender() {
    if (disposed || rafId) return;
    rafId = requestAnimationFrame(animate);
  }

  function onVisibilityChange() {
    if (!document.hidden) requestRender();
  }

  function animate() {
    rafId = 0;
    if (disposed || document.hidden || viewportEl.offsetParent === null) return;
    if (hasAnimatedObjects) {
      const t = performance.now() / 1000;
      for (const [id, node] of objectsMap) {
        if ((grab && grab.obj === node) || (isDraggingTransform && id === selectedId)) continue;
        const anim: Scene3DAnimation | undefined = node.userData?.animation;
        const base = node.userData?.baseTransform as { pos: [number, number, number]; rot: [number, number, number]; scale: [number, number, number] } | undefined;
        if (!anim || !base || anim.kind === "none") continue;
        const ax = anim.axis === "x" ? 0 : anim.axis === "z" ? 2 : 1;
        if (anim.kind === "rotate") {
          node.rotation.set(
            base.rot[0] + (ax === 0 ? t * anim.speed : 0),
            base.rot[1] + (ax === 1 ? t * anim.speed : 0),
            base.rot[2] + (ax === 2 ? t * anim.speed : 0),
          );
        } else if (anim.kind === "bob") {
          const offset = Math.sin(t * anim.speed) * anim.amplitude;
          node.position.set(
            base.pos[0] + (ax === 0 ? offset : 0),
            base.pos[1] + (ax === 1 ? offset : 0),
            base.pos[2] + (ax === 2 ? offset : 0),
          );
        } else if (anim.kind === "pulse") {
          const factor = Math.max(0.05, 1 + Math.sin(t * anim.speed) * anim.amplitude);
          node.scale.set(base.scale[0] * factor, base.scale[1] * factor, base.scale[2] * factor);
        }
      }
    }
    const controlsMoving = controls.update();
    transformControls.update();
    renderer.render(scene, camera);
    if (controlsMoving || hasAnimatedObjects || currentMode === "ar_cam" || currentMode === "ar_screen") requestRender();
  }

  function setAnimeStyle(enabled: boolean) {
    animeStyle = Boolean(enabled);
    renderer.shadowMap.enabled = !animeStyle;
    renderer.toneMappingExposure = animeStyle ? 1.22 : 1.12;
    for (const node of objectsMap.values()) applyMeshStyle(node, animeStyle);
    requestRender();
  }

  function setSnapEnabled(enabled: boolean) {
    snapEnabled = Boolean(enabled);
    if (!snapEnabled) clearSnapGuides();
    requestRender();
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
    getSelectedId,
    setTransformMode,
    frameSelection,
    resetView,
    setAnimeStyle,
    setSnapEnabled,
  };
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
