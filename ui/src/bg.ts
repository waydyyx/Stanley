import * as THREE from "three";

export interface BackgroundHandle {
  setMenuOpen(open: boolean): void;
  setPinch(active: boolean): void;
  setTheme(theme: string): void;
  setPaused(paused: boolean): void;
}

/** Décor 3D sobre : icosaèdre filaire + particules, réactif à l'état du menu. */
export function initBackground(canvas: HTMLCanvasElement): BackgroundHandle {
  const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: "low-power" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1));

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
  camera.position.set(0, 0, 7.5);

  const group = new THREE.Group();
  scene.add(group);

  const outerGeo = new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(2.25, 1));
  const outer = new THREE.LineSegments(
    outerGeo,
    new THREE.LineBasicMaterial({ color: 0xbab64a, transparent: true, opacity: 0.12 }),
  );
  group.add(outer);

  const inner = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1.35, 1),
    new THREE.MeshBasicMaterial({ color: 0x494722, transparent: true, opacity: 0.12, wireframe: true }),
  );
  group.add(inner);

  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(2.7, 0.006, 6, 140),
    new THREE.MeshBasicMaterial({ color: 0xc4c04f, transparent: true, opacity: 0.14 }),
  );
  ring.rotation.x = Math.PI / 2.25;
  group.add(ring);

  // Particules
  const count = 260;
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const r = 3.2 + Math.random() * 7.5;
    const theta = Math.random() * Math.PI * 2;
    const phi = Math.acos(2 * Math.random() - 1);
    positions[i * 3] = r * Math.sin(phi) * Math.cos(theta);
    positions[i * 3 + 1] = r * Math.sin(phi) * Math.sin(theta) * 0.7;
    positions[i * 3 + 2] = r * Math.cos(phi) * 0.6 - 2;
  }
  const pGeo = new THREE.BufferGeometry();
  pGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  const particles = new THREE.Points(
    pGeo,
    new THREE.PointsMaterial({ color: 0xaaa64b, size: 0.035, transparent: true, opacity: 0.28 }),
  );
  scene.add(particles);

  let menuOpen = false;
  let pinchActive = false;
  let paused = false;
  let pinchEnergy = 0;
  let accentColor = 0xbab64a;
  let pulseColor = 0xd4d05f;

  const resize = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  resize();
  window.addEventListener("resize", resize);

  let last = performance.now();
  // Si le GPU perd le contexte, on masque le décor au lieu de laisser un écran noir.
  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); canvas.style.display = "none"; });
  canvas.addEventListener("webglcontextrestored", () => { canvas.style.display = ""; });
  const animate = (now: number) => {
    // 30 images/s maximum, rien quand la fenêtre est masquée ou qu'une page couvre la scène.
    if (paused || document.hidden || now - last < 32) { requestAnimationFrame(animate); return; }
    const dt = Math.min((now - last) / 1000, 0.05);
    last = now;

    pinchEnergy += ((pinchActive ? 1 : 0) - pinchEnergy) * Math.min(1, dt * 10);
    const speed = menuOpen ? 0.28 : 0.055;
    group.rotation.y += dt * speed;
    group.rotation.x = Math.sin(now / 9000) * 0.18;
    ring.rotation.z += dt * (0.08 + pinchEnergy * 0.9);
    particles.rotation.y -= dt * 0.012;

    const targetScale = 1 + pinchEnergy * 0.07 + (menuOpen ? 0.03 : 0);
    const s = group.scale.x + (targetScale - group.scale.x) * Math.min(1, dt * 6);
    group.scale.setScalar(s);

    const mat = outer.material as THREE.LineBasicMaterial;
    mat.opacity = 0.10 + (menuOpen ? 0.06 : 0) + pinchEnergy * 0.10;
    mat.color.setHex(pinchEnergy > 0.5 ? pulseColor : accentColor);

    renderer.render(scene, camera);
    requestAnimationFrame(animate);
  };
  requestAnimationFrame(animate);

  return {
    setMenuOpen(open: boolean) {
      menuOpen = open;
    },
    setPinch(active: boolean) {
      pinchActive = active;
    },
    setPaused(value: boolean) {
      paused = value;
    },
    setTheme(theme: string) {
      const bpsr = theme === "bpsr";
      accentColor = bpsr ? 0x78aeda : 0xbab64a;
      pulseColor = bpsr ? 0xa2d0f4 : 0xd4d05f;
      outer.material.color.setHex(accentColor);
      inner.material.color.setHex(bpsr ? 0x27405a : 0x494722);
      ring.material.color.setHex(bpsr ? 0x6d9fc7 : 0xc4c04f);
      particles.material.color.setHex(bpsr ? 0x91b9d8 : 0xaaa64b);
    },
  };
}
