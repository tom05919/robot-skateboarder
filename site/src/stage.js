// Draws robots and boards. One hidden WebGL renderer serves every picture on the page, and each picture is an ordinary canvas.
import * as THREE from "three";
import { kinematics } from "./body.js";
import { Fisheye } from "./fisheye.js";
import { sky, Spot } from "./spot.js";

const HAZE = 0xd3d5cf;
// In the order of the paints in tools/shapes.py: stained ply, grip, maple, metal, steel, wheel, robot shell, robot dark, rubber, and the print.
const PAINTS = [
  { color: 0xc0171b, roughness: 0.42 }, { color: 0x1b1e21, roughness: 0.95 }, { color: 0xd8a46a, roughness: 0.6 }, { color: 0xaab2b7, roughness: 0.35, metalness: 0.7 },
  { color: 0x4c545a, roughness: 0.4, metalness: 0.7 }, { color: 0xf5e2b6, roughness: 0.5 }, { color: 0xf3f5f5, roughness: 0.45 }, { color: 0x24292d, roughness: 0.55 }, { color: 0xf0600f, roughness: 0.7 },
  { color: 0xc4c8cc, roughness: 0.45 }];  // Darker than white, or the flash washes the picture out.

let shapes, renderer, lens;

export async function loadShapes(base) {
  const [facts, bytes, print] = await Promise.all([fetch(`${base}shapes.json`).then((r) => r.json()), fetch(`${base}shapes.bin`).then((r) => r.arrayBuffer()), new THREE.TextureLoader().loadAsync(`${base}deck.webp`)]);
  print.colorSpace = THREE.SRGBColorSpace;
  print.flipY = false;
  print.anisotropy = 8;
  PAINTS.at(-1).map = print;
  shapes = { tree: facts.tree, meshes: facts.meshes.map((m) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Int16Array(bytes, m.pos, m.corners * 3), 3, true));
    g.setAttribute("normal", new THREE.BufferAttribute(new Int8Array(bytes, m.nor, m.corners * 4).filter((_, i) => i % 4 < 3), 3, true));
    if (m.uv !== undefined) g.setAttribute("uv", new THREE.BufferAttribute(new Uint16Array(bytes, m.uv, m.corners * 2), 2, true));
    g.setIndex(new THREE.BufferAttribute(new Uint16Array(bytes, m.index, m.count), 1));
    return { ...m, geometry: g, board: facts.tree[m.body].board };
  }) };
  // The G1 shell has openings around the sensors. Give them a dark interior in close-ups.
  const visor = new THREE.SphereGeometry(1, 32, 24).scale(.066, .07, .078).translate(.008, 0, .403);
  shapes.meshes.push({ geometry: visor, body: facts.tree.findIndex(b => b.name === "torso_link"), scale: 1, paint: 7 });
}

const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), P = new THREE.Vector3(), S = new THREE.Vector3();

// Up to `count` robots, each with its board.
export class Riders {
  constructor(scene, count, ghost) {
    this.count = count;
    this.pos = new Float64Array(shapes.tree.length * 3);
    this.quat = new Float64Array(shapes.tree.length * 4);
    this.group = new THREE.Group();
    this.paints = PAINTS.map((p) => (ghost ? new THREE.MeshBasicMaterial({ color: ghost, transparent: true, opacity: 0.5, depthWrite: false }) : new THREE.MeshStandardMaterial(p)));
    this.boardPaints = ghost ? this.paints : PAINTS.map((p) => new THREE.MeshStandardMaterial({ ...p, transparent: true }));
    this.meshes = shapes.meshes.map((m) => {
      const mesh = new THREE.InstancedMesh(m.geometry, (m.board ? this.boardPaints : this.paints)[m.paint], count);
      mesh.castShadow = mesh.receiveShadow = !ghost;
      mesh.frustumCulled = false;
      mesh.userData = m;
      this.group.add(mesh);
      return mesh;
    });
    scene.add(this.group);
    for (let i = 0; i < count; i++) this.hide(i);
  }

  place(i, q, shift = [0, 0]) {
    kinematics(shapes.tree, q, this.pos, this.quat);
    for (const mesh of this.meshes) {
      const { body: b, scale } = mesh.userData;
      P.set(this.pos[3 * b] + shift[0], this.pos[3 * b + 1] + shift[1], this.pos[3 * b + 2]);
      Q.set(this.quat[4 * b + 1], this.quat[4 * b + 2], this.quat[4 * b + 3], this.quat[4 * b]);
      mesh.setMatrixAt(i, M.compose(P, Q, S.setScalar(scale)));
      mesh.instanceMatrix.needsUpdate = true;
    }
  }

  hide(i) {
    for (const mesh of this.meshes) {
      mesh.setMatrixAt(i, M.makeScale(0, 0, 0));
      mesh.instanceMatrix.needsUpdate = true;
    }
  }

  // 1 shows the boards, 0 leaves only what the robot knows.
  boards(share) {
    for (const p of this.boardPaints) p.opacity = share;
    for (const mesh of this.meshes) if (mesh.userData.board) mesh.visible = share > 0.01, mesh.castShadow = share > 0.5;
  }
}

// A picture on the page: its own scene and camera, drawn into the given canvas.
export class Picture {
  // A plain picture has no yard. The robots stand on the page itself, with only their shadows.
  constructor(canvas, { shadow = 6, plain = false, flash } = {}) {
    this.plain = plain;
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.scene = new THREE.Scene();
    if (!plain) {
      this.scene.background = sky("#659ccf", "#edf2f1");
      this.scene.fog = new THREE.Fog(HAZE, 14, 78);
    }
    this.camera = new THREE.PerspectiveCamera(24, 1, 0.1, 120);
    this.camera.up.set(0, 0, 1);
    if (plain) {
      const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.ShadowMaterial({ color: 0x1a2226, opacity: 0.26 }));
      ground.receiveShadow = true;
      this.scene.add(ground);
    } else this.spot = new Spot(this.scene);
    // One hard light, like a flash beside the camera, a low sun on the school, and enough sky to see into the shadows.
    this.flash = flash ?? new THREE.DirectionalLight(0xfffaf0, plain ? 1.9 : 2.5);
    this.flash.castShadow = true;
    this.flash.shadow.mapSize.set(2048, 2048);
    if (this.flash.isDirectionalLight) Object.assign(this.flash.shadow.camera, { left: -shadow, right: shadow, top: shadow, bottom: -shadow, near: 1, far: 40 });
    this.flash.shadow.bias = -0.0004;
    this.flash.shadow.normalBias = 0.012;
    this.fill = new THREE.DirectionalLight(0xffffff, plain ? 0.55 : 0.85);  // Low, from the camera, so the underside of a flipping board is not lost.
    this.fill.position.set(0.5, -8, 0.6);
    this.ambient = new THREE.HemisphereLight(0xe4eaec, plain ? 0x5d6769 : 0x7d8482, plain ? 1.05 : 1.35);
    this.scene.add(this.fill, this.flash, this.flash.target, this.ambient);
    this.light([0, 0]);
  }

  light([x, y], from = [-3.4, -6.5, 6.4]) {
    this.flash.position.set(x + from[0], y + from[1], from[2]);
    this.flash.target.position.set(x, y, 0.3);
  }

  look(at, { distance, height, angle = -90, fov = 24, aim = 0.62 }) {
    const a = (angle * Math.PI) / 180;
    this.camera.fov = fov;
    this.camera.position.set(at[0] + distance * Math.cos(a), at[1] + distance * Math.sin(a), height);
    this.camera.lookAt(at[0], at[1], aim);
  }

  draw(minScale = 1, bend = 0) {
    const { canvas } = this, scale = Math.min(Math.max(minScale, devicePixelRatio), 2), w = Math.round(canvas.clientWidth * scale), h = Math.round(canvas.clientHeight * scale);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
    if (!renderer) {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFShadowMap;
      renderer.toneMapping = THREE.NeutralToneMapping;
      renderer.setPixelRatio(1);
    }
    if (renderer.domElement.width !== w || renderer.domElement.height !== h) renderer.setSize(w, h, false);
    renderer.setClearColor(0, 0);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.lens) {
      this.lens.draw(renderer, this.scene, this.camera, w, h);
    } else if (bend) {
      lens ??= new Fisheye(renderer);
      lens.draw(renderer, this.scene, this.camera, bend, w, h);
    } else renderer.render(this.scene, this.camera);
    this.context.clearRect(0, 0, w, h);
    this.context.drawImage(renderer.domElement, 0, 0);
  }
}
