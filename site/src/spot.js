// A schoolyard behind the robot, after Wallenberg's big four in San Francisco: four wide tiers, 4 feet 4.8 inches in all, over about 22 and a half feet.
// Modelled from the published measurements, not from anyone's picture. It repeats every PERIOD metres, so a robot can roll past it forever.
import * as THREE from "three";

export const PERIOD = 26;
const TIERS = 4, RISE = 1.34 / TIERS, DEPTH = 6.86 / TIERS, FRONT = 3.3, WIDE = 17, TOP = FRONT + TIERS * DEPTH, WALL = TOP + 24, TALL = 3.3;

const random = (seed) => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

function paint(width, height, draw, repeat) {
  const c = Object.assign(document.createElement("canvas"), { width, height });
  draw(c.getContext("2d"), width, height);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  if (repeat) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(...repeat);
  }
  return t;
}

function speckle(x, w, h, count, dark, r) {
  for (let i = 0; i < count; i++) {
    x.fillStyle = r() < dark ? `rgba(10,12,14,${0.05 + 0.16 * r()})` : `rgba(255,255,255,${0.03 + 0.1 * r()})`;
    const s = 0.5 + 1.7 * r() ** 2;
    x.fillRect(r() * w, r() * h, s, s);
  }
}

const asphalt = () => paint(1024, 1024, (x, w, h) => {
  const r = random(11);
  x.fillStyle = "#727b80";
  x.fillRect(0, 0, w, h);
  speckle(x, w, h, 24000, 0.55, r);
  x.strokeStyle = "rgba(16,19,21,.5)";
  for (let k = 0; k < 5; k++) {  // Cracks, some filled with tar.
    let px = r() * w, py = r() * h, a = r() * 6.28;
    x.lineWidth = r() < 0.4 ? 5 : 1.4;
    x.beginPath();
    x.moveTo(px, py);
    for (let i = 0; i < 26; i++) (a += (r() - 0.5) * 0.9), (px += 16 * Math.cos(a)), (py += 16 * Math.sin(a)), x.lineTo(px, py);
    x.stroke();
  }
});

const concrete = (base) => paint(512, 128, (x, w, h) => {
  const r = random(5);
  x.fillStyle = base;
  x.fillRect(0, 0, w, h);
  speckle(x, w, h, 5200, 0.6, r);
  for (let i = 0; i < 9; i++) {  // Rain streaks.
    x.fillStyle = `rgba(20,24,26,${0.03 + 0.05 * r()})`;
    x.fillRect(r() * w, 0, 3 + 14 * r(), h);
  }
}, [1, 1]);

const lip = () => paint(1024, 64, (x, w, h) => {
  const r = random(3);
  x.fillStyle = "#b9bdb9";
  x.fillRect(0, 0, w, h);
  speckle(x, w, h, 3000, 0.5, r);
  for (let i = 0; i < 46; i++) {  // Years of wax and trucks.
    const at = w * (0.5 + (r() - 0.5) * (r() < 0.7 ? 0.5 : 1)), long = 20 + 120 * r();
    x.fillStyle = `rgba(14,16,18,${0.12 + 0.4 * r()})`;
    x.fillRect(at, r() * h * 0.6, long, 2 + 9 * r());
  }
});

const facade = () => paint(1040, 206, (x, w, h) => {
  const r = random(9), bays = 8, floors = 1, bay = w / bays, high = h / floors;
  x.fillStyle = "#d9cfb8";
  x.fillRect(0, 0, w, h);
  speckle(x, w, h, 2600, 0.5, r);
  for (let f = 0; f < floors; f++) {
    x.fillStyle = "#b9ac90";
    x.fillRect(0, f * high + high - 16, w, 10);
    for (let b = 0; b < bays; b++) {
      const left = b * bay + 14, top = f * high + 34, wide = bay - 28, tall = high - 86;
      x.fillStyle = "#8d8674";
      x.fillRect(left - 4, top - 4, wide + 8, tall + 8);
      for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) {
        const shade = 52 + Math.round(34 * r());
        x.fillStyle = r() < 0.14 ? "#c9c3b0" : `rgb(${shade},${shade + 7},${shade + 9})`;  // A few blinds are down.
        x.fillRect(left + (i * wide) / 4 + 1.5, top + (j * tall) / 3 + 1.5, wide / 4 - 3, tall / 3 - 3);
      }
    }
  }
});

const lines = () => paint(1040, 320, (x, w, h) => {  // Worn court markings on the yard.
  const r = random(21);
  x.strokeStyle = "rgba(233,229,214,.8)";
  x.lineWidth = 3.2;
  x.strokeRect(120, 40, 420, 240);
  x.beginPath();
  x.arc(330, 160, 62, 0, 6.3);
  x.moveTo(330, 40);
  x.lineTo(330, 280);
  x.stroke();
  x.strokeStyle = "rgba(214,164,62,.85)";
  x.strokeRect(690, 90, 130, 130);
  x.beginPath();
  x.moveTo(755, 90), x.lineTo(755, 220), x.moveTo(690, 155), x.lineTo(820, 155);
  x.stroke();
  x.globalCompositeOperation = "destination-out";
  for (let i = 0; i < 9000; i++) x.fillStyle = `rgba(0,0,0,${0.25 + 0.6 * r()})`, x.fillRect(r() * w, r() * h, 1 + 2.6 * r(), 1 + 2 * r());
});

const mesh = () => paint(64, 64, (x, w, h) => {
  x.strokeStyle = "rgba(74,82,86,.75)";
  x.lineWidth = 3;
  x.beginPath();
  x.moveTo(0, h / 2), x.lineTo(w / 2, 0), x.lineTo(w, h / 2), x.lineTo(w / 2, h), x.closePath();
  x.stroke();
}, [PERIOD * 5, 11]);

export function sky(top, bottom, middle) {
  return paint(4, 256, (x, w, h) => {
    const g = x.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, top);
    if (middle) g.addColorStop(.32, middle);
    g.addColorStop(0.62, bottom);
    x.fillStyle = g;
    x.fillRect(0, 0, w, h);
  });
}

let made;
function parts() {
  if (made) return made;
  const flat = (map, more) => new THREE.MeshStandardMaterial({ map, roughness: 0.94, ...more });
  const step = concrete("#757d80"), upper = concrete("#8a9192"), tread = concrete("#b3b7b3");
  return (made = { asphalt: asphalt(), step: [2, 2, 2, 2, 4, 4].map((f) => flat(f === 4 ? tread : step)), upper: [2, 2, 2, 2, 4, 4].map((f) => flat(f === 4 ? tread : upper)), lip: flat(lip()), wall: flat(facade()), roof: new THREE.MeshStandardMaterial({ color: 0x9c927c, roughness: 0.9 }),
    lines: flat(lines(), { transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 }), rail: new THREE.MeshStandardMaterial({ color: 0x555d61, roughness: 0.5, metalness: 0.4 }),
    fence: new THREE.MeshStandardMaterial({ map: mesh(), transparent: true, side: THREE.DoubleSide, roughness: 0.7 }) });
}

export class Spot {
  constructor(scene) {
    const m = parts();
    this.group = new THREE.Group();
    this.concrete = m.upper[0].clone();
    this.marks = [];  // The painted court lines, which can be left out where words go on the ground.
    const map = m.asphalt.clone();
    map.wrapS = map.wrapT = THREE.RepeatWrapping;
    map.repeat.set(PERIOD / 5.2, PERIOD / 5.2);
    const box = (one, w, d, h, x, y, z, material) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, d, h), material);
      mesh.position.set(x, y, z);
      mesh.castShadow = mesh.receiveShadow = true;
      one.add(mesh);
      return mesh;
    };
    for (let k = -2; k <= 2; k++) {
      const one = new THREE.Group();
      one.position.x = k * PERIOD;
      const yard = new THREE.Mesh(new THREE.PlaneGeometry(PERIOD, PERIOD), new THREE.MeshStandardMaterial({ map, roughness: 0.97 }));
      yard.receiveShadow = true;
      one.add(yard);
      const marks = new THREE.Mesh(new THREE.PlaneGeometry(PERIOD, PERIOD * 320 / 1040), m.lines);
      marks.position.set(0, -2.6, 0.002);
      marks.receiveShadow = true;
      one.add(marks);
      this.marks.push(marks);
      for (let i = 0; i < TIERS; i++) {
        const front = FRONT + i * DEPTH, high = RISE * (i + 1);
        box(one, WIDE, DEPTH, high, -3, front + DEPTH / 2, high / 2, m.step);
        box(one, WIDE, 0.17, 0.12, -3, front + 0.075, high - 0.052, m.lip);
      }
      // The stairway beside it, with a rail on each side.
      const stairs = PERIOD - WIDE, middle = -3 + WIDE / 2 + stairs / 2, steps = TIERS * 2;
      for (let i = 0; i < steps; i++) box(one, stairs - 0.6, 0.36, (1.34 * (i + 1)) / steps, middle, FRONT + 2.2 + i * 0.34, (1.34 * (i + 1)) / steps / 2, m.upper);
      box(one, stairs, TOP - FRONT - 2.2 - steps * 0.34 + 0.4, 1.34, middle, (TOP + FRONT + 2.2 + steps * 0.34) / 2, 0.67, m.upper);
      for (const side of [-1, 1]) {
        box(one, 0.3, TOP - FRONT - 1.4, 1.5, middle + side * (stairs / 2 - 0.15), (TOP + FRONT + 1.4) / 2, 0.75, m.step);
        const from = new THREE.Vector3(middle + side * 1.2, FRONT + 2.1, 0.95), to = new THREE.Vector3(middle + side * 1.2, FRONT + 2.2 + steps * 0.34, 2.3), rail = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.028, from.distanceTo(to), 10), m.rail);
        rail.position.copy(from).lerp(to, 0.5);
        rail.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), to.clone().sub(from).normalize());
        rail.castShadow = true;
        one.add(rail);
        for (const [p, low] of [[from, 0], [to, 1.34]]) box(one, 0.05, 0.05, p.z - low, p.x, p.y, (p.z + low) / 2, m.rail);
      }
      box(one, PERIOD, WALL - TOP + 1, 1.34, 0, (WALL + TOP + 1) / 2, 0.67, m.upper);
      const wall = new THREE.Mesh(new THREE.PlaneGeometry(PERIOD, TALL), m.wall);
      wall.rotation.x = Math.PI / 2;
      wall.position.set(0, WALL, 1.34 + TALL / 2);
      one.add(wall);
      box(one, PERIOD, 1.4, 0.34, 0, WALL + 0.3, 1.34 + TALL + 0.1, m.roof);
      // A chain-link fence along the top, so there is something between the yard and the school.
      const fence = new THREE.Mesh(new THREE.PlaneGeometry(PERIOD, 2.2), m.fence);
      fence.rotation.x = Math.PI / 2;
      fence.position.set(0, WALL - 9, 1.34 + 1.1);
      one.add(fence);
      for (let i = 0; i < 9; i++) box(one, 0.06, 0.06, 2.3, (i - 4) * (PERIOD / 9), WALL - 9, 1.34 + 1.15, m.rail);
      box(one, PERIOD, 0.05, 0.05, 0, WALL - 9, 1.34 + 2.25, m.rail);
      this.group.add(one);
    }
    scene.add(this.group);
  }

  // Keep the yard under whoever is at x.
  follow(x) {
    this.group.position.x = Math.round(x / PERIOD) * PERIOD;
  }
}
