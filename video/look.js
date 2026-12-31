// The website cover's look: blue hour, one hard flash beside the lens, and concrete.
import * as THREE from "three";
import { EquidistantLens } from "@site/fisheye.js";
import { sky } from "@site/spot.js";
import { Picture, Riders } from "@site/stage.js";
import { flight } from "@site/stairs.js";

// How many times larger than the film to draw, before shrinking it. Smooths every edge.
export const FINE = +(new URLSearchParams(location.search).get("fine") ?? 1);

export const COLORS = { paper: "#f8f7f1", ink: "#141515", blue: "#204efa" };

export class Night {
  constructor(canvas, riders = 12) {
    this.flash = new THREE.SpotLight(0xfffaf1, 1, 0, 1.4, .42, 1.7);
    const p = this.picture = new Picture(canvas, { flash: this.flash });
    for (const lines of p.spot.marks) lines.visible = false;
    p.scene.background = sky("#091c46", "#b6c5e6", "#3366b2");
    p.scene.fog.color.set(0x758cbb);
    p.fill.position.set(4, 5, 3);
    p.fill.color.set(0x8cbaff);
    p.fill.intensity = 1.8;
    p.ambient.color.set(0x82aaff);
    p.ambient.groundColor.set(0x4a5571);
    p.ambient.intensity = .85;
    this.flash.shadow.camera.near = .08;
    this.flash.shadow.camera.far = 30;
    this.flash.shadow.mapSize.set(4096, 4096);
    this.lens = new EquidistantLens();
    // The website keeps this small enough for a phone. A film can take its time.
    const { target } = this.lens, size = target.setSize.bind(target);
    target.texture.generateMipmaps = true;
    target.texture.minFilter = THREE.LinearMipmapLinearFilter;
    target.setSize = () => size(FINE > 1 ? 2560 : 1024, FINE > 1 ? 2560 : 1024);
    const concrete = p.spot.concrete;
    concrete.map = concrete.map.clone();
    concrete.map.wrapS = THREE.RepeatWrapping;
    concrete.map.repeat.x = 18;
    // Narrow, and moved toward the school, so that a camera on the ground can sit right beside the steps.
    this.steps = [1, 2, 3].map((n) => Object.assign(flight(n, concrete, 26, 1.6), { visible: false }));
    for (const s of this.steps) s.position.y = 1.12, p.scene.add(s);
    // For the crowd: one very wide set of steps in an open yard, with the school far behind.
    this.open = new THREE.Group();
    const yard = p.spot.group.children[0].children[0].material, map = yard.map.clone(), long = concrete.clone();
    map.repeat.multiplyScalar(180 / 26);
    long.map = concrete.map.clone();
    long.map.repeat.set(18, 40);
    long.map.wrapT = THREE.RepeatWrapping;
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(180, 180), new THREE.MeshStandardMaterial({ map, roughness: .97 })), wide = flight(3, long, 60, 60);
    ground.receiveShadow = true;
    ground.position.y = wide.position.y = 50;
    this.flood = new THREE.DirectionalLight(0xfff6e6, 3.1);  // One flash cannot reach the back row. High, so the treads are bright and the risers dark.
    this.flood.position.set(-7, 2, 22);
    this.flood.target.position.set(-1, 12, 0);
    this.flood.castShadow = true;
    this.flood.shadow.mapSize.set(8192, 8192);
    Object.assign(this.flood.shadow.camera, { left: -26, right: 26, top: 26, bottom: -26, near: 1, far: 60 });
    this.flood.shadow.normalBias = .02;
    this.open.add(this.flood.target);
    this.open.add(ground, wide, this.flood);
    p.scene.add(this.open);
    this.riders = new Riders(p.scene, riders);
    this.riders.boardPaints[9].color.set(0xffffff);
  }

  // Put `poses` on screen beside `stairs` steps, and point the camera.
  shoot({ poses, stairs = 0, camera, target, fov = 40, fisheye = false, flash = 10, board = 1, roll = 0, open = false }) {
    const { picture: p, riders } = this;
    this.steps.forEach((s, i) => (s.visible = !open && i + 1 === stairs));
    this.open.visible = open;
    poses.forEach((q, i) => riders.place(i, q));
    for (const m of riders.meshes) m.count = poses.length;
    riders.boards(board);
    p.spot.follow(camera[0]);
    p.spot.group.position.y = open ? 82 : 0;
    p.lens = fisheye ? this.lens : null;
    p.camera.fov = fov;
    p.camera.up.set(0, Math.sin(roll), Math.cos(roll));
    p.camera.position.set(...camera);
    p.camera.lookAt(...target);
    p.camera.updateMatrixWorld();
    // Held higher the further back it is, or it would burn out the ground right in front of the lens.
    const away = Math.hypot(...camera.map((x, i) => x - target[i]));
    this.flash.position.copy(p.camera.position).add(new THREE.Vector3(-.18, 0, .32 + .75 * Math.max(0, away - .9)));
    this.flash.target.position.set(target[0], target[1], target[2] + .15);
    this.flash.intensity = .62 * flash * Math.max(1, away) ** this.flash.decay;  // As bright on the rider from far away.
    p.draw(FINE);
  }
}

// Ink on paper: what the policy imagined.
export class Sketch {
  constructor(canvas, riders = 9) {
    const p = this.picture = new Picture(canvas, { plain: true, shadow: 6 });
    this.line = new THREE.LineBasicMaterial({ color: COLORS.blue });
    this.steps = new THREE.Group();
    for (const s of flight(3, new THREE.MeshBasicMaterial({ color: COLORS.paper, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }), 14, .75).children.slice()) {
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(s.geometry), this.line);
      edges.position.copy(s.position);
      this.steps.add(s, edges);
    }
    p.scene.add(this.steps);
    this.ghosts = new Riders(p.scene, riders, 0x204efa);
    this.real = new Riders(p.scene, 1);
    this.ghosts.paints.forEach((m) => (m.opacity = .42));
  }

  shoot({ ghosts, real, camera, target, fov }) {
    const { picture: p } = this;
    ghosts.forEach((q, i) => this.ghosts.place(i, q));
    for (const m of this.ghosts.meshes) m.count = ghosts.length;
    if (real) this.real.place(0, real);
    for (const m of this.real.meshes) m.count = real ? 1 : 0;
    p.camera.fov = fov;
    p.camera.position.set(...camera);
    p.camera.lookAt(...target);
    p.light([target[0], target[1]]);
    p.draw(FINE);
  }
}
