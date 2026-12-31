// The website cover's look: blue hour, one hard flash beside the lens, and concrete.
import * as THREE from "three";
import { EquidistantLens } from "@site/fisheye.js";
import { sky } from "@site/spot.js";
import { Picture, Riders } from "@site/stage.js";
import { flight } from "@site/stairs.js";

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
    const concrete = p.spot.concrete;
    concrete.map = concrete.map.clone();
    concrete.map.wrapS = THREE.RepeatWrapping;
    concrete.map.repeat.x = 18;
    // Narrow, and moved toward the school, so that a camera on the ground can sit right beside the steps.
    this.steps = [1, 2, 3].map((n) => Object.assign(flight(n, concrete, 26, 1.6), { visible: false }));
    for (const s of this.steps) s.position.y = 1.12, p.scene.add(s);
    this.riders = new Riders(p.scene, riders);
    this.riders.boardPaints[9].color.set(0xffffff);
  }

  // Steps wide enough for a crowd. Any other shot puts the narrow ones back.
  wide() {
    this.broad = true;
  }

  // Put `poses` on screen beside `stairs` steps, and point the camera.
  shoot({ poses, stairs = 0, camera, target, fov = 40, fisheye = false, flash = 10, board = 1, scale = 1, roll = 0 }) {
    const { picture: p, riders } = this;
    this.steps.forEach((s, i) => ((s.visible = i + 1 === stairs), (s.scale.y = this.broad ? 9 : 1), (s.position.y = this.broad ? 8 : 1.12)));
    this.broad = false;
    poses.forEach((q, i) => riders.place(i, q));
    for (const m of riders.meshes) m.count = poses.length;
    riders.boards(board);
    p.spot.follow(camera[0]);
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
    this.flash.intensity = flash * Math.max(1, away) ** this.flash.decay;  // As bright on the rider from far away.
    p.draw(scale);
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

  shoot({ ghosts, real, camera, target, fov, scale = 1 }) {
    const { picture: p } = this;
    ghosts.forEach((q, i) => this.ghosts.place(i, q));
    for (const m of this.ghosts.meshes) m.count = ghosts.length;
    if (real) this.real.place(0, real);
    for (const m of this.real.meshes) m.count = real ? 1 : 0;
    p.camera.fov = fov;
    p.camera.position.set(...camera);
    p.camera.lookAt(...target);
    p.light([target[0], target[1]]);
    p.draw(scale);
  }
}
