// The project's own MuJoCo model, stepped in the browser at the same 1600 Hz as the official tests.
import { Policy } from "./policy.js";

export const CONTROL_HZ = 50, SUBSTEPS = 32;

export class World {
  constructor(mujoco, bytes, file) {
    this.mujoco = mujoco;
    mujoco.FS.writeFile("/physics.mjb", bytes);
    this.model = mujoco.MjModel.from_binary_path("/physics.mjb", new mujoco.MjVFS());
    this.data = new mujoco.MjData(this.model);
    this.policy = new Policy(file);
    const m = this.model, joint = (name) => m.jnt(name);
    this.board = { q: 0, v: 0 };
    this.root = { q: m.jnt_qposadr[joint("g1_floating_base_joint").id], v: m.jnt_dofadr[joint("g1_floating_base_joint").id] };
    this.motors = Array.from({ length: m.nu }, (_, i) => m.actuator_trnid[2 * i]).map((j) => [m.jnt_qposadr[j], m.jnt_dofadr[j]]);
    this.torso = m.body("g1_torso_link").id;
    this.reset();
  }

  // `seconds` is how long before the cue a run-up to the stairs begins.
  reset(trick = this.policy.trick, start = 0, seconds = 0.4) {
    const { data, model, policy, mujoco } = this;
    if (trick !== policy.trick) policy.choose(trick);
    else policy.reset();
    mujoco.mj_resetData(model, data);
    data.qpos.set(policy.row("starts_q", start));
    data.qvel.set(policy.row("starts_v", start));
    if (policy.facts.stairs) {  // A recorded start rolls for a while before its own cue. Skip most of that.
      const back = seconds - policy.facts.hold / CONTROL_HZ;
      for (const k of [0, this.root.q]) data.qpos[k] -= data.qvel[0] * back;
    }
    this.time = 0;
    this.push = { steps: 0, force: [0, 0, 0] };
  }

  robot() {
    const { qpos, qvel } = this.data, r = this.root.q, v = this.root.v, [w, x, y, z] = [qpos[r + 3], qpos[r + 4], qpos[r + 5], qpos[r + 6]];
    const R = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
      2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
    return { q: this.motors.map(([a]) => qpos[a]), qd: this.motors.map(([, b]) => qvel[b]), gyro: [qvel[v + 3], qvel[v + 4], qvel[v + 5]], R };
  }

  // Whoever gives the cue for the stairs watches the board and calls it so that the pop lands near the edge. The policy only gets the cue.
  due() {
    const { qpos, qvel } = this.data;
    return qpos[0] + qvel[0] * this.policy.lead >= this.policy.facts.pop_x;
  }

  shove(force, seconds = 0.1) {
    this.push = { steps: Math.round(seconds * CONTROL_HZ), force };
  }

  // One control step. `watch` is called after every physics step, for judging.
  step(watch) {
    const { data, model, mujoco, push } = this;
    data.ctrl.set(this.policy.act(this.robot()));
    const at = 6 * this.torso, on = push.steps > 0;
    for (let i = 0; i < 3; i++) data.xfrc_applied[at + i] = on ? push.force[i] : 0;
    if (on) push.steps--;
    for (let k = 0; k < SUBSTEPS; k++) {
      mujoco.mj_step(model, data);
      if (watch) watch(this);
    }
    this.time += 1 / CONTROL_HZ;
  }
}
