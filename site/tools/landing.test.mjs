// Exercise the same MuJoCo build, policy and contacts as the browser.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import start from "@mujoco/mujoco";
import { Judge } from "../src/judge.js";
import { unpack } from "../src/policy.js";
import { World, CONTROL_HZ, SUBSTEPS } from "../src/world.js";

const data = name => readFileSync(new URL("../public/data/" + name, import.meta.url));
const policy = unpack(JSON.parse(data("policy.json")), data("policy.bin").buffer);
const world = new World(await start(), data("physics.mjb"), policy);
const hz = CONTROL_HZ * SUBSTEPS;

test("three-stair tre flip recovers from a 65 ms front-foot bounce", () => {
  world.reset("tre flip down 3", 15);
  const judge = new Judge(world);
  judge.start("tre flip", 3);
  let live, official;
  for (let i = 1; i <= 5.4 * CONTROL_HZ; i++) {
    if (!world.policy.cued && world.due()) world.policy.cued = true;
    world.step(() => judge.watch());
    if (i % 2 || live) continue;
    const result = judge.judge({ playground: true });
    if (result) {
      const delay = world.time - judge.landed / hz;
      assert.ok(delay >= .5 && delay < .55, "landing delay " + delay);
      live = result;
      official = judge.judge();
    }
  }
  assert.equal(live, "tre flip");
  assert.equal(official, "landed, then lost it");
  assert.equal(judge.judge(), official);
  assert.ok(judge.log.up.at(-1) > .95 && judge.log.vx.at(-1) > 2);
});

test("a real fall after an airborne shove is still a miss", () => {
  world.reset("tre flip down 3", 6);
  const judge = new Judge(world);
  judge.start("tre flip", 3);
  let result;
  for (let i = 0; i < 4 * CONTROL_HZ; i++) {
    if (!world.policy.cued && world.due()) world.policy.cued = true;
    if (i === 100) world.shove([0, 65, 0]);
    world.step(() => judge.watch());
    if (i % 2 && !result) result = judge.judge({ playground: true });
  }
  // Loss of balance can be visible before a foot or hand actually hits the ground.
  assert.match(result, /^landed, then (lost it|fell)$/);
  assert.ok(judge.log.bodyDown.some(Boolean) || judge.log.footDown.some(Boolean));
});
