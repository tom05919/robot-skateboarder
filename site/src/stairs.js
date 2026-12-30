// The stairs of src/stairs.py: each set has its own lane, every landing is at height zero, and the platform's edge is at x = 0.
import * as THREE from "three";

export const RISE = 0.178, RUN = 0.28, LANE = 20, WIDE = 3;

// One set of stairs to look at, in the lane nearest the camera. `long` is how far the platform reaches back.
export function flight(n, material, long = 40, wide = WIDE) {
  const group = new THREE.Group();
  for (let k = 0; k < n; k++) {
    const end = (n - 1 - k) * RUN, step = new THREE.Mesh(new THREE.BoxGeometry(long, 2 * wide, RISE), material);
    step.position.set(end - long / 2, 0, RISE * (k + 0.5));
    step.castShadow = step.receiveShadow = true;
    group.add(step);
  }
  return group;
}
