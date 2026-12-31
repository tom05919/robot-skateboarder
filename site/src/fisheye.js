import * as THREE from "three";

const vertexShader = `
  varying vec2 screen;
  void main() {
    screen = position.xy;
    gl_Position = vec4(screen, 0., 1.);
  }`;

// The cover sees past 180° at the corners. Capture from a single point in
// every direction, then map equal angles to equal distances from the center.
export class EquidistantLens {
  constructor() {
    this.target = new THREE.WebGLCubeRenderTarget(1);
    this.cube = new THREE.CubeCamera(.04, 120, this.target);
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      uniforms: {
        image: { value: this.target.texture }, sky: { value: null }, edge: { value: new THREE.Vector2() },
      },
      vertexShader,
      fragmentShader: `
        varying vec2 screen;
        uniform samplerCube image;
        uniform sampler2D sky;
        uniform vec2 edge;
        void main() {
          vec2 p = screen * edge;
          float theta = max(length(p), .00001);
          vec3 ray = vec3(p * (sin(theta) / theta), -cos(theta));
          vec4 hit = textureCube(image, ray);
          vec3 horizon = texture2D(sky, vec2(.5, .465 + .53 * screen.y)).rgb;
          vec3 color = mix(horizon, hit.rgb, hit.a);
          color *= 1. - .56 * smoothstep(.28, 1., dot(p, p) / dot(edge, edge));
          gl_FragColor = vec4(color, 1.);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      depthTest: false, depthWrite: false,
    }));
  }

  draw(renderer, scene, camera, w, h) {
    const half = THREE.MathUtils.degToRad(camera.fov / 2);
    // The lens zoom only changes the sampling angle. Keep all six faces
    // allocated at a stable resolution throughout playback.
    const size = Math.min(1024, h);
    if (renderer.extensions.has("EXT_color_buffer_float")) this.target.texture.type = THREE.HalfFloatType;
    this.target.setSize(size, size);
    this.cube.position.copy(camera.position);
    this.cube.quaternion.copy(camera.quaternion);
    const { sky, edge } = this.quad.material.uniforms;
    edge.value.set(half * w / h, half);
    // One continuous sky and one shadow pass for all six faces.
    sky.value = scene.background;
    scene.background = null;
    const auto = renderer.shadowMap.autoUpdate;
    renderer.shadowMap.autoUpdate = false;
    renderer.shadowMap.needsUpdate = true;
    try {
      this.cube.update(renderer, scene);
    } finally {
      renderer.shadowMap.autoUpdate = auto;
      scene.background = sky.value;
    }
    renderer.render(this.quad, this.camera);
  }
}

// Render a wider frame, then sample it through a barrel lens. Projecting the
// finished scene also curves long, straight edges like the rail and horizon.
export class Fisheye {
  constructor(renderer) {
    const hdr = renderer.extensions.has("EXT_color_buffer_float");
    this.target = new THREE.WebGLRenderTarget(1, 1, {
      type: hdr ? THREE.HalfFloatType : THREE.UnsignedByteType, samples: 2,
    });
    const material = new THREE.ShaderMaterial({
      uniforms: {
        image: { value: this.target.texture }, aspect: { value: 1 }, bend: { value: 0 },
      },
      vertexShader,
      fragmentShader: `
        varying vec2 screen;
        uniform sampler2D image;
        uniform float aspect, bend;
        void main() {
          vec2 p = screen * vec2(aspect, 1.);
          float radius2 = dot(p,p) / (1. + aspect*aspect);
          vec2 uv = .5 + .5 * screen * (1. - bend) / (1. - bend * radius2);
          vec3 color = texture2D(image, uv).rgb;
          color *= 1.0 - .36 * smoothstep(.28, 1., radius2);
          gl_FragColor = vec4(color, 1.);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
      depthTest: false, depthWrite: false,
    });
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  }

  draw(renderer, scene, camera, bend, w, h) {
    const scale = Math.min(1.45, Math.sqrt(3600000 / (w * h)));
    this.target.setSize(Math.round(w * scale), Math.round(h * scale));
    const uniforms = this.quad.material.uniforms;
    uniforms.bend.value = bend;
    uniforms.aspect.value = w / h;
    renderer.setRenderTarget(this.target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    renderer.render(this.quad, this.camera);
  }
}
