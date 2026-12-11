// Three.js low-poly gray-blockout scene template used by render_headless.py.
// Renders a 33-frame, 480x832, 16 fps clip of a simple character performing a camera path.
// Gray blockout style: materials are flat gray, lighting is a single hemisphere light,
// so downstream SFT LoRA learns style/appearance while entity correspondence is preserved.
import * as THREE from 'three';

export function buildScene(spec) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x9a9a9a);
  const hemi = new THREE.HemisphereLight(0xffffff, 0x555555, 1.0);
  scene.add(hemi);
  const gray = new THREE.MeshStandardMaterial({ color: 0x777777, flatShading: true });

  const ground = new THREE.Mesh(new THREE.BoxGeometry(...spec.geometry.dims), gray);
  ground.position.y = spec.geometry.dims[1] / 2 - 0.01;
  scene.add(ground);

  for (const [i, ob] of (spec.obstacles || []).entries()) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.6, 0.6), gray);
    m.position.set(-2 + i * 2.0, 0.3, -1 + (i % 2));
    m.userData.obstacle = ob;
    scene.add(m);
  }

  // simple blocky character (entity whose correspondence we preserve)
  const character = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.8, 0.3), gray);
  body.position.y = 0.4;
  const head = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, 0.3), gray);
  head.position.y = 1.0;
  character.add(body, head);
  character.userData.is_entity = true;
  scene.add(character);
  return { scene, character };
}

// camera_paths: 5 deterministic paths per scene (orbit, dolly, pan, tilt, follow)
export const CAMERA_PATHS = ['orbit', 'dolly', 'pan', 'tilt', 'follow'];

export function animate(scene, character, path, frame, frames) {
  const t = frame / frames;
  const cam = scene.userData.camera;
  if (!cam) return;
  const r = 6;
  switch (path) {
    case 'orbit': cam.position.set(Math.cos(t * 2 * Math.PI) * r, 3, Math.sin(t * 2 * Math.PI) * r); break;
    case 'dolly': cam.position.set(0, 3, r - t * 4); break;
    case 'pan':   cam.position.set(-4 + t * 8, 3, r); break;
    case 'tilt':  cam.position.set(0, 1 + t * 5, r); break;
    case 'follow': {
      character.position.x = -2 + t * 4;
      cam.position.set(character.position.x, 2.5, 5);
      break;
    }
  }
  cam.lookAt(character.position.x, 0.7, 0);
}
