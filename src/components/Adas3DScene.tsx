import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { ChevronDown, ChevronUp, Box, Radar, Camera } from 'lucide-react';

type CameraPresetId = 'overview' | 'ego' | 'top' | 'auto';

interface CameraPreset {
  id: CameraPresetId;
  label: string;
  position: [number, number, number];
  target: [number, number, number];
}

const CAMERA_PRESETS: readonly CameraPreset[] = [
  { id: 'overview', label: 'Isometric', position: [14, 9.5, 16], target: [0, 1.1, -3.5] },
  { id: 'ego', label: 'Ego Sensor', position: [0, 3.2, 10.5], target: [0, 1.3, -9] },
  { id: 'top', label: "Bird's Eye", position: [0.1, 24, 2.5], target: [0, 0, -3.5] },
  { id: 'auto', label: 'Auto-Rickshaw', position: [-5.8, 3.4, 3.2], target: [-2.4, 1.0, -3.8] },
];

// Reusable math scratchpad outside render loop (zero per-frame GC)
const _camGoalPos = new THREE.Vector3();
const _camGoalTarget = new THREE.Vector3();

function createRoadTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 1024;
  const ctx = canvas.getContext('2d')!;

  // Matte charcoal asphalt base
  ctx.fillStyle = '#202124';
  ctx.fillRect(0, 0, 1024, 1024);

  // Subtle asphalt grain
  for (let i = 0; i < 16000; i++) {
    const x = Math.random() * 1024;
    const y = Math.random() * 1024;
    const shade = 26 + Math.floor(Math.random() * 18);
    ctx.fillStyle = `rgb(${shade},${shade},${shade + 2})`;
    ctx.fillRect(x, y, 2, 2);
  }

  // Sidewalk shoulder borders
  ctx.fillStyle = '#2d2e32';
  ctx.fillRect(0, 0, 128, 1024);
  ctx.fillRect(896, 0, 128, 1024);

  // Curbs painted black & chalk white
  for (let y = 0; y < 1024; y += 64) {
    ctx.fillStyle = (y / 64) % 2 === 0 ? '#d8d8d8' : '#1b1b1b';
    ctx.fillRect(122, y, 12, 64);
    ctx.fillRect(890, y, 12, 64);
  }

  // Solid edge lane lines
  ctx.fillStyle = 'rgba(230, 230, 230, 0.72)';
  ctx.fillRect(156, 0, 10, 1024);
  ctx.fillRect(858, 0, 10, 1024);

  // Dashed inner lane dividers (3-lane Indian arterial road)
  ctx.fillStyle = 'rgba(235, 235, 235, 0.65)';
  for (let y = 20; y < 1024; y += 96) {
    ctx.fillRect(390, y, 10, 52);
    ctx.fillRect(624, y, 10, 52);
  }

  // Subtle calibration cross-grid ticks
  ctx.strokeStyle = 'rgba(238, 111, 12, 0.14)';
  ctx.lineWidth = 1;
  for (let y = 0; y < 1024; y += 128) {
    ctx.beginPath();
    ctx.moveTo(156, y);
    ctx.lineTo(868, y);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 4);
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function createSpeedBreakerTexture(maxAnisotropy: number): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 64;
  const ctx = canvas.getContext('2d')!;
  const stripes = 16;
  const sw = canvas.width / stripes;
  for (let i = 0; i < stripes; i++) {
    ctx.fillStyle = i % 2 === 0 ? '#EAB308' : '#1E1E1E';
    ctx.fillRect(i * sw, 0, sw, 64);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = maxAnisotropy;
  return tex;
}

function addBoundingBoxWireframe(
  parent: THREE.Object3D,
  w: number,
  h: number,
  d: number,
  centerY: number,
  colorHex: number
): THREE.Group {
  const boxGroup = new THREE.Group();

  const geo = new THREE.BoxGeometry(w, h, d);
  const edges = new THREE.EdgesGeometry(geo);
  const lineMat = new THREE.LineBasicMaterial({ color: colorHex });
  const wire = new THREE.LineSegments(edges, lineMat);
  wire.position.y = centerY;
  boxGroup.add(wire);

  const fillMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.07,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const fillMesh = new THREE.Mesh(geo, fillMat);
  fillMesh.position.y = centerY;
  boxGroup.add(fillMesh);

  parent.add(boxGroup);
  return boxGroup;
}

function createWheel(radius: number, width: number): THREE.Group {
  const g = new THREE.Group();
  const tireMat = new THREE.MeshStandardMaterial({ color: 0x161618, roughness: 0.88, metalness: 0.05 });
  const rimMat = new THREE.MeshStandardMaterial({ color: 0xb8bec8, roughness: 0.25, metalness: 0.85 });

  const tire = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, width, 18), tireMat);
  tire.rotation.z = Math.PI / 2;
  tire.castShadow = true;
  g.add(tire);

  const rim = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.56, radius * 0.56, width + 0.02, 12), rimMat);
  rim.rotation.z = Math.PI / 2;
  g.add(rim);

  return g;
}

/** Composite 10-part Ego ADAS Test SUV with roof LiDAR rig */
function buildEgoAdasVehicle(): { group: THREE.Group; lidarHead: THREE.Object3D } {
  const group = new THREE.Group();

  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: 0x3b4048,
    roughness: 0.28,
    metalness: 0.78,
    clearcoat: 0.85,
    clearcoatRoughness: 0.14,
  });
  const trimMat = new THREE.MeshStandardMaterial({ color: 0x18191c, roughness: 0.72, metalness: 0.2 });
  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x0f1722,
    roughness: 0.08,
    metalness: 0.15,
    clearcoat: 1.0,
  });
  const headLightMat = new THREE.MeshStandardMaterial({
    color: 0xfff6e0,
    emissive: 0xffd28a,
    emissiveIntensity: 1.6,
    roughness: 0.2,
  });
  const tailLightMat = new THREE.MeshStandardMaterial({
    color: 0xff2a2a,
    emissive: 0xee2222,
    emissiveIntensity: 1.4,
    roughness: 0.2,
  });
  const accentOrangeMat = new THREE.MeshStandardMaterial({
    color: 0xee6f0c,
    emissive: 0xee6f0c,
    emissiveIntensity: 0.9,
    roughness: 0.3,
    metalness: 0.4,
  });

  // 1. Lower skirt
  const skirt = new THREE.Mesh(new THREE.BoxGeometry(1.94, 0.28, 4.32), trimMat);
  skirt.position.set(0, 0.42, 0);
  skirt.castShadow = true;
  group.add(skirt);

  // 2. Main sculpted body
  const body = new THREE.Mesh(new THREE.BoxGeometry(1.92, 0.62, 4.24), bodyMat);
  body.position.set(0, 0.82, 0);
  body.castShadow = true;
  body.receiveShadow = true;
  group.add(body);

  // 3. Cabin greenhouse
  const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.66, 0.56, 2.25), glassMat);
  cabin.position.set(0, 1.38, 0.15);
  cabin.castShadow = true;
  group.add(cabin);

  // 4. Roof panel
  const roof = new THREE.Mesh(new THREE.BoxGeometry(1.58, 0.08, 2.05), bodyMat);
  roof.position.set(0, 1.68, 0.15);
  group.add(roof);

  // 5. Roof sensor rack & stereo camera pod
  const sensorPod = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.16, 0.9), trimMat);
  sensorPod.position.set(0, 1.8, -0.05);
  sensorPod.castShadow = true;
  group.add(sensorPod);

  // 6. Spinning roof LiDAR turret
  const lidarHead = new THREE.Group();
  lidarHead.position.set(0, 2.02, -0.1);
  const lidarCyl = new THREE.Mesh(
    new THREE.CylinderGeometry(0.16, 0.18, 0.24, 20),
    new THREE.MeshStandardMaterial({ color: 0x202227, roughness: 0.25, metalness: 0.85 })
  );
  lidarHead.add(lidarCyl);
  const lidarRing = new THREE.Mesh(new THREE.TorusGeometry(0.175, 0.022, 10, 24), accentOrangeMat);
  lidarRing.rotation.x = Math.PI / 2;
  lidarHead.add(lidarRing);
  group.add(lidarHead);

  // 7. Headlights & Taillights
  for (const sx of [-0.68, 0.68]) {
    const hl = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.12, 0.06), headLightMat);
    hl.position.set(sx, 0.86, -2.13);
    group.add(hl);
    const tl = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.12, 0.06), tailLightMat);
    tl.position.set(sx, 0.9, 2.13);
    group.add(tl);
  }

  // 8. Four grounded wheels
  const wheelCoords: [number, number][] = [
    [-0.96, -1.32],
    [0.96, -1.32],
    [-0.96, 1.32],
    [0.96, 1.32],
  ];
  for (const [wx, wz] of wheelCoords) {
    const w = createWheel(0.36, 0.24);
    w.position.set(wx, 0.36, wz);
    group.add(w);
  }

  // 9. Forward camera frustum wireframe lines
  const frustumVerts = new Float32Array([
    0, 1.82, -0.5, -5.2, 0.06, -15.5,
    0, 1.82, -0.5, 5.2, 0.06, -15.5,
    0, 1.82, -0.5, -5.2, 3.8, -15.5,
    0, 1.82, -0.5, 5.2, 3.8, -15.5,
    -5.2, 0.06, -15.5, 5.2, 0.06, -15.5,
    -5.2, 3.8, -15.5, 5.2, 3.8, -15.5,
  ]);
  const frustumGeo = new THREE.BufferGeometry();
  frustumGeo.setAttribute('position', new THREE.BufferAttribute(frustumVerts, 3));
  const frustumLines = new THREE.LineSegments(
    frustumGeo,
    new THREE.LineBasicMaterial({ color: 0xee6f0c, transparent: true, opacity: 0.36 })
  );
  group.add(frustumLines);

  return { group, lidarHead };
}

/** Composite 8-part Indian Green-and-Yellow Auto-Rickshaw */
function buildAutoRickshaw(): THREE.Group {
  const group = new THREE.Group();
  const greenMat = new THREE.MeshStandardMaterial({ color: 0x16803c, roughness: 0.36, metalness: 0.45 });
  const yellowMat = new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.55, metalness: 0.12 });
  const darkMat = new THREE.MeshStandardMaterial({ color: 0x1b1c1f, roughness: 0.78, metalness: 0.15 });
  const glassMat = new THREE.MeshPhysicalMaterial({ color: 0x1e293b, roughness: 0.1, metalness: 0.2 });

  const lower = new THREE.Mesh(new THREE.BoxGeometry(1.36, 0.68, 2.38), greenMat);
  lower.position.set(0, 0.6, 0);
  lower.castShadow = true;
  group.add(lower);

  const canopy = new THREE.Mesh(new THREE.BoxGeometry(1.32, 0.72, 1.82), yellowMat);
  canopy.position.set(0, 1.28, 0.22);
  canopy.castShadow = true;
  group.add(canopy);

  const nose = new THREE.Mesh(new THREE.BoxGeometry(0.92, 0.56, 0.45), greenMat);
  nose.position.set(0, 0.68, -1.22);
  group.add(nose);

  const windshield = new THREE.Mesh(new THREE.BoxGeometry(1.06, 0.48, 0.08), glassMat);
  windshield.position.set(0, 1.22, -0.78);
  windshield.rotation.x = 0.22;
  group.add(windshield);

  const headlight = new THREE.Mesh(
    new THREE.CylinderGeometry(0.1, 0.1, 0.08, 12),
    new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfef08a, emissiveIntensity: 1.3 })
  );
  headlight.rotation.x = Math.PI / 2;
  headlight.position.set(0, 0.76, -1.46);
  group.add(headlight);

  const bumper = new THREE.Mesh(new THREE.BoxGeometry(1.38, 0.12, 0.12), darkMat);
  bumper.position.set(0, 0.34, 1.2);
  group.add(bumper);

  // 3 wheels (1 front center, 2 rear)
  const frontW = createWheel(0.24, 0.16);
  frontW.position.set(0, 0.24, -1.08);
  group.add(frontW);
  for (const sx of [-0.66, 0.66]) {
    const rw = createWheel(0.24, 0.18);
    rw.position.set(sx, 0.24, 0.86);
    group.add(rw);
  }

  return group;
}

/** Composite 7-part Hatchback Car */
function buildHatchbackCar(paintHex: number): THREE.Group {
  const group = new THREE.Group();
  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: paintHex,
    roughness: 0.26,
    metalness: 0.52,
    clearcoat: 0.8,
  });
  const glassMat = new THREE.MeshPhysicalMaterial({ color: 0x111827, roughness: 0.1, metalness: 0.15 });
  const tailMat = new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0xef4444, emissiveIntensity: 1.2 });

  const hull = new THREE.Mesh(new THREE.BoxGeometry(1.74, 0.64, 3.65), bodyMat);
  hull.position.set(0, 0.66, 0);
  hull.castShadow = true;
  group.add(hull);

  const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.48, 0.54, 1.95), glassMat);
  cabin.position.set(0, 1.22, 0.18);
  cabin.castShadow = true;
  group.add(cabin);

  const roof = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.08, 1.78), bodyMat);
  roof.position.set(0, 1.5, 0.18);
  group.add(roof);

  for (const sx of [-0.62, 0.62]) {
    const tl = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.12, 0.06), tailMat);
    tl.position.set(sx, 0.72, 1.84);
    group.add(tl);
  }

  for (const [wx, wz] of [
    [-0.86, -1.12],
    [0.86, -1.12],
    [-0.86, 1.12],
    [0.86, 1.12],
  ] as [number, number][]) {
    const w = createWheel(0.32, 0.2);
    w.position.set(wx, 0.32, wz);
    group.add(w);
  }

  return group;
}

/** Composite 7-part Two-Wheeler + Helmeted Rider */
function buildTwoWheeler(): THREE.Group {
  const group = new THREE.Group();
  const bikeMat = new THREE.MeshStandardMaterial({ color: 0x252830, roughness: 0.35, metalness: 0.7 });
  const jacketMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.82, metalness: 0.05 });
  const helmetMat = new THREE.MeshPhysicalMaterial({ color: 0xe2e8f0, roughness: 0.2, clearcoat: 0.9 });

  const frame = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.44, 1.56), bikeMat);
  frame.position.set(0, 0.56, 0);
  frame.castShadow = true;
  group.add(frame);

  const handlebar = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.08, 0.08), bikeMat);
  handlebar.position.set(0, 0.98, -0.52);
  group.add(handlebar);

  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.62, 0.32), jacketMat);
  torso.position.set(0, 1.14, 0.05);
  torso.rotation.x = 0.22;
  torso.castShadow = true;
  group.add(torso);

  const helmet = new THREE.Mesh(new THREE.SphereGeometry(0.18, 16, 14), helmetMat);
  helmet.position.set(0, 1.58, -0.02);
  group.add(helmet);

  for (const wz of [-0.66, 0.66]) {
    const w = createWheel(0.28, 0.12);
    w.position.set(0, 0.28, wz);
    group.add(w);
  }

  return group;
}

/** Composite 8-part Heavy Indian Cargo Truck */
function buildCargoTruck(): THREE.Group {
  const group = new THREE.Group();
  const cabMat = new THREE.MeshStandardMaterial({ color: 0xc2410c, roughness: 0.42, metalness: 0.35 });
  const cargoMat = new THREE.MeshStandardMaterial({ color: 0x7c2d12, roughness: 0.78, metalness: 0.12 });
  const glassMat = new THREE.MeshPhysicalMaterial({ color: 0x0f172a, roughness: 0.12, metalness: 0.2 });

  const cab = new THREE.Mesh(new THREE.BoxGeometry(2.3, 2.05, 1.9), cabMat);
  cab.position.set(0, 1.48, -2.15);
  cab.castShadow = true;
  group.add(cab);

  const windshield = new THREE.Mesh(new THREE.BoxGeometry(2.05, 0.68, 0.08), glassMat);
  windshield.position.set(0, 1.85, -3.12);
  group.add(windshield);

  const cargo = new THREE.Mesh(new THREE.BoxGeometry(2.42, 2.55, 4.6), cargoMat);
  cargo.position.set(0, 1.82, 1.15);
  cargo.castShadow = true;
  group.add(cargo);

  const chassis = new THREE.Mesh(
    new THREE.BoxGeometry(2.2, 0.36, 6.6),
    new THREE.MeshStandardMaterial({ color: 0x1f2024, roughness: 0.8 })
  );
  chassis.position.set(0, 0.56, 0.15);
  group.add(chassis);

  for (const [wx, wz] of [
    [-1.15, -2.2],
    [1.15, -2.2],
    [-1.15, 0.8],
    [1.15, 0.8],
    [-1.15, 2.3],
    [1.15, 2.3],
  ] as [number, number][]) {
    const w = createWheel(0.46, 0.3);
    w.position.set(wx, 0.46, wz);
    group.add(w);
  }

  return group;
}

/** Composite 5-part Pedestrian */
function buildPedestrian(): THREE.Group {
  const group = new THREE.Group();
  const legsMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.85 });
  const shirtMat = new THREE.MeshStandardMaterial({ color: 0xd97706, roughness: 0.75 });
  const headMat = new THREE.MeshStandardMaterial({ color: 0xd6b094, roughness: 0.65 });

  for (const sx of [-0.1, 0.1]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.06, 0.82, 10), legsMat);
    leg.position.set(sx, 0.41, 0);
    leg.castShadow = true;
    group.add(leg);
  }

  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.58, 0.22), shirtMat);
  torso.position.set(0, 1.1, 0);
  torso.castShadow = true;
  group.add(torso);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.14, 14, 12), headMat);
  head.position.set(0, 1.54, 0);
  group.add(head);

  return group;
}

/** Composite Overhead Indian Highway Traffic Signal & Sign Gantry */
function buildTrafficGantry(): THREE.Group {
  const group = new THREE.Group();
  const steelMat = new THREE.MeshStandardMaterial({ color: 0x525866, roughness: 0.38, metalness: 0.8 });
  const signMat = new THREE.MeshStandardMaterial({ color: 0x0f5132, roughness: 0.45, metalness: 0.15 });
  const housingMat = new THREE.MeshStandardMaterial({ color: 0x141518, roughness: 0.6 });

  for (const sx of [-6.4, 6.4]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.16, 6.0, 12), steelMat);
    post.position.set(sx, 3.0, 0);
    post.castShadow = true;
    group.add(post);
  }

  const beam = new THREE.Mesh(new THREE.BoxGeometry(13.2, 0.24, 0.24), steelMat);
  beam.position.set(0, 5.75, 0);
  group.add(beam);

  const signBoard = new THREE.Mesh(new THREE.BoxGeometry(3.8, 1.25, 0.1), signMat);
  signBoard.position.set(-2.2, 5.65, 0.16);
  group.add(signBoard);

  const signalBox = new THREE.Mesh(new THREE.BoxGeometry(0.55, 1.35, 0.36), housingMat);
  signalBox.position.set(2.4, 5.3, 0.22);
  group.add(signalBox);

  const lights: [number, number][] = [
    [0.4, 0xef4444],
    [0, 0xf59e0b],
    [-0.4, 0x22c55e],
  ];
  for (const [ly, col] of lights) {
    const lamp = new THREE.Mesh(
      new THREE.CircleGeometry(0.14, 14),
      new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: ly < 0 ? 1.8 : 0.25,
      })
    );
    lamp.position.set(2.4, 5.3 + ly, 0.41);
    group.add(lamp);
  }

  return group;
}

export const Adas3DScene: React.FC = () => {
  const mountRef = useRef<HTMLDivElement>(null);
  const [activePreset, setActivePreset] = useState<CameraPresetId>('overview');
  const [showBoxes, setShowBoxes] = useState(true);
  const [showLidar, setShowLidar] = useState(true);
  const [dockExpanded, setDockExpanded] = useState(true);
  const [webglFallback, setWebglFallback] = useState(false);

  const controlsStateRef = useRef({
    preset: 'overview' as CameraPresetId,
    transitionActive: false,
    showBoxes: true,
    showLidar: true,
  });

  useEffect(() => {
    controlsStateRef.current.showBoxes = showBoxes;
  }, [showBoxes]);

  useEffect(() => {
    controlsStateRef.current.showLidar = showLidar;
  }, [showLidar]);

  const handleSelectPreset = (presetId: CameraPresetId) => {
    setActivePreset(presetId);
    controlsStateRef.current.preset = presetId;
    controlsStateRef.current.transitionActive = true;
  };

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    // Software WebGL detection per threejs skill directive
    const isSoftwareGl = (() => {
      const probe = document.createElement('canvas').getContext('webgl2');
      if (!probe) return true;
      const ext = probe.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : probe.RENDERER;
      const gpu = String(probe.getParameter(param));
      probe.getExtension('WEBGL_lose_context')?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglFallback(true);
      return;
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    const width = Math.max(300, container.clientWidth);
    const height = Math.max(300, container.clientHeight);
    renderer.setSize(width, height);
    container.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setWebglFallback(true);
    };
    const onContextRestored = () => {
      setWebglFallback(false);
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1a1a);
    scene.fog = new THREE.FogExp2(0x1a1a1a, 0.022);

    // Mandatory studio environment reflections via RoomEnvironment
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
    scene.environment = envRT.texture;
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 160);
    camera.position.set(14, 9.5, 16);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 1.1, -3.5);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.06;
    controls.maxPolarAngle = Math.PI / 2 - 0.05;
    controls.minDistance = 5;
    controls.maxDistance = 36;
    controls.update();

    const onControlStart = () => {
      controlsStateRef.current.transitionActive = false;
    };
    controls.addEventListener('start', onControlStart);

    // 3-point warm/cool balanced studio lighting
    const hemiLight = new THREE.HemisphereLight(0xcbd5e1, 0x262626, 0.72);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff1dd, 1.9);
    keyLight.position.set(16, 22, 14);
    keyLight.castShadow = !isSoftwareGl;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 2;
    keyLight.shadow.camera.far = 60;
    const d = 18;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    keyLight.shadow.normalBias = 0.02;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xf59a1b, 0.75);
    rimLight.position.set(-14, 8, -18);
    scene.add(rimLight);

    // Extended surrounding ground plane (no floating box walls)
    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(180, 180),
      new THREE.MeshStandardMaterial({ color: 0x1a1a1a, roughness: 0.95, metalness: 0.05 })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.02;
    ground.receiveShadow = true;
    scene.add(ground);

    // Road corridor surface with procedural asphalt & lane texture
    const maxAniso = renderer.capabilities.getMaxAnisotropy();
    const roadTex = createRoadTexture(maxAniso);
    const roadMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 96),
      new THREE.MeshStandardMaterial({
        map: roadTex,
        roughness: 0.86,
        metalness: 0.08,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
      })
    );
    roadMesh.rotation.x = -Math.PI / 2;
    roadMesh.position.set(0, 0, -14);
    roadMesh.receiveShadow = true;
    scene.add(roadMesh);

    // Speed breaker mesh with yellow-black stripe texture
    const sbTex = createSpeedBreakerTexture(maxAniso);
    const speedBreaker = new THREE.Mesh(
      new THREE.CylinderGeometry(0.28, 0.28, 10.6, 12, 1, false, 0, Math.PI),
      new THREE.MeshStandardMaterial({ map: sbTex, roughness: 0.75 })
    );
    speedBreaker.rotation.z = Math.PI / 2;
    speedBreaker.scale.set(0.35, 1, 1.4);
    speedBreaker.position.set(0, 0.01, -0.6);
    scene.add(speedBreaker);

    const detectionBoxes: THREE.Object3D[] = [];
    detectionBoxes.push(addBoundingBoxWireframe(scene, 10.8, 0.34, 0.95, 0.17, 0xe2e8f0));
    detectionBoxes[detectionBoxes.length - 1].position.set(0, 0, -0.6);

    // 1. Ego ADAS Vehicle (center lane foreground)
    const { group: egoCar, lidarHead } = buildEgoAdasVehicle();
    egoCar.position.set(0, 0, 5.2);
    scene.add(egoCar);

    // 2. Auto-Rickshaw (#22C55E)
    const autoRick = buildAutoRickshaw();
    autoRick.position.set(-2.4, 0, -3.8);
    scene.add(autoRick);
    detectionBoxes.push(addBoundingBoxWireframe(autoRick, 1.56, 1.76, 2.75, 0.88, 0x22c55e));

    // 3. Hatchback Car (#38BDF8)
    const carAhead = buildHatchbackCar(0xdbe4ee);
    carAhead.position.set(2.5, 0, -6.2);
    scene.add(carAhead);
    detectionBoxes.push(addBoundingBoxWireframe(carAhead, 1.98, 1.65, 3.88, 0.83, 0x38bdf8));

    // 4. Two-Wheeler + Rider (#FACC15)
    const bike = buildTwoWheeler();
    bike.position.set(0.1, 0, -4.4);
    scene.add(bike);
    detectionBoxes.push(addBoundingBoxWireframe(bike, 0.96, 1.84, 1.88, 0.92, 0xfacc15));

    // 5. Heavy Cargo Truck (#FB923C)
    const truck = buildCargoTruck();
    truck.position.set(-3.1, 0, -14.2);
    scene.add(truck);
    detectionBoxes.push(addBoundingBoxWireframe(truck, 2.66, 3.2, 6.95, 1.6, 0xfb923c));

    // 6. Pedestrian near curb (#FF4D6D)
    const pedestrian = buildPedestrian();
    pedestrian.position.set(5.3, 0, -2.5);
    pedestrian.rotation.y = -Math.PI / 2.2;
    scene.add(pedestrian);
    detectionBoxes.push(addBoundingBoxWireframe(pedestrian, 0.72, 1.78, 0.72, 0.89, 0xff4d6d));

    // 7. Traffic Gantry (Sign #2DD4BF & Traffic Light #F472B6)
    const gantry = buildTrafficGantry();
    gantry.position.set(0, 0, -11.5);
    scene.add(gantry);
    const signBox = addBoundingBoxWireframe(gantry, 4.0, 1.45, 0.45, 5.65, 0x2dd4bf);
    signBox.position.x = -2.2;
    detectionBoxes.push(signBox);
    const lightBox = addBoundingBoxWireframe(gantry, 0.78, 1.55, 0.65, 5.3, 0xf472b6);
    lightBox.position.x = 2.4;
    detectionBoxes.push(lightBox);

    // 8. Animated Expanding LiDAR Pulse Rings centered at Ego Vehicle
    const lidarGroup = new THREE.Group();
    lidarGroup.position.set(0, 0.05, 5.2);
    const lidarRings: THREE.Mesh[] = [];
    for (let i = 0; i < 3; i++) {
      const ringGeo = new THREE.RingGeometry(0.95, 1.05, 64);
      const ringMat = new THREE.MeshBasicMaterial({
        color: i === 0 ? 0xf59a1b : 0xee6f0c,
        transparent: true,
        opacity: 0.45,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.rotation.x = -Math.PI / 2;
      ring.userData.phase = i / 3;
      lidarGroup.add(ring);
      lidarRings.push(ring);
    }
    scene.add(lidarGroup);

    // Pre-warm shaders on GPU
    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    // ResizeObserver for responsive viewport
    const resizeObs = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(200, Math.floor(entry.contentRect.width));
        const h = Math.max(200, Math.floor(entry.contentRect.height));
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObs.observe(container);

    // Render loop with proper Software-WebGL fence pacing
    const clock = new THREE.Clock();
    let frameId = 0;
    let disposed = false;

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        if (disposed) return;
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function tick() {
      if (disposed) return;
      const delta = Math.min(clock.getDelta(), 0.1);
      const elapsed = clock.getElapsedTime();

      // Spin roof LiDAR unit
      lidarHead.rotation.y += delta * 2.8;

      // Toggle detection wireframes & LiDAR rings from ref
      const { showBoxes: sb, showLidar: sl, transitionActive, preset } = controlsStateRef.current;
      for (const b of detectionBoxes) b.visible = sb;
      lidarGroup.visible = sl;

      if (sl) {
        for (const ring of lidarRings) {
          const t = (elapsed * 0.32 + (ring.userData.phase as number)) % 1;
          const radius = 1.6 + t * 22;
          ring.scale.set(radius, radius, 1);
          const mat = ring.material as THREE.MeshBasicMaterial;
          mat.opacity = (1 - t) * 0.55;
        }
      }

      // Smooth damped camera preset transitions
      if (transitionActive) {
        const targetPreset = CAMERA_PRESETS.find((p) => p.id === preset) ?? CAMERA_PRESETS[0];
        _camGoalPos.set(...targetPreset.position);
        _camGoalTarget.set(...targetPreset.target);

        camera.position.x = THREE.MathUtils.damp(camera.position.x, _camGoalPos.x, 5.5, delta);
        camera.position.y = THREE.MathUtils.damp(camera.position.y, _camGoalPos.y, 5.5, delta);
        camera.position.z = THREE.MathUtils.damp(camera.position.z, _camGoalPos.z, 5.5, delta);

        controls.target.x = THREE.MathUtils.damp(controls.target.x, _camGoalTarget.x, 5.5, delta);
        controls.target.y = THREE.MathUtils.damp(controls.target.y, _camGoalTarget.y, 5.5, delta);
        controls.target.z = THREE.MathUtils.damp(controls.target.z, _camGoalTarget.z, 5.5, delta);

        if (
          camera.position.distanceTo(_camGoalPos) < 0.05 &&
          controls.target.distanceTo(_camGoalTarget) < 0.05
        ) {
          controlsStateRef.current.transitionActive = false;
        }
      }

      controls.update();
      renderer.render(scene, camera);

      if (isSoftwareGl) {
        afterDraw(tick);
      } else {
        frameId = requestAnimationFrame(tick);
      }
    }

    tick();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      resizeObs.disconnect();
      controls.removeEventListener('start', onControlStart);
      controls.dispose();
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);

      scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.geometry) mesh.geometry.dispose();
        if (mesh.material) {
          if (Array.isArray(mesh.material)) {
            mesh.material.forEach((m) => m.dispose());
          } else {
            mesh.material.dispose();
          }
        }
      });
      roadTex.dispose();
      sbTex.dispose();
      envRT.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  return (
    <div className="relative w-full h-[520px] lg:h-[580px] bg-[#1A1A1A] border border-[#333333] rounded-md overflow-hidden">
      {/* Isolated WebGL mount container */}
      {webglFallback ? (
        <div className="w-full h-full relative">
          <img
            src="/src/assets/images/pipeline_indian_road_3d_1796063039544.jpg"
            alt="3D Indian road ADAS perception preview"
            referrerPolicy="no-referrer"
            className="w-full h-full object-cover"
          />
          <div className="absolute inset-0 bg-gradient-to-t from-[#1A1A1A]/85 via-transparent to-transparent flex items-end p-6">
            <p className="text-xs text-[#E6E6E6]">
              WebGL context unavailable — showing static 3D perception render.
            </p>
          </div>
        </div>
      ) : (
        <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />
      )}

      {/* Minimal top-left title overlay (no backdrop-blur over WebGL) */}
      <div className="absolute top-4 left-4 pointer-events-none bg-[#222222]/90 border border-[#333333] rounded px-3 py-2">
        <p className="text-xs font-semibold text-[#FFFFFF]">
          Interactive 3D ADAS Perception Scene
        </p>
        <p className="text-[11px] text-[#B5B5B5] mt-0.5">
          Drag to orbit · Scroll to zoom · 7 composite Indian road objects
        </p>
      </div>

      {/* Unified Collapsible Bottom Control Dock (zero side-panel occlusion) */}
      <div className="absolute bottom-4 left-1/2 -translate-x-1/2 flex flex-col items-center max-w-[94%]">
        <button
          type="button"
          onClick={() => setDockExpanded((v) => !v)}
          className="flex items-center gap-1.5 px-3 py-1 text-[11px] font-medium text-[#E6E6E6] bg-[#222222] border border-[#4A4A4A] border-b-0 rounded-t hover:text-[#FFFFFF] transition-colors whitespace-nowrap"
        >
          {dockExpanded ? <ChevronDown className="w-3 h-3" /> : <ChevronUp className="w-3 h-3" />}
          <span>{dockExpanded ? 'Hide 3D Controls' : 'Show 3D Controls'}</span>
        </button>

        {dockExpanded && (
          <div className="bg-[#222222]/95 border border-[#4A4A4A] rounded-md px-3 py-2 flex flex-wrap items-center justify-center gap-2">
            {/* Camera presets */}
            <div className="flex items-center gap-1 pr-2 border-r border-[#3A3A3A]">
              <Camera className="w-3.5 h-3.5 text-[#B5B5B5] mr-1 shrink-0" />
              {CAMERA_PRESETS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handleSelectPreset(preset.id)}
                  className={`px-2.5 py-1 text-xs rounded transition-colors whitespace-nowrap ${
                    activePreset === preset.id
                      ? 'bg-[#EE6F0C] text-[#1A1A1A] font-semibold'
                      : 'text-[#E6E6E6] hover:bg-[#333333]'
                  }`}
                >
                  {preset.label}
                </button>
              ))}
            </div>

            {/* Layer visibility toggles */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setShowBoxes((v) => !v)}
                className={`flex items-center gap-1.5 px-2.5 py-1 text-xs rounded border transition-colors whitespace-nowrap ${
                  showBoxes
                    ? 'bg-[#2E2E2E] border-[#EE6F0C] text-[#FFFFFF]'
                    : 'bg-transparent border-[#4A4A4A] text-[#B5B5B5] hover:text-[#FFFFFF]'
                }`}
              >
                <Box className="w-3.5 h-3.5" />
                <span>3D Boxes</span>
              </button>
              <button
                type="button"
                onClick={() => setShowLidar((v) => !v)}
                className={`flex items-center gap-1.5 px-2.5 py-1 text-xs rounded border transition-colors whitespace-nowrap ${
                  showLidar
                    ? 'bg-[#2E2E2E] border-[#EE6F0C] text-[#FFFFFF]'
                    : 'bg-transparent border-[#4A4A4A] text-[#B5B5B5] hover:text-[#FFFFFF]'
                }`}
              >
                <Radar className="w-3.5 h-3.5" />
                <span>LiDAR Sweep</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
