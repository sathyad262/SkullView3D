import React, { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  Box,
  Compass,
  Eye,
  EyeOff,
  Grid,
  Maximize2,
  Minimize2,
  RotateCw,
  Ruler,
  Trash2,
} from 'lucide-react';

const BONE_MATERIALS = {
  ivory: { label: 'Ivory Cortical Bone', base: [0.89, 0.83, 0.72], crevice: [0.54, 0.46, 0.35], metalness: 0.04 },
  warm: { label: 'Warm Dry Bone', base: [0.92, 0.84, 0.68], crevice: [0.58, 0.44, 0.28], metalness: 0.03 },
  plaster: { label: 'Matte Clinical Plaster', base: [0.87, 0.88, 0.90], crevice: [0.52, 0.55, 0.60], metalness: 0.01 },
  xray: { label: 'X-Ray Cyan Translucent', base: [0.35, 0.85, 0.96], crevice: [0.08, 0.35, 0.52], metalness: 0.08 },
  slate: { label: 'Surgical Blue-Grey', base: [0.64, 0.74, 0.84], crevice: [0.28, 0.36, 0.48], metalness: 0.12 },
};

const BG_PRESETS = [
  { label: 'Medical Dark', hex: '#070b12' },
  { label: 'Pure Black', hex: '#000000' },
  { label: 'Deep Slate', hex: '#0f172a' },
  { label: 'Radiology Blue', hex: '#0a1628' },
  { label: 'Light Studio', hex: '#cbd5e1' },
];

function parseSvMesh(buffer) {
  const dv = new DataView(buffer);
  const magic = String.fromCharCode(
    dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3),
    dv.getUint8(4), dv.getUint8(5), dv.getUint8(6)
  );
  if (magic !== 'SVMESH1') throw new Error(`Invalid binary mesh format: ${magic}`);
  const vertexCount = dv.getUint32(8, true);
  const indexCount = dv.getUint32(12, true);
  const boundsMin = [dv.getFloat32(16, true), dv.getFloat32(20, true), dv.getFloat32(24, true)];
  const boundsMax = [dv.getFloat32(28, true), dv.getFloat32(32, true), dv.getFloat32(36, true)];

  let offset = 40;
  const positions = new Float32Array(buffer, offset, vertexCount * 3).slice();
  offset += vertexCount * 3 * 4;
  const normals = new Float32Array(buffer, offset, vertexCount * 3).slice();
  offset += vertexCount * 3 * 4;
  const ao = new Float32Array(buffer, offset, vertexCount).slice();
  offset += vertexCount * 4;
  const indices = new Uint32Array(buffer, offset, indexCount).slice();

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vertexCount * 3), 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeBoundingSphere();
  geom.computeBoundingBox();

  return { geom, ao, vertexCount, triangleCount: Math.floor(indexCount / 3), boundsMin, boundsMax };
}

function updateVertexColors(geom, aoArr, matKey, aoStrength) {
  if (!geom || !aoArr) return;
  const preset = BONE_MATERIALS[matKey] || BONE_MATERIALS.ivory;
  const colorAttr = geom.getAttribute('color');
  const arr = colorAttr.array;
  const [br, bg, bb] = preset.base;
  const [cr, cg, cb] = preset.crevice;
  const n = aoArr.length;
  for (let i = 0; i < n; i++) {
    const rawA = Math.min(1.0, Math.max(0.16, aoArr[i]));
    const a = 1.0 - aoStrength + aoStrength * Math.pow(rawA, 1.5);
    arr[i * 3 + 0] = cr + (br - cr) * a;
    arr[i * 3 + 1] = cg + (bg - cg) * a;
    arr[i * 3 + 2] = cb + (bb - cb) * a;
  }
  colorAttr.needsUpdate = true;
}

const SkullViewport3D = forwardRef(function SkullViewport3D(
  { meshBuffer, meshInfo, volumeInfo, autoRotate, setAutoRotate, onToast },
  ref
) {
  const wrapperRef = useRef(null);
  const mountRef = useRef(null);
  const rendererRef = useRef(null);
  const sceneRef = useRef(null);
  const perspCamRef = useRef(null);
  const orthoCamRef = useRef(null);
  const activeCamRef = useRef(null);
  const controlsRef = useRef(null);

  const meshRef = useRef(null);
  const wireMeshRef = useRef(null);
  const edgesRef = useRef(null);
  const bboxRef = useRef(null);
  const axesRef = useRef(null);
  const rulerGroupRef = useRef(null);
  const aoDataRef = useRef(null);
  const keyLightRef = useRef(null);
  const matRef = useRef(null);

  // Smooth camera transition state
  const camAnimRef = useRef(null);

  const [cameraMode, setCameraMode] = useState('perspective'); // perspective | orthographic
  const [showSkull, setShowSkull] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [showEdges, setShowEdges] = useState(false);
  const [showBbox, setShowBbox] = useState(false);
  const [showAxes, setShowAxes] = useState(true);
  const [boneMat, setBoneMat] = useState('ivory');
  const [opacity, setOpacity] = useState(1.0);
  const [roughness, setRoughness] = useState(0.48);
  const [aoStrength, setAoStrength] = useState(0.88);
  const [lightIntensity, setLightIntensity] = useState(2.15);
  const [bgColor, setBgColor] = useState('#070b12');
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [rulerMode, setRulerMode] = useState(false);
  const [rulers, setRulers] = useState([]);
  const [pendingPt, setPendingPt] = useState(null);
  const [parseError, setParseError] = useState('');

  const animateCameraTo = (x, y, z) => {
    const cam = activeCamRef.current;
    const controls = controlsRef.current;
    if (!cam || !controls) return;
    camAnimRef.current = {
      startPos: cam.position.clone(),
      endPos: new THREE.Vector3(x, y, z),
      startTarget: controls.target.clone(),
      endTarget: new THREE.Vector3(0, 0, 0),
      startTime: performance.now(),
      duration: 360,
    };
  };

  useImperativeHandle(ref, () => ({
    resetCamera: () => animateCameraTo(-1.15, 0.42, 2.35),
    captureScreenshot: () => {
      if (!rendererRef.current) return null;
      return rendererRef.current.domElement.toDataURL('image/png');
    },
    toggleFullscreen: () => handleToggleFullscreen(),
  }));

  const handleToggleFullscreen = () => {
    const el = wrapperRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen?.().catch(() => setIsFullscreen((f) => !f));
      setIsFullscreen(true);
    } else {
      document.exitFullscreen?.().catch(() => {});
      setIsFullscreen(false);
    }
  };

  useEffect(() => {
    const onFs = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFs);
    return () => document.removeEventListener('fullscreenchange', onFs);
  }, []);

  // Initialize Three.js WebGL scene once
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(bgColor);
    sceneRef.current = scene;

    const aspect = container.clientWidth / Math.max(1, container.clientHeight);
    const pCam = new THREE.PerspectiveCamera(40, aspect, 0.05, 50);
    pCam.position.set(-1.15, 0.42, 2.35);
    perspCamRef.current = pCam;

    const frustum = 1.65;
    const oCam = new THREE.OrthographicCamera(-frustum * aspect, frustum * aspect, frustum, -frustum, 0.05, 50);
    oCam.position.copy(pCam.position);
    orthoCamRef.current = oCam;
    activeCamRef.current = pCam;

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(pCam, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.55;
    controls.maxDistance = 8.5;
    controls.target.set(0, 0, 0);
    controlsRef.current = controls;

    // 3-Point Clinical Studio Lights
    const hemi = new THREE.HemisphereLight('#f4efe6', '#162033', 0.72);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight('#fff5e6', lightIntensity);
    keyLight.position.set(2.4, 3.0, 3.4);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);
    keyLightRef.current = keyLight;

    const fillLight = new THREE.DirectionalLight('#93c5fd', 0.65);
    fillLight.position.set(-3.0, 0.8, 2.0);
    scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight('#bae6fd', 0.55);
    rimLight.position.set(0.3, 1.8, -3.4);
    scene.add(rimLight);

    const grid = new THREE.GridHelper(2.6, 16, '#1e3a5f', '#101a2b');
    grid.position.y = -0.82;
    scene.add(grid);

    const axes = new THREE.AxesHelper(0.95);
    axes.visible = showAxes;
    scene.add(axes);
    axesRef.current = axes;

    const rulerGroup = new THREE.Group();
    scene.add(rulerGroup);
    rulerGroupRef.current = rulerGroup;

    let animId = 0;
    const animate = (now) => {
      animId = requestAnimationFrame(animate);
      if (camAnimRef.current && activeCamRef.current && controlsRef.current) {
        const a = camAnimRef.current;
        const t = Math.min(1, (now - a.startTime) / a.duration);
        const ease = 1 - Math.pow(1 - t, 3);
        activeCamRef.current.position.lerpVectors(a.startPos, a.endPos, ease);
        controlsRef.current.target.lerpVectors(a.startTarget, a.endTarget, ease);
        if (t >= 1) camAnimRef.current = null;
      }
      controlsRef.current?.update();
      if (activeCamRef.current) {
        renderer.render(scene, activeCamRef.current);
      }
    };
    animId = requestAnimationFrame(animate);

    const onResize = () => {
      if (!container || !rendererRef.current) return;
      const w = container.clientWidth;
      const h = Math.max(1, container.clientHeight);
      const asp = w / h;
      pCam.aspect = asp;
      pCam.updateProjectionMatrix();
      oCam.left = -frustum * asp;
      oCam.right = frustum * asp;
      oCam.top = frustum;
      oCam.bottom = -frustum;
      oCam.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    const ro = new ResizeObserver(onResize);
    ro.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  // Switch Perspective <-> Orthographic smoothly
  useEffect(() => {
    const pCam = perspCamRef.current;
    const oCam = orthoCamRef.current;
    const renderer = rendererRef.current;
    const oldControls = controlsRef.current;
    if (!pCam || !oCam || !renderer || !oldControls) return;

    const prevPos = activeCamRef.current.position.clone();
    const prevTarget = oldControls.target.clone();
    const nextCam = cameraMode === 'orthographic' ? oCam : pCam;
    nextCam.position.copy(prevPos);
    nextCam.lookAt(prevTarget);
    activeCamRef.current = nextCam;

    oldControls.dispose();
    const nextControls = new OrbitControls(nextCam, renderer.domElement);
    nextControls.enableDamping = true;
    nextControls.dampingFactor = 0.07;
    nextControls.target.copy(prevTarget);
    nextControls.autoRotate = Boolean(autoRotate);
    nextControls.autoRotateSpeed = 1.6;
    nextControls.update();
    controlsRef.current = nextControls;
  }, [cameraMode]);

  // Upload new mesh buffer
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !meshBuffer) return;
    setParseError('');
    try {
      const cleanup = (r) => {
        if (r.current) {
          scene.remove(r.current);
          r.current.geometry?.dispose?.();
          r.current.material?.dispose?.();
          r.current = null;
        }
      };
      cleanup(meshRef);
      cleanup(wireMeshRef);
      cleanup(edgesRef);
      if (bboxRef.current) {
        scene.remove(bboxRef.current);
        bboxRef.current.dispose?.();
        bboxRef.current = null;
      }

      const { geom, ao } = parseSvMesh(meshBuffer);
      aoDataRef.current = ao;
      updateVertexColors(geom, ao, boneMat, aoStrength);

      const preset = BONE_MATERIALS[boneMat] || BONE_MATERIALS.ivory;
      const effOpacity = boneMat === 'xray' ? Math.min(opacity, 0.55) : opacity;
      const mat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness,
        metalness: preset.metalness,
        transparent: effOpacity < 0.99,
        opacity: effOpacity,
        depthWrite: effOpacity >= 0.99,
        side: THREE.DoubleSide,
      });
      matRef.current = mat;

      const mesh = new THREE.Mesh(geom, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.visible = showSkull;
      scene.add(mesh);
      meshRef.current = mesh;

      const wireMat = new THREE.MeshBasicMaterial({ color: '#22d3ee', wireframe: true, transparent: true, opacity: 0.35 });
      const wireMesh = new THREE.Mesh(geom, wireMat);
      wireMesh.visible = showSkull && wireframe;
      scene.add(wireMesh);
      wireMeshRef.current = wireMesh;

      const edgesGeom = new THREE.EdgesGeometry(geom, 24);
      const edgesMat = new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.45 });
      const edges = new THREE.LineSegments(edgesGeom, edgesMat);
      edges.visible = showSkull && showEdges;
      scene.add(edges);
      edgesRef.current = edges;

      const bbox = new THREE.BoxHelper(mesh, '#22d3ee');
      bbox.visible = showBbox;
      scene.add(bbox);
      bboxRef.current = bbox;
    } catch (err) {
      setParseError(err.message || 'Failed to parse binary skull mesh.');
    }
  }, [meshBuffer]);

  // Live visual property updates (zero mesh re-fetch!)
  useEffect(() => {
    if (meshRef.current) meshRef.current.visible = showSkull;
    if (wireMeshRef.current) wireMeshRef.current.visible = showSkull && wireframe;
    if (edgesRef.current) edgesRef.current.visible = showSkull && showEdges;
    if (bboxRef.current) bboxRef.current.visible = showBbox;
    if (axesRef.current) axesRef.current.visible = showAxes;
  }, [showSkull, wireframe, showEdges, showBbox, showAxes]);

  useEffect(() => {
    if (meshRef.current && aoDataRef.current) {
      updateVertexColors(meshRef.current.geometry, aoDataRef.current, boneMat, aoStrength);
    }
    if (matRef.current) {
      const preset = BONE_MATERIALS[boneMat] || BONE_MATERIALS.ivory;
      const effOpacity = boneMat === 'xray' ? Math.min(opacity, 0.55) : opacity;
      matRef.current.roughness = roughness;
      matRef.current.metalness = preset.metalness;
      matRef.current.opacity = effOpacity;
      matRef.current.transparent = effOpacity < 0.99;
      matRef.current.depthWrite = effOpacity >= 0.99;
      matRef.current.needsUpdate = true;
    }
  }, [boneMat, aoStrength, roughness, opacity]);

  useEffect(() => {
    if (keyLightRef.current) keyLightRef.current.intensity = lightIntensity;
  }, [lightIntensity]);

  useEffect(() => {
    if (sceneRef.current) sceneRef.current.background = new THREE.Color(bgColor);
  }, [bgColor]);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = Boolean(autoRotate);
      controlsRef.current.autoRotateSpeed = 1.6;
    }
  }, [autoRotate]);

  // 3D Surface Ruler via Raycaster
  const handleCanvasClick = (e) => {
    if (!rulerMode || !meshRef.current || !activeCamRef.current || !rendererRef.current) return;
    const rect = rendererRef.current.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, activeCamRef.current);
    const hits = raycaster.intersectObject(meshRef.current, false);
    if (hits.length === 0) return;

    const pt = hits[0].point.clone();
    const rg = rulerGroupRef.current;
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 12, 12),
      new THREE.MeshBasicMaterial({ color: '#22d3ee' })
    );
    dot.position.copy(pt);
    rg.add(dot);

    if (!pendingPt) {
      setPendingPt(pt);
      onToast?.('3D Ruler: click second point on skull surface', 'info');
    } else {
      const lineGeom = new THREE.BufferGeometry().setFromPoints([pendingPt, pt]);
      const line = new THREE.Line(lineGeom, new THREE.LineBasicMaterial({ color: '#34d399' }));
      rg.add(line);

      // Convert normalized mesh space [-0.6..+0.6] (~maxPhysDim) into mm using actual physical volume span
      const maxSpanMm = volumeInfo?.physical_size_mm ? Math.max(...volumeInfo.physical_size_mm) : 180.0;
      const distNorm = pendingPt.distanceTo(pt);
      const distInMm = (distNorm / 1.2) * maxSpanMm;
      setRulers((prev) => [...prev, { id: Date.now(), mm: distInMm }]);
      setPendingPt(null);
      onToast?.(`3D Surface Ruler: ${distInMm.toFixed(1)} mm (research estimate)`, 'success');
    }
  };

  const clearRulers = () => {
    const rg = rulerGroupRef.current;
    if (rg) {
      while (rg.children.length > 0) {
        const c = rg.children[0];
        c.geometry?.dispose?.();
        c.material?.dispose?.();
        rg.remove(c);
      }
    }
    setPendingPt(null);
    setRulers([]);
  };

  return (
    <div ref={wrapperRef} className={`flex flex-col h-full bg-[#0c121e] border border-slate-800 rounded-xl overflow-hidden ${isFullscreen ? 'fixed inset-0 z-50 rounded-none' : ''}`}>
      {/* Top 3D Controls Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-[#101827] border-b border-slate-800 text-[11px]">
        <div className="flex flex-wrap items-center gap-1">
          {[
            ['Front', [0, 0.12, 2.55]],
            ['Rear', [0, 0.15, -2.55]],
            ['Left', [2.55, 0.12, 0]],
            ['Right', [-2.55, 0.12, 0]],
            ['Top', [0, 2.65, 0.15]],
            ['Bottom', [0, -2.65, 0.15]],
            ['Reset', [-1.15, 0.42, 2.35]],
          ].map(([label, pos]) => (
            <button
              key={label}
              title={`Smooth transition to ${label} anatomical view`}
              onClick={() => animateCameraTo(...pos)}
              className="px-2 py-1 rounded bg-slate-800 hover:bg-cyan-500/25 hover:text-cyan-300 border border-slate-700/80 transition active:scale-95"
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            title="Switch Perspective / Orthographic camera projection"
            onClick={() => setCameraMode((m) => (m === 'perspective' ? 'orthographic' : 'perspective'))}
            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-cyan-300 font-medium"
          >
            {cameraMode === 'perspective' ? 'Persp' : 'Ortho'}
          </button>
          <button
            title="3D Surface Ruler (click 2 points on skull)"
            onClick={() => { setRulerMode((v) => !v); setPendingPt(null); }}
            className={`px-2 py-1 rounded border flex items-center gap-1 ${rulerMode ? 'bg-emerald-500/25 text-emerald-300 border-emerald-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}
          >
            <Ruler className="w-3.5 h-3.5" /> 3D Ruler
          </button>
          {rulers.length > 0 && (
            <button title="Clear 3D rulers" onClick={clearRulers} className="p-1 rounded bg-slate-800 hover:bg-red-900/50 border border-slate-700 text-red-300">
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
          <button title="Toggle Auto-Rotate (Space)" onClick={() => setAutoRotate?.(!autoRotate)} className={`p-1 rounded border ${autoRotate ? 'bg-cyan-500/25 text-cyan-300 border-cyan-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>
            <RotateCw className="w-3.5 h-3.5" />
          </button>
          <button title="Show/Hide Skull" onClick={() => setShowSkull((v) => !v)} className={`p-1 rounded border ${showSkull ? 'bg-slate-800 text-slate-200 border-slate-700' : 'bg-amber-950 text-amber-300 border-amber-700'}`}>
            {showSkull ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          </button>
          <button title="Toggle Wireframe" onClick={() => setWireframe((v) => !v)} className={`px-1.5 py-1 rounded border ${wireframe ? 'bg-cyan-500/25 text-cyan-300 border-cyan-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>
            Wire
          </button>
          <button title="Toggle Mesh Feature Edges" onClick={() => setShowEdges((v) => !v)} className={`p-1 rounded border ${showEdges ? 'bg-sky-500/25 text-sky-300 border-sky-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>
            <Grid className="w-3.5 h-3.5" />
          </button>
          <button title="Toggle Bounding Box" onClick={() => setShowBbox((v) => !v)} className={`p-1 rounded border ${showBbox ? 'bg-cyan-500/25 text-cyan-300 border-cyan-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>
            <Box className="w-3.5 h-3.5" />
          </button>
          <button title="Toggle 3D Axes & Orientation Indicator" onClick={() => setShowAxes((v) => !v)} className={`p-1 rounded border ${showAxes ? 'bg-cyan-500/25 text-cyan-300 border-cyan-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>
            <Compass className="w-3.5 h-3.5" />
          </button>
          <button title="Full-Screen 3D Viewer (F)" onClick={handleToggleFullscreen} className="p-1 rounded bg-slate-800 hover:bg-cyan-600/30 border border-slate-700">
            {isFullscreen ? <Minimize2 className="w-3.5 h-3.5 text-cyan-300" /> : <Maximize2 className="w-3.5 h-3.5 text-cyan-300" />}
          </button>
        </div>
      </div>

      {/* PBR Material & Shading Bar */}
      <div className="flex flex-wrap items-center gap-3 px-3 py-1.5 bg-[#0b111d] border-b border-slate-800/80 text-[11px]">
        <select
          title="Bone Material Preset"
          value={boneMat}
          onChange={(e) => setBoneMat(e.target.value)}
          className="px-2 py-0.5 rounded bg-[#070b12] border border-slate-700 text-slate-200"
        >
          {Object.entries(BONE_MATERIALS).map(([k, v]) => (
            <option key={k} value={k}>{v.label}</option>
          ))}
        </select>
        <label className="flex items-center gap-1.5">
          <span className="text-slate-400">Opacity</span>
          <input type="range" min="0.15" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(parseFloat(e.target.value))} className="w-14 accent-cyan-400" />
        </label>
        <label className="flex items-center gap-1.5">
          <span className="text-slate-400">Light</span>
          <input type="range" min="0.6" max="3.6" step="0.1" value={lightIntensity} onChange={(e) => setLightIntensity(parseFloat(e.target.value))} className="w-14 accent-cyan-400" />
        </label>
        <label className="flex items-center gap-1.5">
          <span className="text-slate-400">Rough</span>
          <input type="range" min="0.2" max="0.95" step="0.02" value={roughness} onChange={(e) => setRoughness(parseFloat(e.target.value))} className="w-14 accent-cyan-400" />
        </label>
        <label className="flex items-center gap-1.5">
          <span className="text-slate-400">AO</span>
          <input type="range" min="0" max="1" step="0.04" value={aoStrength} onChange={(e) => setAoStrength(parseFloat(e.target.value))} className="w-14 accent-cyan-400" />
        </label>
        <div className="flex items-center gap-1 ml-auto">
          <span className="text-slate-500">BG:</span>
          {BG_PRESETS.map((b) => (
            <button
              key={b.hex}
              title={`Background: ${b.label}`}
              onClick={() => setBgColor(b.hex)}
              style={{ backgroundColor: b.hex }}
              className={`w-4 h-4 rounded-full border ${bgColor === b.hex ? 'border-cyan-400 scale-110' : 'border-slate-600'}`}
            />
          ))}
        </div>
      </div>

      {/* Interactive WebGL Viewport */}
      <div className="relative flex-1 min-h-[380px]">
        <div
          ref={mountRef}
          onClick={handleCanvasClick}
          className={`w-full h-full ${rulerMode ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}`}
        />

        {!meshBuffer && !parseError && (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-400 pointer-events-none p-6 text-center">
            <Box className="w-9 h-9 text-slate-600 mb-2" />
            <p className="text-sm font-medium text-slate-300">Interactive 3D Skull Viewport Ready</p>
            <p className="text-xs text-slate-500 mt-1">Click "Generate 3D Skull" in the right panel to extract a smooth PBR skull via CUDA GPU Marching Cubes.</p>
          </div>
        )}

        {parseError && (
          <div className="absolute top-3 left-3 bg-red-950/90 border border-red-700 text-red-200 px-3 py-2 rounded text-xs">
            {parseError}
          </div>
        )}

        {showAxes && (
          <div className="absolute top-2.5 right-2.5 bg-slate-950/80 border border-slate-800 rounded-lg px-2.5 py-1.5 text-[10px] font-mono pointer-events-none space-y-0.5">
            <div className="text-slate-400 font-sans font-semibold">3D Axes</div>
            <div><span className="text-red-400">X</span>: R↔L · <span className="text-emerald-400">Y</span>: I↔S · <span className="text-sky-400">Z</span>: P↔A</div>
          </div>
        )}

        {rulers.length > 0 && (
          <div className="absolute top-2.5 left-2.5 bg-slate-950/85 border border-emerald-800/70 rounded-lg px-2.5 py-1.5 text-[11px] font-mono text-emerald-300 pointer-events-none space-y-0.5">
            <div className="text-[10px] text-slate-400 font-sans">3D Surface Rulers (Educational)</div>
            {rulers.map((r, i) => (
              <div key={r.id}>Ruler #{i + 1}: {r.mm.toFixed(1)} mm</div>
            ))}
          </div>
        )}

        {meshInfo && (
          <div className="absolute bottom-2.5 left-2.5 bg-slate-950/85 backdrop-blur border border-slate-800 rounded-lg px-3 py-1.5 text-[11px] text-slate-300 space-y-0.5 pointer-events-none">
            <div className="text-cyan-300 font-semibold">{meshInfo.method}</div>
            <div className="font-mono">
              {meshInfo.triangles?.toLocaleString()} tris · {meshInfo.vertices?.toLocaleString()} verts · {meshInfo.mode_executed}
            </div>
            <div className="text-[10px] text-slate-400 font-mono">
              Total {meshInfo.total_ms?.toFixed(1)} ms · GPU Kern {meshInfo.kernel_ms?.toFixed(2)} ms · H2D {meshInfo.h2d_ms?.toFixed(2) ?? '-'} / D2H {meshInfo.d2h_ms?.toFixed(2) ?? '-'} ms
            </div>
          </div>
        )}
      </div>
    </div>
  );
});

export default SkullViewport3D;
