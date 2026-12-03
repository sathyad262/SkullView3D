import React, { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  Box,
  Hand,
  Layers,
  Maximize2,
  Minimize2,
  Move,
  Play,
  RotateCw,
  Ruler,
  Scan,
  Sun,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';

const BONE_MATERIALS = {
  ivory: { base: [0.90, 0.84, 0.73], crevice: [0.52, 0.44, 0.33], metalness: 0.04 },
  warm: { base: [0.92, 0.83, 0.67], crevice: [0.56, 0.42, 0.26], metalness: 0.03 },
  plaster: { base: [0.87, 0.88, 0.90], crevice: [0.52, 0.55, 0.60], metalness: 0.01 },
  xray: { base: [0.35, 0.85, 0.96], crevice: [0.08, 0.35, 0.52], metalness: 0.08 },
  slate: { base: [0.64, 0.74, 0.84], crevice: [0.28, 0.36, 0.48], metalness: 0.12 },
};

function parseSvMesh(buffer) {
  const dv = new DataView(buffer);
  const magic = String.fromCharCode(
    dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3),
    dv.getUint8(4), dv.getUint8(5), dv.getUint8(6)
  );
  if (magic !== 'SVMESH1') throw new Error(`Invalid binary mesh format: ${magic}`);
  const vertexCount = dv.getUint32(8, true);
  const indexCount = dv.getUint32(12, true);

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
  return { geom, ao };
}

function updateVertexColors(geom, aoArr, matKey, aoStrength) {
  if (!geom || !aoArr) return;
  const preset = BONE_MATERIALS[matKey] || BONE_MATERIALS.ivory;
  const colorAttr = geom.getAttribute('color');
  const arr = colorAttr.array;
  const [br, bg, bb] = preset.base;
  const [cr, cg, cb] = preset.crevice;
  for (let i = 0; i < aoArr.length; i++) {
    const rawA = Math.min(1.0, Math.max(0.14, aoArr[i]));
    const a = 1.0 - aoStrength + aoStrength * Math.pow(rawA, 1.55);
    arr[i * 3 + 0] = cr + (br - cr) * a;
    arr[i * 3 + 1] = cg + (bg - cg) * a;
    arr[i * 3 + 2] = cb + (bb - cb) * a;
  }
  colorAttr.needsUpdate = true;
}

const VIEWS = [
  ['Front', [0, 0.08, 2.35]],
  ['Left', [2.35, 0.08, 0]],
  ['Right', [-2.35, 0.08, 0]],
  ['Top', [0, 2.45, 0.12]],
  ['Bottom', [0, -2.45, 0.12]],
  ['Rear', [0, 0.12, -2.35]],
];

const HeroSkullViewport3D = forwardRef(function HeroSkullViewport3D(
  { meshBuffer, meshInfo, volumeInfo, autoRotate, setAutoRotate, renderCfg, setRenderCfg, onToast },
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
  const camAnimRef = useRef(null);

  const [displayMode, setDisplayMode] = useState('solid'); // solid | wireframe | overlay
  const [activeView, setActiveView] = useState('Front');
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [rulerMode, setRulerMode] = useState(false);
  const [pendingPt, setPendingPt] = useState(null);
  const [rulers, setRulers] = useState([]);

  const animateCameraTo = (x, y, z, viewName = '') => {
    const cam = activeCamRef.current;
    const controls = controlsRef.current;
    if (!cam || !controls) return;
    if (viewName) setActiveView(viewName);
    camAnimRef.current = {
      startPos: cam.position.clone(),
      endPos: new THREE.Vector3(x, y, z),
      startTarget: controls.target.clone(),
      endTarget: new THREE.Vector3(0, 0, 0),
      startTime: performance.now(),
      duration: 360,
    };
  };

  const zoomStep = (factor) => {
    const cam = activeCamRef.current;
    const controls = controlsRef.current;
    if (!cam || !controls) return;
    const dir = cam.position.clone().sub(controls.target);
    dir.multiplyScalar(factor);
    const len = Math.max(0.75, Math.min(7.0, dir.length()));
    dir.setLength(len);
    cam.position.copy(controls.target).add(dir);
    controls.update();
  };

  const handleToggleFullscreen = () => {
    const el = wrapperRef.current;
    if (!el) return;
    if (!document.fullscreenElement) {
      el.requestFullscreen?.().catch(() => setIsFullscreen((v) => !v));
      setIsFullscreen(true);
    } else {
      document.exitFullscreen?.().catch(() => {});
      setIsFullscreen(false);
    }
  };

  useImperativeHandle(ref, () => ({
    resetCamera: () => animateCameraTo(0, 0.08, 2.35, 'Front'),
    captureScreenshot: () => rendererRef.current?.domElement?.toDataURL('image/png') || null,
    toggleFullscreen: handleToggleFullscreen,
  }));

  useEffect(() => {
    const onFs = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFs);
    return () => document.removeEventListener('fullscreenchange', onFs);
  }, []);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#070b13');
    sceneRef.current = scene;

    const aspect = container.clientWidth / Math.max(1, container.clientHeight);
    const pCam = new THREE.PerspectiveCamera(38, aspect, 0.05, 50);
    pCam.position.set(0, 0.08, 2.35);
    perspCamRef.current = pCam;

    const frustum = 1.45;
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
    renderer.toneMappingExposure = 1.06;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(pCam, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.minDistance = 0.6;
    controls.maxDistance = 8.0;
    controlsRef.current = controls;

    // Warm realistic clinical studio 3-point lighting
    scene.add(new THREE.HemisphereLight('#f5efe6', '#152033', 0.74));

    const keyLight = new THREE.DirectionalLight('#fff4e4', renderCfg.lightIntensity);
    keyLight.position.set(2.2, 2.8, 3.4);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    scene.add(keyLight);
    keyLightRef.current = keyLight;

    const fill = new THREE.DirectionalLight('#93c5fd', 0.62);
    fill.position.set(-2.8, 0.6, 2.0);
    scene.add(fill);

    const rim = new THREE.DirectionalLight('#bae6fd', 0.55);
    rim.position.set(0.2, 1.6, -3.2);
    scene.add(rim);

    const axes = new THREE.AxesHelper(0.85);
    axes.visible = renderCfg.showAxes;
    scene.add(axes);
    axesRef.current = axes;

    const rg = new THREE.Group();
    scene.add(rg);
    rulerGroupRef.current = rg;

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
      if (activeCamRef.current) renderer.render(scene, activeCamRef.current);
    };
    animId = requestAnimationFrame(animate);

    const ro = new ResizeObserver(() => {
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
    });
    ro.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  // Switch Perspective <-> Orthographic
  useEffect(() => {
    const pCam = perspCamRef.current;
    const oCam = orthoCamRef.current;
    const renderer = rendererRef.current;
    const oldControls = controlsRef.current;
    if (!pCam || !oCam || !renderer || !oldControls) return;
    const prevPos = activeCamRef.current.position.clone();
    const prevTarget = oldControls.target.clone();
    const nextCam = renderCfg.cameraMode === 'orthographic' ? oCam : pCam;
    nextCam.position.copy(prevPos);
    nextCam.lookAt(prevTarget);
    activeCamRef.current = nextCam;
    oldControls.dispose();
    const nc = new OrbitControls(nextCam, renderer.domElement);
    nc.enableDamping = true;
    nc.dampingFactor = 0.07;
    nc.target.copy(prevTarget);
    nc.autoRotate = Boolean(autoRotate);
    nc.autoRotateSpeed = 1.6;
    nc.update();
    controlsRef.current = nc;
  }, [renderCfg.cameraMode]);

  // Upload Mesh
  useEffect(() => {
    const scene = sceneRef.current;
    if (!scene || !meshBuffer) return;
    const clear = (r) => {
      if (r.current) {
        scene.remove(r.current);
        r.current.geometry?.dispose?.();
        r.current.material?.dispose?.();
        r.current = null;
      }
    };
    clear(meshRef);
    clear(wireMeshRef);
    clear(edgesRef);
    if (bboxRef.current) {
      scene.remove(bboxRef.current);
      bboxRef.current.dispose?.();
      bboxRef.current = null;
    }

    const { geom, ao } = parseSvMesh(meshBuffer);
    aoDataRef.current = ao;
    updateVertexColors(geom, ao, renderCfg.boneMat, renderCfg.aoStrength);

    const opacity = Math.max(0.15, 1.0 - renderCfg.transparency);
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: renderCfg.roughness,
      metalness: (BONE_MATERIALS[renderCfg.boneMat] || BONE_MATERIALS.ivory).metalness,
      transparent: opacity < 0.99,
      opacity,
      depthWrite: opacity >= 0.99,
      side: THREE.DoubleSide,
    });
    matRef.current = mat;

    const mesh = new THREE.Mesh(geom, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    scene.add(mesh);
    meshRef.current = mesh;

    const wireMat = new THREE.MeshBasicMaterial({ color: '#22d3ee', wireframe: true, transparent: true, opacity: 0.45 });
    const wire = new THREE.Mesh(geom, wireMat);
    scene.add(wire);
    wireMeshRef.current = wire;

    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geom, 24),
      new THREE.LineBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0.42 })
    );
    scene.add(edges);
    edgesRef.current = edges;

    const bbox = new THREE.BoxHelper(mesh, '#22d3ee');
    scene.add(bbox);
    bboxRef.current = bbox;
  }, [meshBuffer]);

  // Sync live display & material settings
  useEffect(() => {
    const show = renderCfg.showSkull;
    if (meshRef.current) meshRef.current.visible = show && displayMode !== 'wireframe';
    if (wireMeshRef.current) wireMeshRef.current.visible = show && (displayMode === 'wireframe' || displayMode === 'overlay');
    if (edgesRef.current) edgesRef.current.visible = show && renderCfg.showEdges;
    if (bboxRef.current) bboxRef.current.visible = renderCfg.showBbox;
    if (axesRef.current) axesRef.current.visible = renderCfg.showAxes;
  }, [displayMode, renderCfg.showSkull, renderCfg.showEdges, renderCfg.showBbox, renderCfg.showAxes, meshBuffer]);

  useEffect(() => {
    if (meshRef.current && aoDataRef.current) {
      updateVertexColors(meshRef.current.geometry, aoDataRef.current, renderCfg.boneMat, renderCfg.aoStrength);
    }
    if (matRef.current) {
      const opacity = Math.max(0.15, 1.0 - renderCfg.transparency);
      matRef.current.roughness = renderCfg.roughness;
      matRef.current.opacity = opacity;
      matRef.current.transparent = opacity < 0.99;
      matRef.current.depthWrite = opacity >= 0.99;
      matRef.current.needsUpdate = true;
    }
    if (keyLightRef.current) keyLightRef.current.intensity = renderCfg.lightIntensity;
  }, [renderCfg.boneMat, renderCfg.aoStrength, renderCfg.roughness, renderCfg.transparency, renderCfg.lightIntensity]);

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = Boolean(autoRotate);
      controlsRef.current.autoRotateSpeed = 1.6;
    }
  }, [autoRotate]);

  const handleSurfaceClick = (e) => {
    if (!rulerMode || !meshRef.current || !activeCamRef.current || !rendererRef.current) return;
    const rect = rendererRef.current.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, activeCamRef.current);
    const hits = ray.intersectObject(meshRef.current, false);
    if (hits.length === 0) return;

    const pt = hits[0].point.clone();
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.018, 12, 12), new THREE.MeshBasicMaterial({ color: '#22d3ee' }));
    dot.position.copy(pt);
    rulerGroupRef.current.add(dot);

    if (!pendingPt) {
      setPendingPt(pt);
      onToast?.('3D Ruler: click second point on skull', 'info');
    } else {
      const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([pendingPt, pt]),
        new THREE.LineBasicMaterial({ color: '#34d399' })
      );
      rulerGroupRef.current.add(line);
      const maxSpan = volumeInfo?.physical_size_mm ? Math.max(...volumeInfo.physical_size_mm) : 180;
      const mm = (pendingPt.distanceTo(pt) / 1.2) * maxSpan;
      setRulers((prev) => [...prev, { id: Date.now(), mm }]);
      setPendingPt(null);
      onToast?.(`3D Ruler: ${mm.toFixed(1)} mm`, 'success');
    }
  };

  return (
    <div
      ref={wrapperRef}
      className={`flex flex-col bg-[#0b111e] border border-slate-800/90 rounded-xl overflow-hidden shadow-xl ${
        isFullscreen ? 'fixed inset-0 z-50 rounded-none' : 'h-full'
      }`}
    >
      {/* Header: Title + Solid/Wireframe/Overlay Pills + Maximize */}
      <div className="flex items-center justify-between px-3 py-1.5 bg-[#0f1727] border-b border-slate-800/80 text-xs">
        <span className="font-semibold text-slate-200">3D Reconstruction</span>
        <div className="flex items-center gap-1.5">
          <div className="flex items-center bg-[#070b14] border border-slate-800 rounded-lg p-0.5 text-[11px]">
            {[
              ['solid', 'Solid'],
              ['wireframe', 'Wireframe'],
              ['overlay', 'Overlay'],
            ].map(([id, lbl]) => (
              <button
                key={id}
                onClick={() => setDisplayMode(id)}
                className={`px-2.5 py-0.5 rounded-md transition ${
                  displayMode === id
                    ? 'bg-gradient-to-r from-sky-500 to-cyan-500 text-slate-950 font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
          <button onClick={handleToggleFullscreen} title="Full Screen 3D (F)" className="p-1 rounded hover:bg-slate-800 text-slate-400 hover:text-cyan-300">
            {isFullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Main WebGL Canvas with Floating Mockup-Exact Docks */}
      <div className="relative flex-1 min-h-[320px] bg-gradient-to-b from-[#070b13] to-[#0a101d]">
        <div
          ref={mountRef}
          onClick={handleSurfaceClick}
          className={`w-full h-full ${rulerMode ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}`}
        />

        {/* Left Floating Vertical Tool Dock */}
        <div className="absolute left-2.5 top-3 flex flex-col gap-1.5 bg-[#0d1526]/85 backdrop-blur border border-slate-800/90 rounded-xl p-1.5">
          {[
            { icon: Hand, tip: 'Orbit Rotate (Left Drag)', active: !rulerMode, onClick: () => setRulerMode(false) },
            { icon: RotateCw, tip: 'Toggle Auto-Rotate (Space)', active: autoRotate, onClick: () => setAutoRotate(!autoRotate) },
            { icon: Move, tip: 'Pan (Right-Click Drag)', active: false, onClick: () => onToast?.('Right-click and drag to pan the 3D skull', 'info') },
            { icon: ZoomIn, tip: 'Zoom In', active: false, onClick: () => zoomStep(0.82) },
            { icon: ZoomOut, tip: 'Zoom Out', active: false, onClick: () => zoomStep(1.22) },
            { icon: Scan, tip: 'Reset Camera Fit (R)', active: false, onClick: () => animateCameraTo(0, 0.08, 2.35, 'Front') },
            { icon: Ruler, tip: '3D Surface Ruler', active: rulerMode, onClick: () => { setRulerMode((v) => !v); setPendingPt(null); } },
            { icon: Box, tip: 'Toggle Bounding Box', active: renderCfg.showBbox, onClick: () => setRenderCfg((c) => ({ ...c, showBbox: !c.showBbox })) },
          ].map((btn, idx) => {
            const Icon = btn.icon;
            return (
              <button
                key={idx}
                title={btn.tip}
                onClick={btn.onClick}
                className={`p-1.5 rounded-lg transition active:scale-95 ${
                  btn.active ? 'bg-cyan-500/25 text-cyan-300 border border-cyan-400/50' : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/80 border border-transparent'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
              </button>
            );
          })}
        </div>

        {/* Top-Right 3D Anatomical Orientation Cube (S / R / A) */}
        <div className="absolute right-3 top-3 pointer-events-none select-none">
          <svg viewBox="0 0 64 64" className="w-12 h-12 drop-shadow-lg">
            <polygon points="32,6 56,18 32,30 8,18" fill="#10b981" fillOpacity="0.22" stroke="#34d399" strokeWidth="1.4" />
            <polygon points="8,18 32,30 32,56 8,44" fill="#ef4444" fillOpacity="0.20" stroke="#f87171" strokeWidth="1.4" />
            <polygon points="56,18 32,30 32,56 56,44" fill="#3b82f6" fillOpacity="0.22" stroke="#60a5fa" strokeWidth="1.4" />
            <text x="32" y="21" textAnchor="middle" fill="#6ee7b7" fontSize="11" fontWeight="bold">S</text>
            <text x="20" y="42" textAnchor="middle" fill="#fca5a5" fontSize="11" fontWeight="bold">R</text>
            <text x="44" y="42" textAnchor="middle" fill="#93c5fd" fontSize="11" fontWeight="bold">A</text>
          </svg>
        </div>

        {/* Right Floating Vertical Anatomical View Presets */}
        <div className="absolute right-2.5 top-20 flex flex-col gap-1.5">
          {VIEWS.map(([lbl, pos]) => {
            const active = activeView === lbl;
            return (
              <button
                key={lbl}
                onClick={() => animateCameraTo(...pos, lbl)}
                className={`w-14 py-1 rounded-lg text-[11px] font-medium border transition active:scale-95 ${
                  active
                    ? 'bg-gradient-to-r from-cyan-500/35 to-sky-500/30 text-cyan-100 border-cyan-400/70 shadow-[0_0_10px_rgba(34,211,238,0.22)]'
                    : 'bg-[#0e1628]/85 text-slate-300 border-slate-700/80 hover:border-cyan-500/50 hover:text-white'
                }`}
              >
                {lbl}
              </button>
            );
          })}
        </div>

        {!meshBuffer && (
          <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-400 pointer-events-none px-8 text-center">
            <Box className="w-10 h-10 text-slate-700 mb-2" />
            <p className="text-sm font-medium text-slate-300">Upload a CQ500 DICOM Folder to Auto-Reconstruct</p>
            <p className="text-xs text-slate-500 mt-1">Or click "Load Sample CQ500" to run the full CUDA GPU pipeline immediately.</p>
          </div>
        )}

        {rulers.length > 0 && (
          <div className="absolute top-3 left-14 bg-slate-950/85 border border-emerald-700/70 rounded-lg px-2.5 py-1 text-[11px] font-mono text-emerald-300">
            3D Ruler: {rulers[rulers.length - 1].mm.toFixed(1)} mm
          </div>
        )}
      </div>

      {/* Bottom Floating Control Strip (Auto-Rotate + Transparency + Quick Icons) */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-[#0f1727] border-t border-slate-800/80 text-[11px]">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setAutoRotate(!autoRotate)}
            className="flex items-center gap-1.5 text-slate-300 hover:text-white"
          >
            <span className={`w-7 h-4 rounded-full p-0.5 flex items-center transition ${autoRotate ? 'bg-cyan-500 justify-end' : 'bg-slate-700 justify-start'}`}>
              <span className="w-3 h-3 rounded-full bg-white block" />
            </span>
            <span>Auto-Rotate</span>
            <Play className="w-3 h-3 text-cyan-400" />
          </button>

          <label className="flex items-center gap-2 text-slate-300">
            <span>Transparency</span>
            <input
              type="range"
              min={0}
              max={0.85}
              step={0.05}
              value={renderCfg.transparency}
              onChange={(e) => setRenderCfg((c) => ({ ...c, transparency: parseFloat(e.target.value) }))}
              className="w-20 accent-cyan-400 h-1"
            />
            <span className="font-mono text-slate-200 w-7">{renderCfg.transparency.toFixed(2)}</span>
          </label>
        </div>

        <div className="flex items-center gap-2">
          {meshInfo && (
            <span className="hidden sm:inline font-mono text-[10px] text-slate-400">
              {meshInfo.triangles?.toLocaleString()} tris · {meshInfo.kernel_ms?.toFixed(2)} ms GPU
            </span>
          )}
          <button
            title="Cycle Lighting Intensity"
            onClick={() => setRenderCfg((c) => ({ ...c, lightIntensity: c.lightIntensity > 2.8 ? 1.4 : +(c.lightIntensity + 0.5).toFixed(1) }))}
            className="p-1 rounded bg-slate-800/80 hover:bg-slate-700 border border-slate-700 text-slate-300"
          >
            <Sun className="w-3.5 h-3.5" />
          </button>
          <button
            title="Toggle Mesh Feature Edges"
            onClick={() => setRenderCfg((c) => ({ ...c, showEdges: !c.showEdges }))}
            className={`p-1 rounded border ${renderCfg.showEdges ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50' : 'bg-slate-800/80 text-slate-300 border-slate-700'}`}
          >
            <Layers className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
});

export default HeroSkullViewport3D;
