import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Box,
  Camera,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  Gauge,
  Grid2x2,
  Layers,
  LayoutDashboard,
  Maximize2,
  Ruler,
  Save,
  Settings,
  Sliders,
  Sparkles,
  Upload,
} from 'lucide-react';
import { api } from './api';
import TopToolbar from './components/TopToolbar';
import DashboardMprGrid from './components/DashboardMprGrid';
import HeroSkullViewport3D from './components/HeroSkullViewport3D';
import CompactBenchmarkWidget from './components/CompactBenchmarkWidget';
import RightPropertiesPanel from './components/RightPropertiesPanel';
import InteractiveSliceViewer from './components/InteractiveSliceViewer';
import MprWorkspace from './components/MprWorkspace';
import DatasetManager from './components/DatasetManager';
import BenchmarkDashboard from './components/BenchmarkDashboard';
import { ConfirmModal, HelpModal, ToastStack } from './components/ToastAndModals';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'dataset', label: 'Dataset Manager', icon: FolderOpen },
  { id: 'viewer', label: 'CT Slice Viewer', icon: Layers },
  { id: 'mpr', label: 'Multi-Planar (MPR)', icon: Grid2x2 },
  { id: 'segment', label: 'Bone Segmentation', icon: Sliders },
  { id: 'recon3d', label: '3D Reconstruction', icon: Box },
  { id: 'measure', label: 'Measurement Tools', icon: Ruler },
  { id: 'benchmark', label: 'GPU Benchmarking', icon: Gauge },
  { id: 'export', label: 'Export Center', icon: Download },
  { id: 'settings', label: 'Settings & About', icon: Settings },
];

const DEFAULT_PARAMS = {
  huMin: 300,
  huMax: 3000,
  gaussSigma: 0.85,
  normalize: false,
  enableCcl: true,
  minCompVoxels: 250,
  execMode: 'cuda',
  reconAlgo: 'gpu_mc',
  subVoxel: true,
  voxelStep: 1,
  smoothIters: 2,
  decimateGrid: 0,
};

const DEFAULT_RENDER_CFG = {
  boneMat: 'ivory',
  cameraMode: 'perspective',
  lightIntensity: 2.15,
  roughness: 0.48,
  aoStrength: 0.88,
  transparency: 0.0,
  showSkull: true,
  showEdges: false,
  showBbox: false,
  showAxes: false,
};

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');

  // Resizable & Collapsible Panels
  const [showLeft, setShowLeft] = useState(true);
  const [showRight, setShowRight] = useState(true);
  const [leftWidth, setLeftWidth] = useState(196);
  const [rightWidth, setRightWidth] = useState(282);
  const resizeRef = useRef(null);

  // Hardware & Pipeline Stage Progress
  const [sysInfo, setSysInfo] = useState(null);
  const [busyState, setBusyState] = useState({ busy: false, stage: 'Ready', percent: 0 });
  const [pipelineStages, setPipelineStages] = useState({
    load: false,
    preprocess: false,
    segment: false,
    reconstruct: false,
    totalMs: 0,
  });
  const abortRef = useRef(null);

  // Toasts & Modals
  const [toasts, setToasts] = useState([]);
  const [helpOpen, setHelpOpen] = useState(false);
  const [confirmResetOpen, setConfirmResetOpen] = useState(false);

  // Dataset / Series / Volume / HU Histogram
  const [folderPath, setFolderPath] = useState('');
  const [scanResult, setScanResult] = useState(null);
  const [selectedSeries, setSelectedSeries] = useState(null);
  const [metadata, setMetadata] = useState(null);
  const [resampleIsotropic, setResampleIsotropic] = useState(false);
  const [maxXyDim, setMaxXyDim] = useState(256);
  const [volumeInfo, setVolumeInfo] = useState(null);
  const [histogram, setHistogram] = useState(null);

  // Slice / MPR / Measurement State
  const [sliceIdx, setSliceIdx] = useState(0);
  const [cross, setCross] = useState({ x: 48, y: 48, z: 48 });
  const [wc, setWc] = useState(400);
  const [ww, setWw] = useState(1800);
  const [showOverlay, setShowOverlay] = useState(false);
  const [useMaskOverlay, setUseMaskOverlay] = useState(false);
  const [invertGray, setInvertGray] = useState(false);
  const [sliceRev, setSliceRev] = useState(0);
  const [measurements, setMeasurements] = useState([]);

  // Parameters + Debounced Live HU Preview + Undo/Redo
  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [debouncedHu, setDebouncedHu] = useState({ min: 300, max: 3000 });
  const [renderCfg, setRenderCfg] = useState(DEFAULT_RENDER_CFG);
  const [autoRotate, setAutoRotate] = useState(false);

  // Results
  const [segResult, setSegResult] = useState(null);
  const [reconResult, setReconResult] = useState(null);
  const [meshBuffer, setMeshBuffer] = useState(null);
  const [benchResult, setBenchResult] = useState(null);
  const [benchHistory, setBenchHistory] = useState([]);
  const [benchTrials, setBenchTrials] = useState(3);
  const [exportHistory, setExportHistory] = useState([]);

  const skullRef = useRef(null);
  const folderUploadInputRef = useRef(null);

  const addToast = useCallback((message, type = 'info') => {
    const id = `${Date.now()}_${Math.random()}`;
    setToasts((prev) => [...prev.slice(-3), { id, message, type }]);
    setTimeout(() => setToasts((prev) => prev.filter((t) => t.id !== id)), 3800);
  }, []);

  const refreshSystem = useCallback(async () => {
    try {
      const info = await api.getSystemInfo();
      setSysInfo(info);
    } catch {
      // handled on action
    }
  }, []);

  useEffect(() => {
    refreshSystem();
  }, [refreshSystem]);

  // Debounced HU overlay preview on slider adjust
  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedHu({ min: params.huMin, max: params.huMax });
      setUseMaskOverlay(false);
      setSliceRev((r) => r + 1);
    }, 200);
    return () => clearTimeout(t);
  }, [params.huMin, params.huMax]);

  // Draggable Left & Right Panel Dividers
  useEffect(() => {
    const onMove = (e) => {
      const r = resizeRef.current;
      if (!r) return;
      if (r.type === 'left') setLeftWidth(Math.max(160, Math.min(280, e.clientX)));
      else if (r.type === 'right') setRightWidth(Math.max(248, Math.min(390, window.innerWidth - e.clientX)));
    };
    const onUp = () => {
      resizeRef.current = null;
      document.body.style.cursor = '';
    };
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, []);

  const updateParam = useCallback((patch) => {
    setParams((prev) => ({ ...prev, ...patch }));
  }, []);

  // =========================================================================
  // AUTOMATIC END-TO-END ANALYSIS PIPELINE WHEN A FOLDER OR SERIES IS LOADED
  // =========================================================================
  const runAutoAnalysisForSeries = useCallback(
    async (ser, overrideParams = null) => {
      const p = overrideParams || params;
      const controller = new AbortController();
      abortRef.current = controller;
      const tStart = performance.now();

      setPipelineStages({ load: false, preprocess: false, segment: false, reconstruct: false, totalMs: 0 });
      try {
        // Stage 1: Select & validate isolated CT series
        setBusyState({ busy: true, stage: `1/5 Loading CT Series (${ser.num_slices} slices)...`, percent: 15 });
        const sel = await api.selectSeries(ser.series_uid);
        setSelectedSeries(sel.series);
        setSliceIdx(sel.series.preview_indices.middle);
        const meta = await api.getMetadata();
        setMetadata(meta);
        setPipelineStages((s) => ({ ...s, load: true }));

        // Stage 2: Build 3D HU Volume + Real HU Histogram (populates Axial/Coronal/Sagittal MPR & Histogram)
        setBusyState({ busy: true, stage: '2/5 Building 3D HU Volume & Histogram...', percent: 35 });
        const volRes = await api.buildVolume(resampleIsotropic, maxXyDim, controller.signal);
        const vol = volRes.volume;
        setVolumeInfo(vol);
        setHistogram(volRes.histogram || null);
        setCross({
          x: Math.floor(vol.width / 2),
          y: Math.floor(vol.height / 2),
          z: Math.floor(vol.depth / 2),
        });
        setSliceRev((r) => r + 1);
        setPipelineStages((s) => ({ ...s, preprocess: true }));

        // Stage 3: CUDA GPU Preprocessing + HU Bone Segmentation + 3D CCL
        setBusyState({ busy: true, stage: '3/5 Running CUDA Bone Segmentation...', percent: 55 });
        const seg = await api.runSegmentation(
          {
            mode: p.execMode,
            hu_min: p.huMin,
            hu_max: p.huMax,
            gauss_sigma: p.gaussSigma,
            normalize: p.normalize,
            enable_ccl: p.enableCcl,
            min_component_voxels: p.minCompVoxels,
          },
          controller.signal
        );
        setSegResult(seg);
        setPipelineStages((s) => ({ ...s, segment: true }));

        // Stage 4: Sub-Voxel GPU Marching Cubes + Taubin Smoothing + Binary WebGL Mesh
        setBusyState({ busy: true, stage: '4/5 Reconstructing 3D Skull on RTX GPU...', percent: 75 });
        const rec = await api.runReconstruction(
          {
            mode: p.execMode,
            recon_algo: p.reconAlgo,
            sub_voxel: p.subVoxel,
            hu_min: p.huMin,
            hu_max: p.huMax,
            gauss_sigma: p.gaussSigma,
            normalize: p.normalize,
            enable_ccl: p.enableCcl,
            min_component_voxels: p.minCompVoxels,
            voxel_step: p.voxelStep,
            smooth_iters: p.smoothIters,
            decimate_grid: p.decimateGrid,
          },
          controller.signal
        );
        setReconResult(rec);
        setExportHistory((prev) => [rec, ...prev.slice(0, 9)]);
        const buf = await api.fetchMeshBuffer(rec.files.mesh_url, controller.signal);
        setMeshBuffer(buf);

        // Stage 5: Real 5-Mode GPU / OpenMP Performance Benchmark on Uploaded Volume
        setBusyState({ busy: true, stage: '5/5 Running 5-Mode CPU / OpenMP / CUDA Benchmark...', percent: 90 });
        const bm = await api.runBenchmark({ hu_min: p.huMin, gauss_sigma: p.gaussSigma, trials: 3 }, controller.signal);
        setBenchResult(bm);
        setBenchHistory((prev) => [bm, ...prev.slice(0, 7)]);
        setExportHistory((prev) => [bm, ...prev.slice(0, 9)]);

        const elapsed = performance.now() - tStart;
        setPipelineStages({
          load: true,
          preprocess: true,
          segment: true,
          reconstruct: true,
          totalMs: rec.reconstruction.total_ms,
        });
        setBusyState({ busy: false, stage: 'Ready', percent: 100 });
        await refreshSystem();
        addToast(
          `Analysis complete: ${rec.reconstruction.triangles.toLocaleString()} tris (${rec.reconstruction.kernel_ms.toFixed(2)} ms GPU kernel, ${(elapsed / 1000).toFixed(1)}s total)`,
          'success'
        );
      } catch (err) {
        if (err.name === 'AbortError') {
          addToast('Analysis cancelled', 'warning');
        } else {
          addToast(err.message || 'Auto-analysis failed', 'error');
        }
        setBusyState({ busy: false, stage: 'Ready', percent: 0 });
      } finally {
        abortRef.current = null;
      }
    },
    [params, resampleIsotropic, maxXyDim, refreshSystem, addToast]
  );

  // Triggered when user uploads a folder via browser folder picker (auto-scans AND runs full analysis!)
  const handleUploadFolder = async (e) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setBusyState({ busy: true, stage: `Uploading & scanning ${files.length} files...`, percent: 10 });
    try {
      const data = await api.uploadDicomFolder(files);
      setScanResult(data);
      addToast(`Uploaded ${data.valid_dicom_files} slices (${data.series_count} series) — running full CUDA analysis...`, 'info');
      setActiveTab('dashboard');
      if (data.series?.length > 0) {
        await runAutoAnalysisForSeries(data.series[0]);
      }
    } catch (err) {
      addToast(err.message || 'Folder upload failed', 'error');
      setBusyState({ busy: false, stage: 'Ready', percent: 0 });
    } finally {
      e.target.value = '';
    }
  };

  // Triggered when user scans a local CQ500 folder path or clicks Sample CQ500 (auto-runs full analysis!)
  const handleScanFolder = async (useSample = false, customPath = null) => {
    setBusyState({
      busy: true,
      stage: useSample ? 'Preparing Sample CQ500 DICOM...' : 'Scanning local CQ500 folder...',
      percent: 10,
    });
    try {
      const target = customPath !== null ? customPath : folderPath;
      const data = await api.scanDicomFolder(target, useSample);
      setScanResult(data);
      addToast(`Found ${data.series_count} series (${data.valid_dicom_files} slices) — running full CUDA analysis...`, 'info');
      setActiveTab('dashboard');
      if (data.series?.length > 0) {
        await runAutoAnalysisForSeries(data.series[0]);
      }
    } catch (err) {
      addToast(err.message || 'DICOM scan failed', 'error');
      setBusyState({ busy: false, stage: 'Ready', percent: 0 });
    }
  };

  // Native Windows Folder Picker -> immediately scans & runs full analysis!
  const handleBrowseAndAnalyze = async () => {
    try {
      setBusyState({ busy: true, stage: 'Waiting for folder selection...', percent: 5 });
      const res = await api.browseLocalFolder();
      if (res?.folder_path) {
        setFolderPath(res.folder_path);
        await handleScanFolder(false, res.folder_path);
      } else {
        setBusyState({ busy: false, stage: 'Ready', percent: 0 });
      }
    } catch (err) {
      addToast(err.message || 'Browse failed', 'error');
      setBusyState({ busy: false, stage: 'Ready', percent: 0 });
    }
  };

  const handlePreviewSeg = () => {
    setShowOverlay(true);
    setUseMaskOverlay(false);
    setDebouncedHu({ min: params.huMin, max: params.huMax });
    setSliceRev((r) => r + 1);
    addToast(`Previewing HU [${params.huMin} .. ${params.huMax}] on CT slices`, 'info');
  };

  // Apply Segmentation -> runs real CUDA segmentation AND rebuilds the 3D skull mesh!
  const handleApplySegAndReconstruct = async () => {
    if (!selectedSeries) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setBusyState({ busy: true, stage: `Applying ${params.execMode.toUpperCase()} Segmentation & 3D Rebuild...`, percent: 35 });
    try {
      const seg = await api.runSegmentation(
        {
          mode: params.execMode,
          hu_min: params.huMin,
          hu_max: params.huMax,
          gauss_sigma: params.gaussSigma,
          normalize: params.normalize,
          enable_ccl: params.enableCcl,
          min_component_voxels: params.minCompVoxels,
        },
        controller.signal
      );
      setSegResult(seg);
      setShowOverlay(true);
      setUseMaskOverlay(true);
      setSliceRev((r) => r + 1);

      setBusyState({ busy: true, stage: 'Extracting updated 3D skull surface...', percent: 72 });
      const rec = await api.runReconstruction(
        {
          mode: params.execMode,
          recon_algo: params.reconAlgo,
          sub_voxel: params.subVoxel,
          hu_min: params.huMin,
          hu_max: params.huMax,
          gauss_sigma: params.gaussSigma,
          normalize: params.normalize,
          enable_ccl: params.enableCcl,
          min_component_voxels: params.minCompVoxels,
          voxel_step: params.voxelStep,
          smooth_iters: params.smoothIters,
          decimate_grid: params.decimateGrid,
        },
        controller.signal
      );
      setReconResult(rec);
      setExportHistory((prev) => [rec, ...prev.slice(0, 9)]);
      const buf = await api.fetchMeshBuffer(rec.files.mesh_url, controller.signal);
      setMeshBuffer(buf);
      setPipelineStages((s) => ({ ...s, segment: true, reconstruct: true, totalMs: rec.reconstruction.total_ms }));
      await refreshSystem();
      addToast(`Updated segmentation & 3D skull (${rec.reconstruction.triangles.toLocaleString()} tris)`, 'success');
    } catch (err) {
      if (err.name !== 'AbortError') addToast(err.message || 'Segmentation failed', 'error');
    } finally {
      setBusyState({ busy: false, stage: 'Ready', percent: 0 });
      abortRef.current = null;
    }
  };

  const handleRunBenchmark = async () => {
    if (!selectedSeries) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setBusyState({ busy: true, stage: 'Running 5-Mode CPU / OpenMP / CUDA Benchmark...', percent: 45 });
    try {
      const bm = await api.runBenchmark({ hu_min: params.huMin, gauss_sigma: params.gaussSigma, trials: benchTrials }, controller.signal);
      setBenchResult(bm);
      setBenchHistory((prev) => [bm, ...prev.slice(0, 7)]);
      setExportHistory((prev) => [bm, ...prev.slice(0, 9)]);
      await refreshSystem();
      addToast('5-Mode GPU Performance Benchmark updated', 'success');
    } catch (err) {
      if (err.name !== 'AbortError') addToast(err.message || 'Benchmark failed', 'error');
    } finally {
      setBusyState({ busy: false, stage: 'Ready', percent: 0 });
      abortRef.current = null;
    }
  };

  const handleBuildVolumeManual = async () => {
    if (!selectedSeries) return;
    setBusyState({ busy: true, stage: 'Rebuilding 3D HU Volume...', percent: 40 });
    try {
      const volRes = await api.buildVolume(resampleIsotropic, maxXyDim);
      setVolumeInfo(volRes.volume);
      setHistogram(volRes.histogram || null);
      setCross({
        x: Math.floor(volRes.volume.width / 2),
        y: Math.floor(volRes.volume.height / 2),
        z: Math.floor(volRes.volume.depth / 2),
      });
      setSliceRev((r) => r + 1);
      addToast(`Rebuilt 3D volume (${volRes.volume.width}×${volRes.volume.height}×${volRes.volume.depth})`, 'success');
    } catch (err) {
      addToast(err.message || 'Volume build failed', 'error');
    } finally {
      setBusyState({ busy: false, stage: 'Ready', percent: 0 });
    }
  };

  const handleSaveWorkspace = useCallback(() => {
    const payload = {
      app: 'SkullView 3D Professional Edition',
      saved_at: new Date().toISOString(),
      series: selectedSeries,
      volume: volumeInfo,
      params,
      renderCfg,
      measurements,
      latest_reconstruction: reconResult?.id || null,
      latest_benchmark: benchResult?.id || null,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `skullview_workspace_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    addToast('Saved workspace session JSON', 'success');
  }, [selectedSeries, volumeInfo, params, renderCfg, measurements, reconResult, benchResult, addToast]);

  const handleScreenshot = useCallback(() => {
    const url = skullRef.current?.captureScreenshot?.();
    if (!url) {
      addToast('Open Dashboard or 3D Reconstruction to capture screenshot', 'warning');
      return;
    }
    const a = document.createElement('a');
    a.href = url;
    a.download = `skullview_3d_${Date.now()}.png`;
    a.click();
    addToast('Saved 3D screenshot PNG', 'success');
  }, [addToast]);

  const handleFullscreen = useCallback(() => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    else document.exitFullscreen?.().catch(() => {});
  }, []);

  // Global Keyboard Shortcuts
  useEffect(() => {
    const onKey = (e) => {
      const tag = (e.target?.tagName || '').toLowerCase();
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'o') {
        e.preventDefault();
        folderUploadInputRef.current?.click();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
        e.preventDefault();
        handleSaveWorkspace();
        return;
      }
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      if (e.key.toLowerCase() === 'r') skullRef.current?.resetCamera?.();
      else if (e.key.toLowerCase() === 'f') handleFullscreen();
      else if (e.key === ' ') { e.preventDefault(); setAutoRotate((v) => !v); }
      else if (e.key === 'ArrowUp' && volumeInfo) { e.preventDefault(); setCross((c) => ({ ...c, z: Math.min(volumeInfo.depth - 1, c.z + 1) })); }
      else if (e.key === 'ArrowDown' && volumeInfo) { e.preventDefault(); setCross((c) => ({ ...c, z: Math.max(0, c.z - 1) })); }
      else if (e.key === '?') setHelpOpen((v) => !v);
      else if (e.key === 'Escape') { setHelpOpen(false); setConfirmResetOpen(false); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [volumeInfo, handleSaveWorkspace, handleFullscreen]);

  const hw = sysInfo?.hardware;

  return (
    <div className="h-screen flex flex-col bg-[#060a12] text-slate-100 overflow-hidden">
      {/* Hidden browser folder upload input (auto-runs full analysis!) */}
      <input
        ref={folderUploadInputRef}
        type="file"
        webkitdirectory=""
        directory=""
        multiple
        onChange={handleUploadFolder}
        className="hidden"
      />

      {/* Row 1: Sleek Top Navigation Header */}
      <TopToolbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        showLeft={showLeft}
        setShowLeft={setShowLeft}
        showRight={showRight}
        setShowRight={setShowRight}
        onHelp={() => setHelpOpen(true)}
        onOpenSettings={() => setActiveTab('settings')}
      />

      {/* Main 3-Column Shell */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Left Navigation Sidebar + System Information Card */}
        {showLeft && (
          <>
            <aside
              style={{ width: `${leftWidth}px` }}
              className="bg-[#090f1c] border-r border-slate-800/90 flex flex-col justify-between p-2.5 shrink-0 overflow-y-auto"
            >
              <nav className="space-y-1">
                {NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  const active = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => setActiveTab(item.id)}
                      className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-medium transition ${
                        active
                          ? 'bg-gradient-to-r from-cyan-500/35 to-sky-600/25 text-white border border-cyan-400/50 shadow-[0_0_12px_rgba(34,211,238,0.18)]'
                          : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent'
                      }`}
                    >
                      <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-cyan-300' : 'text-slate-500'}`} />
                      <span className="truncate">{item.label}</span>
                    </button>
                  );
                })}
              </nav>

              {/* System Information Card (Exact Mockup Match) */}
              <div className="mt-4 p-3 rounded-xl bg-[#0d1424] border border-slate-800/90 space-y-2 text-[11px]">
                <div className="font-semibold text-slate-200 flex items-center justify-between border-b border-slate-800 pb-1.5">
                  <span>System Information</span>
                  <Cpu className="w-3.5 h-3.5 text-cyan-400" />
                </div>
                <div className="space-y-1">
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-500">GPU</span>
                    <span className="font-mono text-emerald-400 text-right truncate">
                      {hw?.gpu_available ? `RTX 2050 (${Math.round((hw.vram_total_mb || 4096) / 1024)} GB)` : 'CPU Mode'}
                    </span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-500">CUDA</span>
                    <span className="font-mono text-slate-200">12.4 (CC {hw?.compute_capability || '8.6'})</span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-500">CPU</span>
                    <span className="font-mono text-slate-200">Intel Core i5 ({hw?.omp_max_threads || 12}T)</span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-500">RAM</span>
                    <span className="font-mono text-slate-200">8 GB</span>
                  </div>
                  <div className="flex justify-between gap-2">
                    <span className="text-slate-500">OS</span>
                    <span className="font-mono text-slate-200">Windows 11</span>
                  </div>
                </div>
              </div>
            </aside>
            <div
              title="Drag to resize sidebar"
              onMouseDown={() => { resizeRef.current = { type: 'left' }; document.body.style.cursor = 'col-resize'; }}
              className="w-1 bg-slate-900 hover:bg-cyan-500/60 cursor-col-resize transition shrink-0"
            />
          </>
        )}

        {/* Center Workspace Column (Dataset Bar + Main View) */}
        <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
          {/* Row 2: Dataset Selection, Instant Upload & Action Bar (Exact Mockup Match) */}
          <div className="px-3 py-2 bg-[#0b111e] border-b border-slate-800/90 flex flex-wrap items-center justify-between gap-2 text-xs shrink-0">
            <div className="flex flex-wrap items-center gap-2">
              {/* Dataset Dropdown / Switcher */}
              <div className="flex items-center gap-1.5 bg-[#070b14] border border-slate-800 rounded-lg px-2.5 py-1">
                <FolderOpen className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                <span className="text-slate-400">Dataset:</span>
                {scanResult?.series?.length > 0 ? (
                  <select
                    value={selectedSeries?.series_uid || ''}
                    onChange={(e) => {
                      const found = scanResult.series.find((s) => s.series_uid === e.target.value);
                      if (found) runAutoAnalysisForSeries(found);
                    }}
                    className="bg-transparent text-slate-100 font-medium focus:outline-none max-w-[230px]"
                  >
                    {scanResult.series.map((s) => (
                      <option key={s.series_uid} value={s.series_uid} className="bg-[#0b111e] text-slate-100">
                        {s.patient_id} / {s.series_description} ({s.num_slices})
                      </option>
                    ))}
                  </select>
                ) : (
                  <span className="text-slate-500">No CT Folder Loaded</span>
                )}
              </div>

              {/* Instant Folder Upload + Local CQ500 Browse + Sample Auto-Analyze */}
              <button
                title="Upload CT DICOM Folder & Automatically Run Full Analysis (Ctrl+O)"
                disabled={busyState.busy}
                onClick={() => folderUploadInputRef.current?.click()}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-gradient-to-r from-cyan-500/25 to-blue-500/25 hover:from-cyan-500/35 hover:to-blue-500/35 border border-cyan-400/50 text-cyan-200 font-semibold transition active:scale-95 disabled:opacity-40"
              >
                <Upload className="w-3.5 h-3.5" /> Upload Folder
              </button>
              <button
                title="Browse Local CQ500 Folder on Disk & Auto-Analyze (Best for Large Datasets)"
                disabled={busyState.busy}
                onClick={handleBrowseAndAnalyze}
                className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-slate-200 transition active:scale-95 disabled:opacity-40"
              >
                <FolderOpen className="w-3.5 h-3.5 text-sky-400" /> Local CQ500
              </button>
              <button
                title="Load Built-In CQ500 Sample & Auto-Run Full CUDA Pipeline"
                disabled={busyState.busy}
                onClick={() => handleScanFolder(true)}
                className="flex items-center gap-1 px-2.5 py-1 rounded-lg bg-violet-500/20 hover:bg-violet-500/30 border border-violet-400/40 text-violet-200 font-medium transition active:scale-95 disabled:opacity-40"
              >
                <Sparkles className="w-3.5 h-3.5" /> Sample CT
              </button>

              {/* Inline Clinical Specs */}
              {selectedSeries && (
                <div className="hidden 2xl:flex items-center gap-3 pl-2 text-[11px] font-mono text-slate-400">
                  <span>Slices: <strong className="text-slate-200">{selectedSeries.num_slices}</strong></span>
                  <span>Size: <strong className="text-slate-200">{selectedSeries.cols} × {selectedSeries.rows}</strong></span>
                  <span>Spacing: <strong className="text-slate-200">{selectedSeries.pixel_spacing[0]} × {selectedSeries.pixel_spacing[1]} × {selectedSeries.slice_spacing} mm</strong></span>
                </div>
              )}
            </div>

            {/* Right Action Buttons (Exact Mockup Match) */}
            <div className="flex items-center gap-1.5">
              <button
                title="Save Workspace JSON (Ctrl+S)"
                onClick={handleSaveWorkspace}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#11192b] hover:bg-slate-800 border border-slate-700/80 text-slate-200 transition active:scale-95"
              >
                <Save className="w-3.5 h-3.5 text-cyan-400" /> <span className="hidden sm:inline">Save Workspace</span>
              </button>
              <button
                title="Capture 3D Screenshot PNG"
                onClick={handleScreenshot}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#11192b] hover:bg-slate-800 border border-slate-700/80 text-slate-200 transition active:scale-95"
              >
                <Camera className="w-3.5 h-3.5 text-sky-400" /> <span className="hidden md:inline">Screenshot</span>
              </button>
              <button
                title="Toggle Full Screen (F)"
                onClick={handleFullscreen}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#11192b] hover:bg-slate-800 border border-slate-700/80 text-slate-200 transition active:scale-95"
              >
                <Maximize2 className="w-3.5 h-3.5 text-slate-300" /> <span className="hidden lg:inline">Full Screen</span>
              </button>
            </div>
          </div>

          {/* Center Scrollable Viewport Area */}
          <main className="flex-1 min-h-0 overflow-y-auto p-2.5">
            {/* DASHBOARD: EXACT MOCKUP 4-QUADRANT CLINICAL RADIOLOGY LAYOUT */}
            {(activeTab === 'dashboard' || activeTab === 'segment') && (
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-2.5 h-full min-h-[640px]">
                {/* Left Column (5/12): Axial + Coronal + Sagittal + Measurement Tools */}
                <div className="xl:col-span-5 flex flex-col min-h-0">
                  <DashboardMprGrid
                    volumeInfo={volumeInfo}
                    cross={cross}
                    setCross={setCross}
                    wc={wc}
                    ww={ww}
                    showOverlay={showOverlay}
                    huMin={debouncedHu.min}
                    huMax={debouncedHu.max}
                    invertGray={invertGray}
                    rev={sliceRev}
                    measurements={measurements}
                    setMeasurements={setMeasurements}
                    onExpandMpr={() => setActiveTab('mpr')}
                    onToast={addToast}
                  />
                </div>

                {/* Right Column (7/12): Hero 3D Skull + GPU Performance Benchmark */}
                <div className="xl:col-span-7 flex flex-col gap-2.5 min-h-0">
                  <div className="flex-1 min-h-[390px]">
                    <HeroSkullViewport3D
                      ref={skullRef}
                      meshBuffer={meshBuffer}
                      meshInfo={reconResult?.reconstruction}
                      volumeInfo={volumeInfo}
                      autoRotate={autoRotate}
                      setAutoRotate={setAutoRotate}
                      renderCfg={renderCfg}
                      setRenderCfg={setRenderCfg}
                      onToast={addToast}
                    />
                  </div>
                  <div className="shrink-0">
                    <CompactBenchmarkWidget
                      benchResult={benchResult}
                      onRunBenchmark={handleRunBenchmark}
                      busy={busyState.busy}
                      hasSeries={Boolean(selectedSeries)}
                    />
                  </div>
                </div>
              </div>
            )}

            {/* DATASET MANAGER */}
            {activeTab === 'dataset' && (
              <DatasetManager
                folderPath={folderPath}
                setFolderPath={setFolderPath}
                onBrowseFolder={handleBrowseAndAnalyze}
                onScanFolder={(sample) => handleScanFolder(sample)}
                onUploadFolder={handleUploadFolder}
                scanResult={scanResult}
                selectedSeries={selectedSeries}
                onSelectSeries={(ser) => runAutoAnalysisForSeries(ser)}
                metadata={metadata}
                resampleIsotropic={resampleIsotropic}
                setResampleIsotropic={setResampleIsotropic}
                maxXyDim={maxXyDim}
                setMaxXyDim={setMaxXyDim}
                volumeInfo={volumeInfo}
                onBuildVolume={handleBuildVolumeManual}
                busy={busyState.busy}
                sliceRev={sliceRev}
              />
            )}

            {/* FULL CT SLICE VIEWER & MEASUREMENT TOOLS */}
            {(activeTab === 'viewer' || activeTab === 'measure') && (
              <div className="h-full min-h-[560px]">
                <InteractiveSliceViewer
                  series={selectedSeries}
                  sliceIdx={sliceIdx}
                  setSliceIdx={setSliceIdx}
                  wc={wc}
                  setWc={setWc}
                  ww={ww}
                  setWw={setWw}
                  huMin={debouncedHu.min}
                  huMax={debouncedHu.max}
                  showOverlay={showOverlay}
                  setShowOverlay={setShowOverlay}
                  useMaskOverlay={useMaskOverlay}
                  invertGray={invertGray}
                  setInvertGray={setInvertGray}
                  sliceRev={sliceRev}
                  measurements={measurements}
                  setMeasurements={setMeasurements}
                  onToast={addToast}
                />
              </div>
            )}

            {/* FULL MULTI-PLANAR (MPR) */}
            {activeTab === 'mpr' && (
              <MprWorkspace
                volumeInfo={volumeInfo}
                series={selectedSeries}
                cross={cross}
                setCross={setCross}
                wc={wc}
                ww={ww}
                showOverlay={showOverlay}
                huMin={debouncedHu.min}
                huMax={debouncedHu.max}
                invertGray={invertGray}
                rev={sliceRev}
                onBuildVolume={handleBuildVolumeManual}
              />
            )}

            {/* FULL-SIZE 3D RECONSTRUCTION */}
            {activeTab === 'recon3d' && (
              <div className="h-full min-h-[580px]">
                <HeroSkullViewport3D
                  ref={skullRef}
                  meshBuffer={meshBuffer}
                  meshInfo={reconResult?.reconstruction}
                  volumeInfo={volumeInfo}
                  autoRotate={autoRotate}
                  setAutoRotate={setAutoRotate}
                  renderCfg={renderCfg}
                  setRenderCfg={setRenderCfg}
                  onToast={addToast}
                />
              </div>
            )}

            {/* FULL GPU BENCHMARKING DASHBOARD */}
            {activeTab === 'benchmark' && (
              <BenchmarkDashboard
                benchResult={benchResult}
                benchHistory={benchHistory}
                onSelectHistory={setBenchResult}
                benchTrials={benchTrials}
                setBenchTrials={setBenchTrials}
                onRunBenchmark={handleRunBenchmark}
                busy={busyState.busy}
                hasSeries={Boolean(selectedSeries)}
              />
            )}

            {/* EXPORT CENTER */}
            {activeTab === 'export' && (
              <div className="space-y-4 max-w-4xl">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="p-5 rounded-xl bg-[#0b111e] border border-slate-800 space-y-3">
                    <h2 className="text-sm font-bold text-cyan-300">3D Skull Mesh Exports (STL / OBJ / JSON)</h2>
                    {reconResult ? (
                      <div className="space-y-2.5 text-xs">
                        <div className="text-slate-400 font-mono">{reconResult.id} · {reconResult.reconstruction.triangles.toLocaleString()} triangles</div>
                        <div className="flex flex-wrap gap-2">
                          <a href={api.downloadUrl(reconResult.files.stl_url)} download className="px-3.5 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold">Download Binary STL</a>
                          <a href={api.downloadUrl(reconResult.files.obj_url)} download className="px-3.5 py-2 rounded-lg bg-blue-500 hover:bg-blue-400 text-slate-950 font-semibold">Download OBJ</a>
                          <a href={api.downloadUrl(reconResult.files.json_url)} download className="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 border border-slate-700">Metadata JSON</a>
                        </div>
                      </div>
                    ) : (
                      <p className="text-xs text-slate-500">Upload a CT folder to generate STL, OBJ, and JSON exports automatically.</p>
                    )}
                  </div>
                  <div className="p-5 rounded-xl bg-[#0b111e] border border-slate-800 space-y-3">
                    <h2 className="text-sm font-bold text-sky-300">Benchmark CSV & Workspace Export</h2>
                    <div className="flex flex-wrap gap-2 text-xs">
                      {benchResult?.files?.csv_url && (
                        <a href={api.downloadUrl(benchResult.files.csv_url)} download className="px-3.5 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold">Download Benchmark CSV</a>
                      )}
                      <button onClick={handleSaveWorkspace} className="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-100">
                        Save Workspace JSON
                      </button>
                    </div>
                  </div>
                </div>
                {exportHistory.length > 0 && (
                  <div className="p-4 rounded-xl bg-[#0b111e] border border-slate-800 space-y-2 text-xs">
                    <h3 className="font-semibold text-slate-200">Session Export History</h3>
                    {exportHistory.map((item) => (
                      <div key={item.id} className="flex flex-wrap items-center justify-between gap-2 py-1.5 border-b border-slate-800/70 last:border-0">
                        <span className="font-mono text-cyan-300">{item.id} <span className="text-slate-500 font-sans">({item.type})</span></span>
                        <div className="flex gap-3">
                          {item.files.stl_url && <a href={api.downloadUrl(item.files.stl_url)} className="text-cyan-400 hover:underline">STL</a>}
                          {item.files.obj_url && <a href={api.downloadUrl(item.files.obj_url)} className="text-blue-400 hover:underline">OBJ</a>}
                          {item.files.csv_url && <a href={api.downloadUrl(item.files.csv_url)} className="text-emerald-400 hover:underline">CSV</a>}
                          <a href={api.downloadUrl(item.files.json_url)} className="text-slate-300 hover:underline">JSON</a>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* SETTINGS & ABOUT */}
            {activeTab === 'settings' && (
              <div className="max-w-3xl p-5 rounded-xl bg-[#0b111e] border border-slate-800 space-y-3 text-xs">
                <h2 className="text-base font-bold text-cyan-300">SkullView 3D Professional Edition — Settings & About</h2>
                <p className="text-slate-300 leading-relaxed">
                  GPU-Accelerated 3D Skull Reconstruction and Medical CT Visualization Workstation powered by C++17, CUDA 12.4 (Compute Capability 8.6), OpenMP (Static / Dynamic / Guided), FastAPI + pydicom, React, Tailwind CSS, Three.js WebGL PBR, and Chart.js.
                </p>
                <div className="p-3 rounded-lg bg-amber-950/35 border border-amber-800/60 text-amber-200">
                  <strong>Medical Disclaimer:</strong> Academic visualization prototype only. Measurements, HU thresholds, and reconstructed 3D meshes are not clinically validated and must not be used for medical diagnosis or surgical planning.
                </div>
              </div>
            )}
          </main>
        </div>

        {/* Right Properties Panel (Segmentation / Reconstruction / Rendering Tabs) */}
        {showRight && (
          <>
            <div
              title="Drag to resize properties panel"
              onMouseDown={() => { resizeRef.current = { type: 'right' }; document.body.style.cursor = 'col-resize'; }}
              className="w-1 bg-slate-900 hover:bg-cyan-500/60 cursor-col-resize transition shrink-0"
            />
            <RightPropertiesPanel
              width={rightWidth}
              params={params}
              updateParam={updateParam}
              renderCfg={renderCfg}
              setRenderCfg={setRenderCfg}
              histogram={histogram}
              onPreviewSeg={handlePreviewSeg}
              onApplySeg={handleApplySegAndReconstruct}
              onResetParams={() => setConfirmResetOpen(true)}
              onGenerateSkull={handleApplySegAndReconstruct}
              onCancelProcessing={() => abortRef.current?.abort()}
              segResult={segResult}
              reconResult={reconResult}
              busyState={busyState}
              hasSeries={Boolean(selectedSeries)}
            />
          </>
        )}
      </div>

      {/* Bottom Clinical Pipeline Status Bar (Exact Mockup Match!) */}
      <footer className="h-7 px-3.5 bg-[#080d17] border-t border-slate-800/90 flex items-center justify-between text-[11px] shrink-0 select-none">
        <div className="flex items-center gap-3 text-slate-400 truncate">
          <span className="flex items-center gap-1.5 text-emerald-400 font-medium">
            <span className={`w-2 h-2 rounded-full ${busyState.busy ? 'bg-cyan-400 animate-pulse' : 'bg-emerald-400'}`} />
            {busyState.busy ? busyState.stage : 'Ready'}
          </span>
          <span className="text-slate-700">|</span>
          <span>CUDA: <strong className={hw?.gpu_available ? 'text-emerald-400' : 'text-amber-400'}>{hw?.gpu_available ? 'Active' : 'Fallback'}</strong></span>
          <span className="text-slate-700">|</span>
          <span>OpenMP: <strong className="text-slate-200">{hw?.omp_max_threads || 12} Threads</strong></span>
          {selectedSeries && (
            <>
              <span className="text-slate-700 hidden sm:inline">|</span>
              <span className="hidden sm:inline">Dataset: <strong className="text-slate-200">{selectedSeries.num_slices} slices loaded</strong></span>
            </>
          )}
        </div>

        {/* Live Pipeline Stage Checkmarks */}
        <div className="hidden md:flex items-center gap-3 text-[11px]">
          {[
            ['Load Dataset', pipelineStages.load],
            ['Preprocess', pipelineStages.preprocess],
            ['Segment', pipelineStages.segment],
            ['Reconstruct', pipelineStages.reconstruct],
          ].map(([lbl, done]) => (
            <span key={lbl} className={`flex items-center gap-1 ${done ? 'text-emerald-400' : 'text-slate-600'}`}>
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>{lbl}</span>
            </span>
          ))}
          {pipelineStages.reconstruct && (
            <span className="font-mono text-slate-400">({pipelineStages.totalMs.toFixed(1)} ms)</span>
          )}
        </div>
      </footer>

      <ToastStack toasts={toasts} onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))} />
      <HelpModal open={helpOpen} onClose={() => setHelpOpen(false)} />
      <ConfirmModal
        open={confirmResetOpen}
        title="Reset Segmentation & Reconstruction Parameters?"
        message="Restore Bone HU range (300–3000 HU), Gaussian sigma (0.85), CCL filtering, GPU Marching Cubes, and Taubin smoothing to clinical defaults?"
        onCancel={() => setConfirmResetOpen(false)}
        onConfirm={() => {
          setParams(DEFAULT_PARAMS);
          setConfirmResetOpen(false);
          addToast('Restored default parameters', 'info');
        }}
      />
    </div>
  );
}
