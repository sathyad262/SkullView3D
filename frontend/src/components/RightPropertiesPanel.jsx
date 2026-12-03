import React, { useState } from 'react';
import {
  Activity,
  Box,
  CheckCircle2,
  Clock,
  Cpu,
  Layers,
  Play,
  RotateCcw,
  Sliders,
  XCircle,
} from 'lucide-react';

const EXEC_MODES = [
  { id: 'cuda', label: 'CUDA GPU (RTX 2050)' },
  { id: 'omp_guided', label: 'OpenMP Guided' },
  { id: 'omp_dynamic', label: 'OpenMP Dynamic' },
  { id: 'omp_static', label: 'OpenMP Static' },
  { id: 'cpu', label: 'Sequential CPU' },
];

const BONE_MATS = [
  ['ivory', 'Ivory Cortical Bone'],
  ['warm', 'Warm Dry Bone'],
  ['plaster', 'Matte Clinical Plaster'],
  ['xray', 'X-Ray Cyan Translucent'],
  ['slate', 'Surgical Blue-Grey'],
];

function HuHistogramSvg({ histogram, huMin, huMax }) {
  const norm = histogram?.normalized;
  const W = 232;
  const H = 74;
  const lo = -1000;
  const hi = 3000;
  const toX = (hu) => Math.max(0, Math.min(W, ((hu - lo) / (hi - lo)) * W));

  // Build smooth SVG area path from real backend HU histogram bins (or gentle placeholder curve before load)
  const pts = norm && norm.length > 4
    ? norm.map((v, i) => [((i + 0.5) / norm.length) * W, H - 4 - v * (H - 12)])
    : Array.from({ length: 48 }, (_, i) => {
        const x = (i / 47) * W;
        const t = i / 47;
        const v = Math.exp(-Math.pow((t - 0.14) / 0.08, 2)) * 0.85 + Math.exp(-Math.pow((t - 0.36) / 0.14, 2)) * 0.25;
        return [x, H - 4 - v * (H - 12)];
      });

  const lineD = pts.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const areaD = `${lineD} L${W},${H} L0,${H} Z`;
  const xMin = toX(huMin);
  const xMax = toX(huMax);

  return (
    <div className="space-y-1">
      <div className="relative rounded-lg bg-[#070b14] border border-slate-800/90 p-1.5 overflow-hidden">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-[76px] block">
          <defs>
            <linearGradient id="huFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.65" />
              <stop offset="100%" stopColor="#0284c7" stopOpacity="0.06" />
            </linearGradient>
          </defs>
          {/* Active HU threshold window highlight */}
          <rect x={xMin} y="0" width={Math.max(2, xMax - xMin)} height={H} fill="rgba(34,211,238,0.12)" />
          <path d={areaD} fill="url(#huFill)" />
          <path d={lineD} fill="none" stroke="#38bdf8" strokeWidth="1.5" />
          {/* Min / Max vertical markers */}
          <line x1={xMin} y1="0" x2={xMin} y2={H} stroke="#22d3ee" strokeWidth="1.4" />
          <circle cx={xMin} cy={H - 5} r="3.5" fill="#22d3ee" stroke="#070b12" strokeWidth="1" />
          <line x1={xMax} y1="0" x2={xMax} y2={H} stroke="#38bdf8" strokeWidth="1.4" />
          <circle cx={xMax} cy={H - 5} r="3.5" fill="#38bdf8" stroke="#070b12" strokeWidth="1" />
        </svg>
        <div className="flex justify-between text-[9.5px] font-mono text-slate-500 px-0.5 pt-0.5">
          <span>-1000</span>
          <span>0</span>
          <span>1000</span>
          <span>2000</span>
          <span>3000</span>
        </div>
      </div>
    </div>
  );
}

export default function RightPropertiesPanel({
  width,
  params,
  updateParam,
  renderCfg,
  setRenderCfg,
  histogram,
  onPreviewSeg,
  onApplySeg,
  onResetParams,
  onGenerateSkull,
  onCancelProcessing,
  segResult,
  reconResult,
  busyState,
  hasSeries,
}) {
  const [subTab, setSubTab] = useState('segmentation'); // segmentation | reconstruction | rendering

  const displayStats = segResult || reconResult?.reconstruction;

  return (
    <aside
      style={{ width: `${width}px` }}
      className="bg-[#0a101d] border-l border-slate-800/90 flex flex-col shrink-0 text-xs overflow-hidden"
    >
      {/* Top 3 Tabs (Exact Mockup Match) */}
      <div className="grid grid-cols-3 gap-1 p-2 bg-[#0e1525] border-b border-slate-800/90 shrink-0">
        {[
          ['segmentation', 'Segmentation'],
          ['reconstruction', 'Reconstruction'],
          ['rendering', 'Rendering'],
        ].map(([id, lbl]) => (
          <button
            key={id}
            onClick={() => setSubTab(id)}
            className={`py-1.5 rounded-lg text-[11px] font-semibold transition ${
              subTab === id
                ? 'bg-gradient-to-r from-cyan-500/30 to-sky-500/25 text-cyan-200 border border-cyan-400/50 shadow-[0_0_10px_rgba(34,211,238,0.15)]'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            {lbl}
          </button>
        ))}
      </div>

      {/* Tab Body */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3.5">
        {subTab === 'segmentation' && (
          <>
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-100 text-xs">Bone Segmentation (HU)</span>
              <button
                title="Reset parameters"
                onClick={onResetParams}
                className="text-[10px] text-slate-400 hover:text-cyan-300 flex items-center gap-1"
              >
                <RotateCcw className="w-3 h-3" /> Reset
              </button>
            </div>

            {/* Min / Max Numeric Inputs */}
            <div className="grid grid-cols-2 gap-2">
              <label className="flex items-center justify-between gap-1.5 bg-[#070b14] border border-slate-800 rounded-lg px-2 py-1">
                <span className="text-[11px] text-slate-400">Min:</span>
                <input
                  type="number"
                  min={-500}
                  max={2000}
                  step={10}
                  value={params.huMin}
                  onChange={(e) => updateParam({ huMin: parseInt(e.target.value || '0', 10) })}
                  className="w-14 bg-transparent text-right font-mono text-slate-100 focus:outline-none"
                />
              </label>
              <label className="flex items-center justify-between gap-1.5 bg-[#070b14] border border-slate-800 rounded-lg px-2 py-1">
                <span className="text-[11px] text-slate-400">Max:</span>
                <input
                  type="number"
                  min={200}
                  max={3500}
                  step={50}
                  value={params.huMax}
                  onChange={(e) => updateParam({ huMax: parseInt(e.target.value || '3000', 10) })}
                  className="w-14 bg-transparent text-right font-mono text-slate-100 focus:outline-none"
                />
              </label>
            </div>

            {/* Real Interactive HU Histogram Curve */}
            <HuHistogramSvg histogram={histogram} huMin={params.huMin} huMax={params.huMax} />

            {/* Min / Max Quick Sliders */}
            <div className="space-y-1">
              <input
                title="Adjust Minimum HU Threshold"
                type="range"
                min={-100}
                max={1400}
                step={10}
                value={params.huMin}
                onChange={(e) => updateParam({ huMin: parseInt(e.target.value, 10) })}
                className="w-full accent-cyan-400 h-1.5"
              />
            </div>

            {/* Gaussian Filter (sigma) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-300 text-[11px]">Gaussian Filter (σ)</span>
                <span className="px-2 py-0.5 rounded bg-[#070b14] border border-slate-800 font-mono text-[11px] text-slate-200 w-12 text-center">
                  {params.gaussSigma.toFixed(1)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={2.2}
                step={0.1}
                value={params.gaussSigma}
                onChange={(e) => updateParam({ gaussSigma: parseFloat(e.target.value) })}
                className="w-full accent-sky-400 h-1.5"
              />
            </div>

            {/* Sensitivity */}
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-300 text-[11px]">Sensitivity</span>
                <span className="px-2 py-0.5 rounded bg-[#070b14] border border-slate-800 font-mono text-[11px] text-slate-200 w-12 text-center">
                  {(1.0 - Math.min(0.95, params.huMin / 1500)).toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={+(1.0 - Math.min(0.95, Math.max(0.05, params.huMin / 1500))).toFixed(2)}
                onChange={(e) => {
                  const sens = parseFloat(e.target.value);
                  updateParam({ huMin: Math.round((1.0 - sens) * 1500) });
                }}
                className="w-full accent-sky-400 h-1.5"
              />
            </div>

            {/* Min Component Size */}
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-300 text-[11px]">Min Component Size</span>
                <span className="px-2 py-0.5 rounded bg-[#070b14] border border-slate-800 font-mono text-[11px] text-slate-200 w-12 text-center">
                  {params.minCompVoxels}
                </span>
              </div>
              <input
                type="range"
                min={20}
                max={3000}
                step={20}
                value={params.minCompVoxels}
                onChange={(e) => updateParam({ minCompVoxels: parseInt(e.target.value, 10) })}
                className="w-full accent-sky-400 h-1.5"
              />
            </div>

            {/* Checkboxes */}
            <div className="space-y-2 pt-0.5">
              <label className="flex items-center gap-2 cursor-pointer text-[11px] text-slate-200">
                <input
                  type="checkbox"
                  checked={params.enableCcl}
                  onChange={(e) => updateParam({ enableCcl: e.target.checked })}
                  className="accent-sky-500 rounded"
                />
                <span>Connected Component Filtering</span>
              </label>
              <label className="flex items-center gap-2 cursor-pointer text-[11px] text-slate-200">
                <input
                  type="checkbox"
                  checked={params.smoothIters > 0}
                  onChange={(e) => updateParam({ smoothIters: e.target.checked ? 2 : 0 })}
                  className="accent-sky-500 rounded"
                />
                <span>Smoothing (Taubin)</span>
              </label>
            </div>

            {/* Preview + Purple Apply Segmentation CTA (Mockup Signature!) */}
            <div className="grid grid-cols-5 gap-2 pt-1">
              <button
                onClick={onPreviewSeg}
                disabled={!hasSeries}
                className="col-span-2 py-2 rounded-lg bg-[#11192b] hover:bg-slate-800 border border-slate-700 text-slate-200 font-medium text-[11px] transition active:scale-95 disabled:opacity-40"
              >
                Preview
              </button>
              <button
                onClick={onApplySeg}
                disabled={!hasSeries || busyState.busy}
                className="col-span-3 py-2 rounded-lg bg-gradient-to-r from-violet-600 to-purple-500 hover:from-violet-500 hover:to-purple-400 text-white font-semibold text-[11px] shadow-lg shadow-purple-500/20 transition active:scale-95 disabled:opacity-40"
              >
                Apply Segmentation
              </button>
            </div>

            {busyState.busy && (
              <div className="p-2.5 rounded-lg bg-cyan-950/40 border border-cyan-800/70 space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-cyan-300 truncate">{busyState.stage}</span>
                  <button onClick={onCancelProcessing} className="text-rose-300 hover:text-rose-200 flex items-center gap-0.5 text-[10px]">
                    <XCircle className="w-3 h-3" /> Cancel
                  </button>
                </div>
                <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                  <div className="h-full bg-gradient-to-r from-cyan-400 to-purple-400 transition-all duration-300" style={{ width: `${busyState.percent}%` }} />
                </div>
              </div>
            )}

            {/* Segmentation Result Card (Exact Mockup Match) */}
            <div className="p-3 rounded-xl bg-[#0e1525] border border-slate-800/90 space-y-2">
              <div className="text-xs font-semibold text-slate-200 border-b border-slate-800 pb-1.5">
                Segmentation Result
              </div>
              <div className="space-y-1.5 text-[11px]">
                <div className="flex items-center justify-between">
                  <span className="text-slate-400 flex items-center gap-1.5"><Box className="w-3.5 h-3.5 text-slate-500" /> Segmented Voxels</span>
                  <span className="font-mono text-slate-100 font-semibold">
                    {displayStats?.bone_voxels ? displayStats.bone_voxels.toLocaleString() : '—'}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400 flex items-center gap-1.5"><Layers className="w-3.5 h-3.5 text-slate-500" /> Bone Volume</span>
                  <span className="font-mono text-slate-100 font-semibold">
                    {displayStats?.bone_volume_cm3 != null ? `${displayStats.bone_volume_cm3.toFixed(2)} cm³` : '—'}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400 flex items-center gap-1.5"><Activity className="w-3.5 h-3.5 text-slate-500" /> Bone Percentage</span>
                  <span className="font-mono text-slate-100 font-semibold">
                    {displayStats?.bone_percent != null ? `${displayStats.bone_percent.toFixed(2)} %` : '—'}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-slate-400 flex items-center gap-1.5"><Clock className="w-3.5 h-3.5 text-slate-500" /> Processing Time</span>
                  <span className="font-mono text-emerald-400 font-semibold">
                    {displayStats?.kernel_ms != null ? `${displayStats.kernel_ms.toFixed(3)} ms` : '—'}
                  </span>
                </div>
              </div>
            </div>
          </>
        )}

        {subTab === 'reconstruction' && (
          <div className="space-y-3">
            <div className="font-semibold text-slate-100 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-cyan-400" /> 3D Reconstruction Engine
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-slate-400">Compute Backend (5 Modes)</label>
              <select
                value={params.execMode}
                onChange={(e) => updateParam({ execMode: e.target.value })}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b14] border border-slate-700 text-xs"
              >
                {EXEC_MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              {[
                ['gpu_mc', 'GPU Marching Cubes'],
                ['cpu_mt', 'CPU Tetrahedra'],
              ].map(([id, lbl]) => (
                <button
                  key={id}
                  onClick={() => updateParam({ reconAlgo: id })}
                  className={`py-1.5 rounded-lg border text-[11px] font-medium ${
                    params.reconAlgo === id ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50' : 'bg-[#0e1525] text-slate-400 border-slate-800'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <label className="flex items-center justify-between cursor-pointer text-[11px]">
              <span className="text-slate-300">Sub-Voxel Edge Interpolation</span>
              <input type="checkbox" checked={params.subVoxel} onChange={(e) => updateParam({ subVoxel: e.target.checked })} className="accent-cyan-400" />
            </label>

            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-300">Voxel Step</span>
                <span className="font-mono text-cyan-300">{params.voxelStep}x</span>
              </div>
              <input type="range" min={1} max={3} step={1} value={params.voxelStep} onChange={(e) => updateParam({ voxelStep: parseInt(e.target.value, 10) })} className="w-full accent-cyan-400" />
            </div>

            <div className="space-y-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-slate-300">Taubin Smoothing Iterations</span>
                <span className="font-mono text-cyan-300">{params.smoothIters}</span>
              </div>
              <input type="range" min={0} max={6} step={1} value={params.smoothIters} onChange={(e) => updateParam({ smoothIters: parseInt(e.target.value, 10) })} className="w-full accent-cyan-400" />
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-slate-400">Mesh Decimation</label>
              <select
                value={params.decimateGrid}
                onChange={(e) => updateParam({ decimateGrid: parseInt(e.target.value, 10) })}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b14] border border-slate-700 text-xs"
              >
                <option value={0}>Off (Full Anatomical Detail)</option>
                <option value={128}>Light (128³ Grid)</option>
                <option value={96}>Medium (96³ Grid)</option>
                <option value={64}>Compact (64³ Grid)</option>
              </select>
            </div>

            <button
              onClick={onGenerateSkull}
              disabled={!hasSeries || busyState.busy}
              className="w-full py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold flex items-center justify-center gap-1.5 transition active:scale-95 disabled:opacity-40"
            >
              <Play className="w-3.5 h-3.5 fill-current" /> Generate 3D Skull
            </button>

            {reconResult && (
              <div className="p-3 rounded-xl bg-[#0e1525] border border-slate-800 space-y-1 text-[11px] font-mono">
                <div className="font-sans font-semibold text-cyan-300 flex items-center gap-1">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" /> Mesh Statistics
                </div>
                <div className="flex justify-between"><span className="text-slate-400 font-sans">Triangles:</span><span>{reconResult.reconstruction.triangles.toLocaleString()}</span></div>
                <div className="flex justify-between"><span className="text-slate-400 font-sans">Vertices:</span><span>{reconResult.reconstruction.vertices.toLocaleString()}</span></div>
                <div className="flex justify-between"><span className="text-slate-400 font-sans">CUDA Kernel:</span><span className="text-emerald-400">{reconResult.reconstruction.kernel_ms.toFixed(2)} ms</span></div>
                <div className="flex justify-between"><span className="text-slate-400 font-sans">Total Time:</span><span>{reconResult.reconstruction.total_ms.toFixed(1)} ms</span></div>
              </div>
            )}
          </div>
        )}

        {subTab === 'rendering' && (
          <div className="space-y-3">
            <div className="font-semibold text-slate-100 flex items-center gap-1.5">
              <Sliders className="w-3.5 h-3.5 text-cyan-400" /> PBR Material & Camera
            </div>

            <div className="space-y-1">
              <label className="text-[11px] text-slate-400">Bone Material Preset</label>
              <select
                value={renderCfg.boneMat}
                onChange={(e) => setRenderCfg((c) => ({ ...c, boneMat: e.target.value }))}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b14] border border-slate-700 text-xs"
              >
                {BONE_MATS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              {[['perspective', 'Perspective'], ['orthographic', 'Orthographic']].map(([id, lbl]) => (
                <button
                  key={id}
                  onClick={() => setRenderCfg((c) => ({ ...c, cameraMode: id }))}
                  className={`py-1.5 rounded-lg border text-[11px] ${
                    renderCfg.cameraMode === id ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50' : 'bg-[#0e1525] text-slate-400 border-slate-800'
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            {[
              ['Light Intensity', 'lightIntensity', 0.6, 3.6, 0.1],
              ['Bone Roughness', 'roughness', 0.2, 0.95, 0.02],
              ['Ambient Occlusion', 'aoStrength', 0.0, 1.0, 0.04],
              ['Transparency', 'transparency', 0.0, 0.85, 0.05],
            ].map(([lbl, key, min, max, step]) => (
              <div key={key} className="space-y-1">
                <div className="flex justify-between text-[11px]">
                  <span className="text-slate-300">{lbl}</span>
                  <span className="font-mono text-cyan-300">{renderCfg[key].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={min} max={max} step={step}
                  value={renderCfg[key]}
                  onChange={(e) => setRenderCfg((c) => ({ ...c, [key]: parseFloat(e.target.value) }))}
                  className="w-full accent-cyan-400"
                />
              </div>
            ))}

            <div className="space-y-1.5 pt-1">
              {[
                ['Show Skull', 'showSkull'],
                ['Show Mesh Feature Edges', 'showEdges'],
                ['Show Bounding Box', 'showBbox'],
                ['Show 3D Axes', 'showAxes'],
              ].map(([lbl, key]) => (
                <label key={key} className="flex items-center justify-between text-[11px] cursor-pointer">
                  <span className="text-slate-300">{lbl}</span>
                  <input
                    type="checkbox"
                    checked={renderCfg[key]}
                    onChange={(e) => setRenderCfg((c) => ({ ...c, [key]: e.target.checked }))}
                    className="accent-cyan-400"
                  />
                </label>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
