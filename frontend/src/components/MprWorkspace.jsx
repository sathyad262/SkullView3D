import React, { useRef, useState } from 'react';
import { RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import { api } from '../api';

function MprPane({
  plane,
  title,
  index,
  maxIndex,
  onChangeIndex,
  crossU,
  crossV,
  onPickCrosshair,
  aspectRatio,
  labels, // { top, bottom, left, right }
  wc,
  ww,
  showOverlay,
  huMin,
  huMax,
  invertGray,
  rev,
}) {
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const imgRef = useRef(null);
  const draggingRef = useRef(false);
  const startRef = useRef({ x: 0, y: 0, px: 0, py: 0 });

  const pickAt = (e) => {
    const img = imgRef.current;
    if (!img) return;
    const rect = img.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    onPickCrosshair(u, v);
  };

  return (
    <div className="flex flex-col bg-[#0c121e] border border-slate-800 rounded-xl overflow-hidden">
      <div className="flex items-center justify-between px-3 py-1.5 bg-[#101827] border-b border-slate-800 text-xs">
        <span className="font-semibold text-cyan-300">{title}</span>
        <div className="flex items-center gap-1.5">
          <span className="font-mono text-[11px] text-slate-400">{index + 1} / {maxIndex + 1}</span>
          <button onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))} className="p-0.5 rounded bg-slate-800 hover:bg-slate-700"><ZoomOut className="w-3 h-3" /></button>
          <button onClick={() => setZoom((z) => Math.min(4.0, +(z + 0.25).toFixed(2)))} className="p-0.5 rounded bg-slate-800 hover:bg-slate-700"><ZoomIn className="w-3 h-3" /></button>
          <button onClick={() => { setZoom(1.0); setPan({ x: 0, y: 0 }); }} className="p-0.5 rounded bg-slate-800 hover:bg-slate-700"><RotateCcw className="w-3 h-3" /></button>
        </div>
      </div>

      <div
        className="relative flex-1 min-h-[250px] bg-black overflow-hidden flex items-center justify-center cursor-crosshair select-none"
        onContextMenu={(e) => e.preventDefault()}
        onDoubleClick={() => { setZoom(1.0); setPan({ x: 0, y: 0 }); }}
        onWheel={(e) => {
          e.preventDefault();
          const d = e.deltaY > 0 ? 1 : -1;
          onChangeIndex(Math.max(0, Math.min(maxIndex, index + d)));
        }}
        onMouseDown={(e) => {
          if (e.button === 2 || e.button === 1) {
            draggingRef.current = true;
            startRef.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
          } else if (e.button === 0) {
            pickAt(e);
          }
        }}
        onMouseMove={(e) => {
          if (draggingRef.current) {
            setPan({ x: startRef.current.px + (e.clientX - startRef.current.x), y: startRef.current.py + (e.clientY - startRef.current.y) });
          } else if (e.buttons === 1) {
            pickAt(e);
          }
        }}
        onMouseUp={() => { draggingRef.current = false; }}
        onMouseLeave={() => { draggingRef.current = false; }}
      >
        <div
          className="relative inline-block"
          style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}
        >
          <img
            ref={imgRef}
            draggable={false}
            src={api.getMprUrl(plane, index, { wc, ww, overlay: showOverlay, huMin, huMax, invert: invertGray, rev })}
            alt={title}
            style={{ aspectRatio: String(aspectRatio || 1) }}
            className="max-h-[260px] max-w-full object-fill block"
          />
          <svg className="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 100 100" preserveAspectRatio="none">
            <line x1={crossU * 100} y1="0" x2={crossU * 100} y2="100" stroke="#22d3ee" strokeWidth="0.55" strokeOpacity="0.85" />
            <line x1="0" y1={crossV * 100} x2="100" y2={crossV * 100} stroke="#22d3ee" strokeWidth="0.55" strokeOpacity="0.85" />
          </svg>
        </div>

        {/* Anatomical Orientation Labels (A, P, L, R, S, I) */}
        <span className="absolute top-1.5 left-1/2 -translate-x-1/2 text-[10px] font-bold text-cyan-400 pointer-events-none">{labels.top}</span>
        <span className="absolute bottom-1.5 left-1/2 -translate-x-1/2 text-[10px] font-bold text-cyan-400 pointer-events-none">{labels.bottom}</span>
        <span className="absolute left-2 top-1/2 -translate-y-1/2 text-[10px] font-bold text-cyan-400 pointer-events-none">{labels.left}</span>
        <span className="absolute right-2 top-1/2 -translate-y-1/2 text-[10px] font-bold text-cyan-400 pointer-events-none">{labels.right}</span>
      </div>

      <div className="px-3 py-1.5 bg-[#101827] border-t border-slate-800">
        <input
          type="range"
          min={0}
          max={Math.max(0, maxIndex)}
          value={index}
          onChange={(e) => onChangeIndex(parseInt(e.target.value, 10))}
          className="w-full accent-cyan-400"
        />
      </div>
    </div>
  );
}

export default function MprWorkspace({
  volumeInfo,
  series,
  cross,
  setCross,
  wc,
  ww,
  showOverlay,
  huMin,
  huMax,
  invertGray,
  rev,
  onBuildVolume,
}) {
  if (!series) {
    return (
      <div className="p-10 rounded-xl bg-[#0c121e] border border-slate-800 text-center text-xs text-slate-400">
        Load and select a DICOM CT series to view synchronized Axial, Coronal, and Sagittal Multi-Planar Reconstructions.
      </div>
    );
  }

  if (!volumeInfo) {
    return (
      <div className="p-10 rounded-xl bg-[#0c121e] border border-slate-800 text-center space-y-3">
        <p className="text-sm text-slate-200 font-medium">3D HU Volume required for Coronal & Sagittal MPR</p>
        <p className="text-xs text-slate-400">Build the 3D volume from your selected CT series to enable synchronized 3-plane crosshair navigation.</p>
        <button onClick={onBuildVolume} className="px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs">
          Build 3D HU Volume Now
        </button>
      </div>
    );
  }

  const w = volumeInfo.width;
  const h = volumeInfo.height;
  const d = volumeInfo.depth;
  const [sx, sy, sz] = volumeInfo.spacing_mm;

  const cx = Math.max(0, Math.min(w - 1, cross.x));
  const cy = Math.max(0, Math.min(h - 1, cross.y));
  const cz = Math.max(0, Math.min(d - 1, cross.z));

  const axialAspect = (w * sx) / Math.max(1e-4, h * sy);
  const coronalAspect = (w * sx) / Math.max(1e-4, d * sz);
  const sagittalAspect = (h * sy) / Math.max(1e-4, d * sz);

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 bg-[#0c121e] border border-slate-800 rounded-xl px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-4">
          <span className="font-semibold text-cyan-300">Synchronized Crosshair:</span>
          <span className="font-mono text-slate-200">X={cx}/{w - 1} · Y={cy}/{h - 1} · Z={cz}/{d - 1}</span>
          <span className="font-mono text-slate-400">
            Physical: ({(cx * sx).toFixed(1)}, {(cy * sy).toFixed(1)}, {(cz * sz).toFixed(1)}) mm
          </span>
        </div>
        <button
          onClick={() => setCross({ x: Math.floor(w / 2), y: Math.floor(h / 2), z: Math.floor(d / 2) })}
          className="px-2.5 py-1 rounded bg-slate-800 hover:bg-cyan-600/30 border border-slate-700"
        >
          Center Crosshairs
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <MprPane
          plane="axial"
          title="Axial (XY)"
          index={cz}
          maxIndex={d - 1}
          onChangeIndex={(z) => setCross((c) => ({ ...c, z }))}
          crossU={cx / Math.max(1, w - 1)}
          crossV={cy / Math.max(1, h - 1)}
          onPickCrosshair={(u, v) => setCross((c) => ({ ...c, x: Math.round(u * (w - 1)), y: Math.round(v * (h - 1)) }))}
          aspectRatio={axialAspect}
          labels={{ top: 'A', bottom: 'P', left: 'R', right: 'L' }}
          wc={wc} ww={ww} showOverlay={showOverlay} huMin={huMin} huMax={huMax} invertGray={invertGray} rev={rev}
        />

        <MprPane
          plane="coronal"
          title="Coronal (XZ)"
          index={cy}
          maxIndex={h - 1}
          onChangeIndex={(y) => setCross((c) => ({ ...c, y }))}
          crossU={cx / Math.max(1, w - 1)}
          crossV={1 - cz / Math.max(1, d - 1)}
          onPickCrosshair={(u, v) => setCross((c) => ({ ...c, x: Math.round(u * (w - 1)), z: Math.round((1 - v) * (d - 1)) }))}
          aspectRatio={coronalAspect}
          labels={{ top: 'S', bottom: 'I', left: 'R', right: 'L' }}
          wc={wc} ww={ww} showOverlay={showOverlay} huMin={huMin} huMax={huMax} invertGray={invertGray} rev={rev}
        />

        <MprPane
          plane="sagittal"
          title="Sagittal (YZ)"
          index={cx}
          maxIndex={w - 1}
          onChangeIndex={(x) => setCross((c) => ({ ...c, x }))}
          crossU={cy / Math.max(1, h - 1)}
          crossV={1 - cz / Math.max(1, d - 1)}
          onPickCrosshair={(u, v) => setCross((c) => ({ ...c, y: Math.round(u * (h - 1)), z: Math.round((1 - v) * (d - 1)) }))}
          aspectRatio={sagittalAspect}
          labels={{ top: 'S', bottom: 'I', left: 'A', right: 'P' }}
          wc={wc} ww={ww} showOverlay={showOverlay} huMin={huMin} huMax={huMax} invertGray={invertGray} rev={rev}
        />

        {/* 3D Anatomical Orientation Indicator & Volume Geometry Card */}
        <div className="bg-[#0c121e] border border-slate-800 rounded-xl p-5 flex flex-col justify-between">
          <div className="space-y-2">
            <h3 className="text-sm font-semibold text-cyan-300">3D Anatomical Orientation Indicator</h3>
            <p className="text-xs text-slate-400">
              Visualizing physical slice planes inside the {volumeInfo.physical_size_mm.join(' × ')} mm CT bounding volume.
            </p>
          </div>

          <div className="flex items-center justify-center py-4">
            <svg viewBox="0 0 220 180" className="w-64 h-48">
              {/* Isometric 3D CT volume box */}
              <polygon points="110,18 188,52 110,86 32,52" fill="rgba(34,211,238,0.08)" stroke="#38bdf8" strokeWidth="1.2" />
              <polygon points="32,52 110,86 110,158 32,124" fill="rgba(56,189,248,0.06)" stroke="#38bdf8" strokeWidth="1.2" />
              <polygon points="188,52 110,86 110,158 188,124" fill="rgba(20,184,166,0.08)" stroke="#38bdf8" strokeWidth="1.2" />

              {/* Moving Axial plane indicator */}
              {(() => {
                const fz = 1 - cz / Math.max(1, d - 1);
                const dy = fz * 72;
                return (
                  <polygon
                    points={`110,${18 + dy} 188,${52 + dy} 110,${86 + dy} 32,${52 + dy}`}
                    fill="rgba(34,211,238,0.22)"
                    stroke="#22d3ee"
                    strokeWidth="1.4"
                  />
                );
              })()}

              {/* Anatomical Axes Labels */}
              <text x="110" y="12" textAnchor="middle" fill="#67e8f9" fontSize="11" fontWeight="bold">S (Superior)</text>
              <text x="110" y="174" textAnchor="middle" fill="#67e8f9" fontSize="11" fontWeight="bold">I (Inferior)</text>
              <text x="12" y="92" textAnchor="middle" fill="#93c5fd" fontSize="11" fontWeight="bold">R</text>
              <text x="206" y="92" textAnchor="middle" fill="#93c5fd" fontSize="11" fontWeight="bold">L</text>
              <text x="48" y="34" textAnchor="middle" fill="#5eead4" fontSize="10" fontWeight="bold">A</text>
              <text x="174" y="148" textAnchor="middle" fill="#5eead4" fontSize="10" fontWeight="bold">P</text>
            </svg>
          </div>

          <div className="grid grid-cols-3 gap-2 text-[11px] font-mono text-center">
            <div className="p-2 rounded bg-[#101827] border border-slate-800">
              <div className="text-slate-400">Voxel Spacing</div>
              <div className="text-cyan-300 mt-0.5">{sx}×{sy}×{sz} mm</div>
            </div>
            <div className="p-2 rounded bg-[#101827] border border-slate-800">
              <div className="text-slate-400">Matrix</div>
              <div className="text-slate-200 mt-0.5">{w}×{h}×{d}</div>
            </div>
            <div className="p-2 rounded bg-[#101827] border border-slate-800">
              <div className="text-slate-400">Resampling</div>
              <div className="text-emerald-300 mt-0.5">{volumeInfo.isotropic_resampled ? 'Isotropic' : 'Native'}</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
