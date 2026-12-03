import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  Contrast,
  Crosshair,
  Eye,
  Hexagon,
  MapPin,
  Move,
  RotateCcw,
  Ruler,
  SlidersHorizontal,
  Trash2,
  Triangle,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { api } from '../api';

function distMm(a, b, spX, spY) {
  const dx = (b.x - a.x) * spX;
  const dy = (b.y - a.y) * spY;
  return Math.sqrt(dx * dx + dy * dy);
}

function angleDeg(a, v, c, spX, spY) {
  const ux = (a.x - v.x) * spX;
  const uy = (a.y - v.y) * spY;
  const vx = (c.x - v.x) * spX;
  const vy = (c.y - v.y) * spY;
  const mag = Math.sqrt(ux * ux + uy * uy) * Math.sqrt(vx * vx + vy * vy);
  if (mag < 1e-6) return 0;
  const cos = Math.max(-1, Math.min(1, (ux * vx + uy * vy) / mag));
  return (Math.acos(cos) * 180) / Math.PI;
}

function polygonAreaMm2(pts, spX, spY) {
  if (pts.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    sum += pts[i].x * spX * (pts[j].y * spY) - pts[j].x * spX * (pts[i].y * spY);
  }
  return Math.abs(sum) * 0.5;
}

const TOOLS = [
  { id: 'crosshair', label: 'Crosshair / HU', icon: Crosshair, tip: 'Click CT slice to move crosshair & inspect exact HU value' },
  { id: 'wl', label: 'W/L Drag', icon: SlidersHorizontal, tip: 'Left-click & drag horizontally (Window Width) / vertically (Window Level)' },
  { id: 'pan', label: 'Pan', icon: Move, tip: 'Drag to pan image (right-click drag also pans in any mode)' },
  { id: 'distance', label: 'Distance', icon: Ruler, tip: 'Click 2 points on slice to measure distance in mm' },
  { id: 'angle', label: 'Angle', icon: Triangle, tip: 'Click 3 points (A, Vertex, C) to measure angle in degrees' },
  { id: 'area', label: 'Area', icon: Hexagon, tip: 'Click 3+ vertices then press Finish Polygon to measure area in mm²' },
  { id: 'annotate', label: 'Annotate', icon: MapPin, tip: 'Click on CT slice to place an editable text annotation' },
];

export default function InteractiveSliceViewer({
  series,
  sliceIdx,
  setSliceIdx,
  wc,
  setWc,
  ww,
  setWw,
  huMin,
  huMax,
  showOverlay,
  setShowOverlay,
  useMaskOverlay,
  invertGray,
  setInvertGray,
  sliceRev,
  measurements,
  setMeasurements,
  onToast,
  compact = false,
}) {
  const [activeTool, setActiveTool] = useState('crosshair');
  const [showCrosshair, setShowCrosshair] = useState(true);
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [crossPt, setCrossPt] = useState({ x: 0.5, y: 0.5 }); // normalized 0..1
  const [pixelInfo, setPixelInfo] = useState(null);
  const [pendingPts, setPendingPts] = useState([]);
  const [annotLabel, setAnnotLabel] = useState('Cranial Landmark');
  const [editingId, setEditingId] = useState(null);
  const [editValue, setEditValue] = useState('');

  const imgRef = useRef(null);
  const dragModeRef = useRef(null); // 'pan' | 'wl'
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0, wc: 400, ww: 1800 });
  const hoverTimerRef = useRef(null);

  const spX = series?.pixel_spacing?.[0] || 1.0;
  const spY = series?.pixel_spacing?.[1] || 1.0;
  const imgW = series?.cols || 256;
  const imgH = series?.rows || 256;

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') {
        setPendingPts([]);
        setActiveTool('crosshair');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  if (!series) {
    return (
      <div className="h-full min-h-[360px] flex flex-col items-center justify-center rounded-xl bg-[#0c121e] border border-slate-800 text-slate-400 p-6 text-center">
        <Crosshair className="w-8 h-8 text-slate-600 mb-2" />
        <p className="text-sm font-medium text-slate-300">No CT Series Loaded</p>
        <p className="text-xs text-slate-500 mt-1">Open or scan a CQ500 DICOM dataset to inspect axial slices, HU values, and measurements.</p>
      </div>
    );
  }

  const getNormalizedAndPixel = (e) => {
    const img = imgRef.current;
    if (!img) return null;
    const rect = img.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return null;
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return {
      u,
      v,
      x: Math.round(u * (imgW - 1)),
      y: Math.round(v * (imgH - 1)),
    };
  };

  const queryHuAt = (px, py) => {
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current);
    hoverTimerRef.current = setTimeout(async () => {
      try {
        const info = await api.inspectPixel(px, py, sliceIdx, false);
        setPixelInfo(info);
      } catch {
        // Ignore transient hover errors
      }
    }, 35);
  };

  const handleMouseDown = (e) => {
    if (e.button === 2 || e.button === 1 || (e.button === 0 && activeTool === 'pan')) {
      e.preventDefault();
      dragModeRef.current = 'pan';
      dragStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y, wc, ww };
      return;
    }
    if (e.button === 0 && activeTool === 'wl') {
      e.preventDefault();
      dragModeRef.current = 'wl';
      dragStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y, wc, ww };
      return;
    }
    if (e.button === 0) {
      const pos = getNormalizedAndPixel(e);
      if (!pos) return;
      if (activeTool === 'crosshair') {
        setCrossPt({ x: pos.u, y: pos.v });
        queryHuAt(pos.x, pos.y);
      } else if (activeTool === 'distance') {
        const next = [...pendingPts, pos];
        if (next.length >= 2) {
          const d = distMm(next[0], next[1], spX, spY);
          setMeasurements((prev) => [
            ...prev,
            { id: `dist_${Date.now()}`, type: 'distance', slice: sliceIdx, label: `Dist ${prev.length + 1}`, points: next.slice(0, 2), valueText: `${d.toFixed(2)} mm` },
          ]);
          setPendingPts([]);
          onToast?.(`Measured distance: ${d.toFixed(2)} mm`, 'info');
        } else {
          setPendingPts(next);
        }
      } else if (activeTool === 'angle') {
        const next = [...pendingPts, pos];
        if (next.length >= 3) {
          const deg = angleDeg(next[0], next[1], next[2], spX, spY);
          setMeasurements((prev) => [
            ...prev,
            { id: `ang_${Date.now()}`, type: 'angle', slice: sliceIdx, label: `Angle ${prev.length + 1}`, points: next.slice(0, 3), valueText: `${deg.toFixed(1)}°` },
          ]);
          setPendingPts([]);
          onToast?.(`Measured angle: ${deg.toFixed(1)}°`, 'info');
        } else {
          setPendingPts(next);
        }
      } else if (activeTool === 'area') {
        setPendingPts((prev) => [...prev, pos]);
      } else if (activeTool === 'annotate') {
        const huText = pixelInfo ? ` (${pixelInfo.hu} HU)` : '';
        setMeasurements((prev) => [
          ...prev,
          { id: `ann_${Date.now()}`, type: 'annotation', slice: sliceIdx, label: annotLabel || 'Landmark', points: [pos], valueText: `(${pos.x},${pos.y})${huText}` },
        ]);
        onToast?.(`Placed annotation "${annotLabel}"`, 'info');
      }
    }
  };

  const handleMouseMove = (e) => {
    if (dragModeRef.current === 'pan') {
      setPan({
        x: dragStartRef.current.panX + (e.clientX - dragStartRef.current.x),
        y: dragStartRef.current.panY + (e.clientY - dragStartRef.current.y),
      });
      return;
    }
    if (dragModeRef.current === 'wl') {
      const dx = e.clientX - dragStartRef.current.x;
      const dy = e.clientY - dragStartRef.current.y;
      setWw(Math.max(40, Math.min(4000, Math.round(dragStartRef.current.ww + dx * 4))));
      setWc(Math.max(-1000, Math.min(2000, Math.round(dragStartRef.current.wc - dy * 3))));
      return;
    }
    const pos = getNormalizedAndPixel(e);
    if (pos) queryHuAt(pos.x, pos.y);
  };

  const handleMouseUp = () => {
    dragModeRef.current = null;
  };

  const finishAreaPolygon = () => {
    if (pendingPts.length < 3) {
      onToast?.('Click at least 3 points to measure area.', 'warning');
      return;
    }
    const area = polygonAreaMm2(pendingPts, spX, spY);
    setMeasurements((prev) => [
      ...prev,
      { id: `area_${Date.now()}`, type: 'area', slice: sliceIdx, label: `Area ${prev.length + 1}`, points: [...pendingPts], valueText: `${area.toFixed(1)} mm²` },
    ]);
    setPendingPts([]);
    onToast?.(`Measured polygon area: ${area.toFixed(1)} mm²`, 'info');
  };

  const handleSaveSlicePng = async () => {
    try {
      const url = api.getSliceUrl(sliceIdx, { wc, ww, overlay: showOverlay, huMin, huMax, invert: invertGray, useMask: useMaskOverlay, rev: sliceRev });
      const resp = await fetch(url);
      const blob = await resp.blob();
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `skullview_slice_${sliceIdx + 1}_WC${wc}_WW${ww}.png`;
      a.click();
      URL.revokeObjectURL(a.href);
      onToast?.(`Saved axial slice #${sliceIdx + 1} screenshot`, 'success');
    } catch (err) {
      onToast?.(`Slice export failed: ${err.message}`, 'error');
    }
  };

  const sliceMeasurements = measurements.filter((m) => m.slice === sliceIdx);

  return (
    <div className="flex flex-col h-full bg-[#0c121e] border border-slate-800 rounded-xl overflow-hidden">
      {/* Measurement & Interactive Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-[#101827] border-b border-slate-800 text-xs">
        <div className="flex flex-wrap items-center gap-1">
          {TOOLS.map((t) => {
            const Icon = t.icon;
            const active = activeTool === t.id;
            return (
              <button
                key={t.id}
                title={t.tip}
                onClick={() => { setActiveTool(t.id); setPendingPts([]); }}
                className={`flex items-center gap-1 px-2 py-1 rounded border transition active:scale-95 ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50'
                    : 'bg-slate-800/80 text-slate-300 border-slate-700/80 hover:bg-slate-700'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {!compact && <span>{t.label}</span>}
              </button>
            );
          })}
          {activeTool === 'area' && pendingPts.length >= 3 && (
            <button onClick={finishAreaPolygon} className="px-2 py-1 rounded bg-emerald-500 text-slate-950 font-semibold">
              Finish Polygon ({pendingPts.length})
            </button>
          )}
          {activeTool === 'annotate' && (
            <input
              type="text"
              value={annotLabel}
              onChange={(e) => setAnnotLabel(e.target.value)}
              placeholder="Annotation label"
              className="px-2 py-1 rounded bg-[#070b12] border border-slate-700 text-[11px] w-32"
            />
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button title="Toggle Segmentation Overlay" onClick={() => setShowOverlay(!showOverlay)} className={`px-2 py-1 rounded border flex items-center gap-1 ${showOverlay ? 'bg-amber-500/20 text-amber-300 border-amber-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>
            <Eye className="w-3.5 h-3.5" /> Overlay
          </button>
          <button title="Invert Grayscale" onClick={() => setInvertGray(!invertGray)} className={`px-2 py-1 rounded border flex items-center gap-1 ${invertGray ? 'bg-sky-500/20 text-sky-300 border-sky-500/50' : 'bg-slate-800 text-slate-300 border-slate-700'}`}>
            <Contrast className="w-3.5 h-3.5" /> Invert
          </button>
          <button title="Toggle Crosshair" onClick={() => setShowCrosshair(!showCrosshair)} className={`px-2 py-1 rounded border ${showCrosshair ? 'bg-teal-500/20 text-teal-300 border-teal-500/50' : 'bg-slate-800 text-slate-400 border-slate-700'}`}>
            +
          </button>
          <button title="Zoom Out" onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))} className="p-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700"><ZoomOut className="w-3.5 h-3.5" /></button>
          <span className="font-mono text-[11px] w-10 text-center">{zoom.toFixed(1)}x</span>
          <button title="Zoom In" onClick={() => setZoom((z) => Math.min(5.0, +(z + 0.25).toFixed(2)))} className="p-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700"><ZoomIn className="w-3.5 h-3.5" /></button>
          <button title="Reset Zoom & Pan (or Double-Click Image)" onClick={() => { setZoom(1.0); setPan({ x: 0, y: 0 }); }} className="p-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700"><RotateCcw className="w-3.5 h-3.5" /></button>
          <button title="Save Current Slice PNG Screenshot" onClick={handleSaveSlicePng} className="px-2 py-1 rounded bg-slate-800 hover:bg-teal-600/30 border border-slate-700 flex items-center gap-1">
            <Camera className="w-3.5 h-3.5 text-teal-300" /> PNG
          </button>
        </div>
      </div>

      {/* Main Slice Canvas */}
      <div
        className="relative flex-1 min-h-[330px] bg-black overflow-hidden flex items-center justify-center select-none"
        style={{ cursor: activeTool === 'pan' ? 'grab' : activeTool === 'wl' ? 'ns-resize' : 'crosshair' }}
        onContextMenu={(e) => e.preventDefault()}
        onDoubleClick={() => { setZoom(1.0); setPan({ x: 0, y: 0 }); }}
        onWheel={(e) => {
          e.preventDefault();
          if (e.ctrlKey) {
            setZoom((z) => Math.max(0.5, Math.min(5.0, +(z + (e.deltaY < 0 ? 0.2 : -0.2)).toFixed(2))));
          } else {
            const delta = e.deltaY > 0 ? 1 : -1;
            setSliceIdx((i) => Math.max(0, Math.min(series.num_slices - 1, i + delta)));
          }
        }}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
      >
        <div
          className="relative inline-block"
          style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`, transformOrigin: 'center center' }}
        >
          <img
            ref={imgRef}
            draggable={false}
            src={api.getSliceUrl(sliceIdx, { wc, ww, overlay: showOverlay, huMin, huMax, invert: invertGray, useMask: useMaskOverlay, rev: sliceRev })}
            alt={`Axial CT Slice ${sliceIdx + 1}`}
            className={`${compact ? 'w-[280px] h-[280px]' : 'w-[400px] h-[400px]'} max-w-full max-h-full object-contain block`}
          />

          {/* SVG Vector Overlay for Crosshair & Medical Measurements */}
          <svg className="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 100 100" preserveAspectRatio="none">
            {showCrosshair && (
              <>
                <line x1={crossPt.x * 100} y1="0" x2={crossPt.x * 100} y2="100" stroke="#22d3ee" strokeWidth="0.35" strokeOpacity="0.8" />
                <line x1="0" y1={crossPt.y * 100} x2="100" y2={crossPt.y * 100} stroke="#22d3ee" strokeWidth="0.35" strokeOpacity="0.8" />
              </>
            )}

            {sliceMeasurements.map((m) => {
              if (m.type === 'distance' && m.points.length === 2) {
                const [a, b] = m.points;
                return (
                  <g key={m.id}>
                    <line x1={a.u * 100} y1={a.v * 100} x2={b.u * 100} y2={b.v * 100} stroke="#34d399" strokeWidth="0.7" />
                    <circle cx={a.u * 100} cy={a.v * 100} r="1.1" fill="#34d399" />
                    <circle cx={b.u * 100} cy={b.v * 100} r="1.1" fill="#34d399" />
                    <text x={(a.u + b.u) * 50 + 1} y={(a.v + b.v) * 50 - 1} fill="#6ee7b7" fontSize="3.2" fontFamily="monospace">
                      {m.valueText}
                    </text>
                  </g>
                );
              }
              if (m.type === 'angle' && m.points.length === 3) {
                const [a, v, c] = m.points;
                return (
                  <g key={m.id}>
                    <line x1={v.u * 100} y1={v.v * 100} x2={a.u * 100} y2={a.v * 100} stroke="#fbbf24" strokeWidth="0.7" />
                    <line x1={v.u * 100} y1={v.v * 100} x2={c.u * 100} y2={c.v * 100} stroke="#fbbf24" strokeWidth="0.7" />
                    <circle cx={v.u * 100} cy={v.v * 100} r="1.2" fill="#fbbf24" />
                    <text x={v.u * 100 + 1.5} y={v.v * 100 - 1.5} fill="#fde68a" fontSize="3.2" fontFamily="monospace">
                      {m.valueText}
                    </text>
                  </g>
                );
              }
              if (m.type === 'area' && m.points.length >= 3) {
                const poly = m.points.map((p) => `${p.u * 100},${p.v * 100}`).join(' ');
                const cx = m.points.reduce((s, p) => s + p.u, 0) / m.points.length;
                const cy = m.points.reduce((s, p) => s + p.v, 0) / m.points.length;
                return (
                  <g key={m.id}>
                    <polygon points={poly} fill="rgba(56,189,248,0.22)" stroke="#38bdf8" strokeWidth="0.65" />
                    <text x={cx * 100} y={cy * 100} fill="#bae6fd" fontSize="3.0" fontFamily="monospace" textAnchor="middle">
                      {m.valueText}
                    </text>
                  </g>
                );
              }
              if (m.type === 'annotation' && m.points.length >= 1) {
                const p = m.points[0];
                return (
                  <g key={m.id}>
                    <circle cx={p.u * 100} cy={p.v * 100} r="1.3" fill="#f472b6" />
                    <text x={p.u * 100 + 1.8} y={p.v * 100 - 1} fill="#fbcfe8" fontSize="3.0" fontFamily="sans-serif">
                      {m.label}
                    </text>
                  </g>
                );
              }
              return null;
            })}

            {pendingPts.map((p, idx) => (
              <circle key={idx} cx={p.u * 100} cy={p.v * 100} r="1.3" fill="#fb7185" />
            ))}
          </svg>
        </div>

        {/* Clinical Orientation & Telemetry HUDs */}
        <div className="absolute top-2 left-2 bg-slate-950/85 border border-slate-800/80 px-2 py-0.5 rounded text-[10px] font-mono text-slate-200 pointer-events-none">
          Slice <span className="text-cyan-300 font-bold">{sliceIdx + 1}</span>/{series.num_slices} · {imgW}×{imgH}
        </div>
        <div className="absolute top-2 right-2 bg-slate-950/85 border border-slate-800/80 px-2 py-0.5 rounded text-[10px] font-mono text-slate-300 pointer-events-none">
          WL {wc} · WW {ww}{invertGray ? ' · INV' : ''}
        </div>
        <div className="absolute bottom-2 right-2 bg-slate-950/85 border border-slate-800/80 px-2 py-0.5 rounded text-[10px] font-mono text-slate-400 pointer-events-none">
          {spX}×{spY}×{series.slice_spacing} mm
        </div>
        <div className="absolute top-1.5 left-1/2 -translate-x-1/2 text-[10px] font-bold text-cyan-400/80 pointer-events-none">A</div>
        <div className="absolute bottom-1.5 left-1/2 -translate-x-1/2 text-[10px] font-bold text-cyan-400/80 pointer-events-none">P</div>
        <div className="absolute left-2 top-1/2 -translate-y-1/2 text-[10px] font-bold text-cyan-400/80 pointer-events-none">R</div>
        <div className="absolute right-2 top-1/2 -translate-y-1/2 text-[10px] font-bold text-cyan-400/80 pointer-events-none">L</div>

        {pixelInfo && (
          <div className="absolute bottom-2 left-2 bg-slate-950/85 border border-slate-800 px-2.5 py-1 rounded text-[11px] font-mono text-cyan-200 pointer-events-none">
            ({pixelInfo.x}, {pixelInfo.y}, {pixelInfo.z}) · <span className="text-amber-300 font-bold">{pixelInfo.hu} HU</span> · I={pixelInfo.intensity_8bit} · [{pixelInfo.physical_mm.join(', ')} mm]
          </div>
        )}
      </div>

      {/* Bottom Slice Navigation & W/L Quick Strip */}
      <div className="px-3 py-2 bg-[#101827] border-t border-slate-800 space-y-2 text-xs">
        <div className="flex items-center gap-2">
          <button onClick={() => setSliceIdx(Math.max(0, sliceIdx - 5))} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700">-5</button>
          <button onClick={() => setSliceIdx(Math.max(0, sliceIdx - 1))} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700">Prev</button>
          <input
            type="range"
            min={0}
            max={Math.max(0, series.num_slices - 1)}
            value={sliceIdx}
            onChange={(e) => setSliceIdx(parseInt(e.target.value, 10))}
            className="flex-1 accent-cyan-400"
          />
          <button onClick={() => setSliceIdx(Math.min(series.num_slices - 1, sliceIdx + 1))} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700">Next</button>
          <button onClick={() => setSliceIdx(Math.min(series.num_slices - 1, sliceIdx + 5))} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700">+5</button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-1.5">
              <span className="text-slate-400">WL</span>
              <input type="range" min={-1000} max={1800} value={wc} onChange={(e) => setWc(parseInt(e.target.value, 10))} className="w-20 accent-cyan-400" />
            </label>
            <label className="flex items-center gap-1.5">
              <span className="text-slate-400">WW</span>
              <input type="range" min={50} max={4000} value={ww} onChange={(e) => setWw(parseInt(e.target.value, 10))} className="w-20 accent-cyan-400" />
            </label>
            {[['Bone', 400, 1800], ['Brain', 40, 80], ['Soft', 50, 350]].map(([l, c, w]) => (
              <button key={l} onClick={() => { setWc(c); setWw(w); }} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-cyan-600/30 border border-slate-700">
                {l}
              </button>
            ))}
          </div>
          <span className="text-[10px] text-amber-300/80">Research/educational measurements — not for clinical diagnosis</span>
        </div>

        {/* Editable Measurements List */}
        {!compact && measurements.length > 0 && (
          <div className="pt-1.5 border-t border-slate-800/80 max-h-28 overflow-y-auto space-y-1">
            {measurements.map((m) => (
              <div key={m.id} className="flex items-center justify-between gap-2 px-2 py-1 rounded bg-[#0a101b] text-[11px]">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="uppercase text-[9px] px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300">{m.type}</span>
                  {editingId === m.id ? (
                    <input
                      value={editValue}
                      onChange={(e) => setEditValue(e.target.value)}
                      onBlur={() => {
                        setMeasurements((prev) => prev.map((x) => (x.id === m.id ? { ...x, label: editValue || x.label } : x)));
                        setEditingId(null);
                      }}
                      onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }}
                      autoFocus
                      className="px-1.5 py-0.5 rounded bg-slate-900 border border-cyan-500 text-xs w-36"
                    />
                  ) : (
                    <button
                      title="Click to rename"
                      onClick={() => { setEditingId(m.id); setEditValue(m.label); }}
                      className="text-slate-200 hover:text-cyan-300 truncate"
                    >
                      {m.label}
                    </button>
                  )}
                  <span className="font-mono text-emerald-300">{m.valueText}</span>
                  <button onClick={() => setSliceIdx(m.slice)} className="text-slate-500 hover:text-slate-300 font-mono">
                    (Z#{m.slice + 1})
                  </button>
                </div>
                <button
                  title="Delete measurement"
                  onClick={() => setMeasurements((prev) => prev.filter((x) => x.id !== m.id))}
                  className="text-slate-500 hover:text-red-400 p-0.5"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
