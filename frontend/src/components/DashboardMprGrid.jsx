import React, { useRef, useState } from 'react';
import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Hexagon,
  MapPin,
  Maximize2,
  Pencil,
  Ruler,
  Trash2,
  Triangle,
} from 'lucide-react';
import { api } from '../api';

function distMm2D(a, b, spU, spV) {
  const dx = (b.px - a.px) * spU;
  const dy = (b.py - a.py) * spV;
  return Math.sqrt(dx * dx + dy * dy);
}

function angleDeg2D(a, v, c, spU, spV) {
  const ux = (a.px - v.px) * spU;
  const uy = (a.py - v.py) * spV;
  const vx = (c.px - v.px) * spU;
  const vy = (c.py - v.py) * spV;
  const mag = Math.sqrt(ux * ux + uy * uy) * Math.sqrt(vx * vx + vy * vy);
  if (mag < 1e-6) return 0;
  return (Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy) / mag))) * 180) / Math.PI;
}

function areaMm2(pts, spU, spV) {
  if (pts.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const j = (i + 1) % pts.length;
    sum += pts[i].px * spU * (pts[j].py * spV) - pts[j].px * spU * (pts[i].py * spV);
  }
  return Math.abs(sum) * 0.5;
}

const TOOL_BUTTONS = [
  { id: 'distance', label: 'Distance', icon: Ruler, hint: 'Click two points on any view to measure distance' },
  { id: 'angle', label: 'Angle', icon: Triangle, hint: 'Click three points (A, Vertex, C) on any view to measure angle' },
  { id: 'area', label: 'Area', icon: Hexagon, hint: 'Click 3+ points on a view, then click Finish to compute area' },
  { id: 'point', label: 'Point', icon: Crosshair, hint: 'Click any view to synchronize 3D MPR crosshairs & coordinates' },
  { id: 'hu', label: 'HU', icon: Activity, hint: 'Click any view to inspect exact Hounsfield Unit (HU) density' },
  { id: 'annotate', label: 'Annotate', icon: MapPin, hint: 'Click any view to place an anatomical text marker' },
];

const DOT_COLORS = ['#a855f7', '#22c55e', '#facc15', '#38bdf8', '#f472b6'];

function MiniMprCard({
  plane,
  title,
  index,
  maxIndex,
  onChangeIndex,
  crossU,
  crossV,
  vColor,
  hColor,
  labels,
  dimU,
  dimV,
  spU,
  spV,
  aspectRatio,
  wc,
  ww,
  showOverlay,
  huMin,
  huMax,
  invertGray,
  rev,
  hasVolume,
  activeTool,
  pendingPts,
  planeMeasurements,
  onPlaneClick,
  onExpand,
}) {
  const imgRef = useRef(null);

  const handleClick = (e) => {
    const img = imgRef.current;
    if (!img) return;
    const rect = img.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    onPlaneClick(plane, u, v, Math.round(u * (dimU - 1)), Math.round(v * (dimV - 1)), spU, spV);
  };

  return (
    <div className="flex flex-col bg-[#0b111e] border border-slate-800/90 rounded-xl overflow-hidden shadow-lg">
      {/* Header */}
      <div className="flex items-center justify-between px-2.5 py-1.5 bg-[#0f1727] border-b border-slate-800/80 text-[11px]">
        <span className="font-semibold text-slate-200">{title}</span>
        <div className="flex items-center gap-1.5">
          <span className="text-[10px] text-slate-500 uppercase tracking-wider">MPR</span>
          <button
            title={`Expand ${title}`}
            onClick={onExpand}
            className="p-0.5 rounded hover:bg-slate-800 text-slate-400 hover:text-cyan-300"
          >
            <Maximize2 className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* Canvas */}
      <div
        className="relative flex-1 min-h-[155px] bg-black flex items-center justify-center overflow-hidden cursor-crosshair select-none"
        onWheel={(e) => {
          e.preventDefault();
          const d = e.deltaY > 0 ? 1 : -1;
          onChangeIndex(Math.max(0, Math.min(maxIndex, index + d)));
        }}
        onClick={handleClick}
      >
        {hasVolume ? (
          <div className="relative h-full w-full flex items-center justify-center p-1.5">
            <div className="relative inline-block max-h-full max-w-full">
              <img
                ref={imgRef}
                draggable={false}
                src={api.getMprUrl(plane, index, { wc, ww, overlay: showOverlay, huMin, huMax, invert: invertGray, rev })}
                alt={title}
                style={{ aspectRatio: String(aspectRatio || 1) }}
                className="h-[152px] max-w-full object-contain block rounded-sm"
              />
              <svg className="absolute inset-0 w-full h-full pointer-events-none" viewBox="0 0 100 100" preserveAspectRatio="none">
                <line x1={crossU * 100} y1="0" x2={crossU * 100} y2="100" stroke={vColor} strokeWidth="0.65" strokeOpacity="0.82" />
                <line x1="0" y1={crossV * 100} x2="100" y2={crossV * 100} stroke={hColor} strokeWidth="0.65" strokeOpacity="0.82" />

                {planeMeasurements.map((m) => {
                  if (m.type === 'distance' && m.points.length === 2) {
                    const [a, b] = m.points;
                    return (
                      <g key={m.id}>
                        <line x1={a.u * 100} y1={a.v * 100} x2={b.u * 100} y2={b.v * 100} stroke={m.color} strokeWidth="1.0" />
                        <circle cx={a.u * 100} cy={a.v * 100} r="1.6" fill={m.color} />
                        <circle cx={b.u * 100} cy={b.v * 100} r="1.6" fill={m.color} />
                      </g>
                    );
                  }
                  if (m.type === 'angle' && m.points.length === 3) {
                    const [a, v, c] = m.points;
                    return (
                      <g key={m.id}>
                        <line x1={v.u * 100} y1={v.v * 100} x2={a.u * 100} y2={a.v * 100} stroke={m.color} strokeWidth="1.0" />
                        <line x1={v.u * 100} y1={v.v * 100} x2={c.u * 100} y2={c.v * 100} stroke={m.color} strokeWidth="1.0" />
                      </g>
                    );
                  }
                  if (m.type === 'area' && m.points.length >= 3) {
                    return (
                      <polygon
                        key={m.id}
                        points={m.points.map((p) => `${p.u * 100},${p.v * 100}`).join(' ')}
                        fill="rgba(250,204,21,0.18)"
                        stroke={m.color}
                        strokeWidth="0.9"
                      />
                    );
                  }
                  if ((m.type === 'annotate' || m.type === 'hu' || m.type === 'point') && m.points[0]) {
                    return <circle key={m.id} cx={m.points[0].u * 100} cy={m.points[0].v * 100} r="1.8" fill={m.color} />;
                  }
                  return null;
                })}

                {pendingPts.map((p, i) => (
                  <circle key={i} cx={p.u * 100} cy={p.v * 100} r="1.8" fill="#fb7185" />
                ))}
              </svg>
            </div>
          </div>
        ) : (
          <span className="text-[11px] text-slate-600">Upload CT folder to view {title}</span>
        )}

        {/* Orientation Labels (A, P, R, L, S, I) */}
        <span className="absolute top-1 left-1/2 -translate-x-1/2 text-[10px] font-bold text-slate-300 pointer-events-none">{labels.top}</span>
        <span className="absolute bottom-1 left-1/2 -translate-x-1/2 text-[10px] font-bold text-slate-300 pointer-events-none">{labels.bottom}</span>
        <span className="absolute left-1.5 top-1/2 -translate-y-1/2 text-[10px] font-bold text-slate-300 pointer-events-none">{labels.left}</span>
        <span className="absolute right-1.5 top-1/2 -translate-y-1/2 text-[10px] font-bold text-slate-300 pointer-events-none">{labels.right}</span>
      </div>

      {/* Bottom Slider Bar */}
      <div className="flex items-center gap-1.5 px-2.5 py-1.5 bg-[#0f1727] border-t border-slate-800/80 text-[11px]">
        <button onClick={() => onChangeIndex(Math.max(0, index - 1))} className="text-slate-400 hover:text-cyan-300">
          <ChevronLeft className="w-3.5 h-3.5" />
        </button>
        <button onClick={() => onChangeIndex(Math.min(maxIndex, index + 1))} className="text-slate-400 hover:text-cyan-300">
          <ChevronRight className="w-3.5 h-3.5" />
        </button>
        <span className="font-mono text-slate-300 min-w-[54px]">
          {hasVolume ? `${index + 1} / ${maxIndex + 1}` : '0 / 0'}
        </span>
        <input
          type="range"
          min={0}
          max={Math.max(0, maxIndex)}
          value={index}
          disabled={!hasVolume}
          onChange={(e) => onChangeIndex(parseInt(e.target.value, 10))}
          className="flex-1 accent-sky-400 h-1"
        />
      </div>
    </div>
  );
}

export default function DashboardMprGrid({
  volumeInfo,
  cross,
  setCross,
  wc,
  ww,
  showOverlay,
  huMin,
  huMax,
  invertGray,
  rev,
  measurements,
  setMeasurements,
  onExpandMpr,
  onToast,
}) {
  const [activeTool, setActiveTool] = useState('point');
  const [pendingPts, setPendingPts] = useState([]);
  const [pendingPlane, setPendingPlane] = useState(null);
  const [editingId, setEditingId] = useState(null);
  const [editVal, setEditVal] = useState('');

  const hasVolume = Boolean(volumeInfo);
  const w = volumeInfo?.width || 96;
  const h = volumeInfo?.height || 96;
  const d = volumeInfo?.depth || 96;
  const [sx, sy, sz] = volumeInfo?.spacing_mm || [1, 1, 1];

  const cx = Math.max(0, Math.min(w - 1, cross.x));
  const cy = Math.max(0, Math.min(h - 1, cross.y));
  const cz = Math.max(0, Math.min(d - 1, cross.z));

  const nextColor = () => DOT_COLORS[measurements.length % DOT_COLORS.length];

  const handlePlaneClick = async (plane, u, v, px, py, spU, spV) => {
    if (!hasVolume) return;
    // Always sync 3D crosshair to clicked location
    let vx = cx, vy = cy, vz = cz;
    if (plane === 'axial') {
      vx = px; vy = py;
      setCross((c) => ({ ...c, x: vx, y: vy }));
    } else if (plane === 'coronal') {
      vx = px; vz = Math.round((1 - v) * (d - 1));
      setCross((c) => ({ ...c, x: vx, z: vz }));
    } else {
      vy = px; vz = Math.round((1 - v) * (d - 1));
      setCross((c) => ({ ...c, y: vy, z: vz }));
    }

    const pt = { u, v, px, py, plane };

    if (activeTool === 'point') return;

    if (activeTool === 'hu') {
      try {
        const info = await api.inspectPixel(vx, vy, vz, true);
        setMeasurements((prev) => [
          ...prev,
          {
            id: `hu_${Date.now()}`,
            type: 'hu',
            plane,
            slice: plane === 'axial' ? vz : plane === 'coronal' ? vy : vx,
            label: `HU Probe ${prev.length + 1}`,
            valueText: `${info.hu} HU`,
            color: nextColor(),
            points: [pt],
          },
        ]);
        onToast?.(`Voxel (${vx},${vy},${vz}): ${info.hu} HU`, 'info');
      } catch {
        // ignore
      }
      return;
    }

    if (activeTool === 'annotate') {
      setMeasurements((prev) => [
        ...prev,
        {
          id: `ann_${Date.now()}`,
          type: 'annotate',
          plane,
          slice: plane === 'axial' ? vz : plane === 'coronal' ? vy : vx,
          label: `Marker ${prev.length + 1}`,
          valueText: `(${vx},${vy},${vz})`,
          color: nextColor(),
          points: [pt],
        },
      ]);
      onToast?.(`Placed marker at (${vx}, ${vy}, ${vz})`, 'info');
      return;
    }

    const curPending = pendingPlane === plane ? pendingPts : [];
    setPendingPlane(plane);

    if (activeTool === 'distance') {
      const next = [...curPending, pt];
      if (next.length >= 2) {
        const mm = distMm2D(next[0], next[1], spU, spV);
        setMeasurements((prev) => [
          ...prev,
          {
            id: `dist_${Date.now()}`,
            type: 'distance',
            plane,
            slice: plane === 'axial' ? vz : plane === 'coronal' ? vy : vx,
            label: `Distance ${prev.filter((m) => m.type === 'distance').length + 1}`,
            valueText: `${mm.toFixed(2)} mm`,
            color: nextColor(),
            points: next.slice(0, 2),
          },
        ]);
        setPendingPts([]);
        onToast?.(`Measured Distance: ${mm.toFixed(2)} mm`, 'success');
      } else {
        setPendingPts(next);
      }
    } else if (activeTool === 'angle') {
      const next = [...curPending, pt];
      if (next.length >= 3) {
        const deg = angleDeg2D(next[0], next[1], next[2], spU, spV);
        setMeasurements((prev) => [
          ...prev,
          {
            id: `ang_${Date.now()}`,
            type: 'angle',
            plane,
            slice: plane === 'axial' ? vz : plane === 'coronal' ? vy : vx,
            label: `Angle ${prev.filter((m) => m.type === 'angle').length + 1}`,
            valueText: `${deg.toFixed(1)}°`,
            color: nextColor(),
            points: next.slice(0, 3),
          },
        ]);
        setPendingPts([]);
        onToast?.(`Measured Angle: ${deg.toFixed(1)}°`, 'success');
      } else {
        setPendingPts(next);
      }
    } else if (activeTool === 'area') {
      setPendingPts([...curPending, pt]);
    }
  };

  const finishArea = () => {
    if (pendingPts.length < 3 || !pendingPlane) return;
    const spU = pendingPlane === 'sagittal' ? sy : sx;
    const spV = pendingPlane === 'axial' ? sy : sz;
    const a = areaMm2(pendingPts, spU, spV);
    setMeasurements((prev) => [
      ...prev,
      {
        id: `area_${Date.now()}`,
        type: 'area',
        plane: pendingPlane,
        slice: pendingPlane === 'axial' ? cz : pendingPlane === 'coronal' ? cy : cx,
        label: `Area ${prev.filter((m) => m.type === 'area').length + 1}`,
        valueText: `${a.toFixed(1)} mm²`,
        color: nextColor(),
        points: [...pendingPts],
      },
    ]);
    setPendingPts([]);
    onToast?.(`Measured Area: ${a.toFixed(1)} mm²`, 'success');
  };

  const activeToolMeta = TOOL_BUTTONS.find((t) => t.id === activeTool) || TOOL_BUTTONS[0];

  return (
    <div className="flex flex-col gap-2.5 h-full">
      {/* Top Row: Axial (Z) & Coronal (Y) */}
      <div className="grid grid-cols-2 gap-2.5 flex-1 min-h-[210px]">
        <MiniMprCard
          plane="axial"
          title="Axial (Z)"
          index={cz}
          maxIndex={d - 1}
          onChangeIndex={(z) => setCross((c) => ({ ...c, z }))}
          crossU={cx / Math.max(1, w - 1)}
          crossV={cy / Math.max(1, h - 1)}
          vColor="#22c55e"
          hColor="#ef4444"
          labels={{ top: 'A', bottom: 'P', left: 'R', right: 'L' }}
          dimU={w} dimV={h} spU={sx} spV={sy}
          aspectRatio={(w * sx) / Math.max(1e-4, h * sy)}
          wc={wc} ww={ww} showOverlay={showOverlay} huMin={huMin} huMax={huMax} invertGray={invertGray} rev={rev}
          hasVolume={hasVolume}
          activeTool={activeTool}
          pendingPts={pendingPlane === 'axial' ? pendingPts : []}
          planeMeasurements={measurements.filter((m) => m.plane === 'axial' && m.slice === cz)}
          onPlaneClick={handlePlaneClick}
          onExpand={onExpandMpr}
        />

        <MiniMprCard
          plane="coronal"
          title="Coronal (Y)"
          index={cy}
          maxIndex={h - 1}
          onChangeIndex={(y) => setCross((c) => ({ ...c, y }))}
          crossU={cx / Math.max(1, w - 1)}
          crossV={1 - cz / Math.max(1, d - 1)}
          vColor="#22c55e"
          hColor="#3b82f6"
          labels={{ top: 'S', bottom: 'I', left: 'R', right: 'L' }}
          dimU={w} dimV={d} spU={sx} spV={sz}
          aspectRatio={(w * sx) / Math.max(1e-4, d * sz)}
          wc={wc} ww={ww} showOverlay={showOverlay} huMin={huMin} huMax={huMax} invertGray={invertGray} rev={rev}
          hasVolume={hasVolume}
          activeTool={activeTool}
          pendingPts={pendingPlane === 'coronal' ? pendingPts : []}
          planeMeasurements={measurements.filter((m) => m.plane === 'coronal' && m.slice === cy)}
          onPlaneClick={handlePlaneClick}
          onExpand={onExpandMpr}
        />
      </div>

      {/* Middle Row: Sagittal (X) */}
      <div className="flex-1 min-h-[200px]">
        <MiniMprCard
          plane="sagittal"
          title="Sagittal (X)"
          index={cx}
          maxIndex={w - 1}
          onChangeIndex={(x) => setCross((c) => ({ ...c, x }))}
          crossU={cy / Math.max(1, h - 1)}
          crossV={1 - cz / Math.max(1, d - 1)}
          vColor="#3b82f6"
          hColor="#ef4444"
          labels={{ top: 'S', bottom: 'I', left: 'A', right: 'P' }}
          dimU={h} dimV={d} spU={sy} spV={sz}
          aspectRatio={(h * sy) / Math.max(1e-4, d * sz)}
          wc={wc} ww={ww} showOverlay={showOverlay} huMin={huMin} huMax={huMax} invertGray={invertGray} rev={rev}
          hasVolume={hasVolume}
          activeTool={activeTool}
          pendingPts={pendingPlane === 'sagittal' ? pendingPts : []}
          planeMeasurements={measurements.filter((m) => m.plane === 'sagittal' && m.slice === cx)}
          onPlaneClick={handlePlaneClick}
          onExpand={onExpandMpr}
        />
      </div>

      {/* Bottom Row: Measurement Tools Card (Exact Mockup Match) */}
      <div className="bg-[#0b111e] border border-slate-800/90 rounded-xl p-3 space-y-2.5 shrink-0">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-semibold text-slate-200">Measurement Tools</h3>
          <span className="text-[10px] text-amber-300/80">Research/educational — not diagnostic</span>
        </div>

        <div className="grid grid-cols-6 gap-1.5">
          {TOOL_BUTTONS.map((t) => {
            const Icon = t.icon;
            const active = activeTool === t.id;
            return (
              <button
                key={t.id}
                title={t.hint}
                onClick={() => { setActiveTool(t.id); setPendingPts([]); }}
                className={`flex flex-col items-center justify-center py-2 px-1 rounded-lg border text-[10px] gap-1 transition active:scale-95 ${
                  active
                    ? 'bg-gradient-to-b from-cyan-500/25 to-blue-600/20 text-cyan-200 border-cyan-400/60 shadow-[0_0_10px_rgba(34,211,238,0.16)]'
                    : 'bg-[#101827] text-slate-400 border-slate-800 hover:text-slate-200 hover:border-slate-700'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center justify-between text-[11px] text-slate-400">
          <span>{activeToolMeta.hint}</span>
          {activeTool === 'area' && pendingPts.length >= 3 && (
            <button onClick={finishArea} className="px-2 py-0.5 rounded bg-emerald-500 text-slate-950 font-semibold text-[10px]">
              Finish Area ({pendingPts.length})
            </button>
          )}
        </div>

        <div className="space-y-1 max-h-24 overflow-y-auto">
          {measurements.length === 0 ? (
            <div className="text-[11px] text-slate-500 italic py-1">No measurements yet — select a tool above and click any CT plane.</div>
          ) : (
            measurements.map((m) => (
              <div key={m.id} className="flex items-center justify-between gap-2 px-2 py-1 rounded-lg bg-[#0f1727] border border-slate-800/70 text-[11px]">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: m.color || '#38bdf8' }} />
                  {editingId === m.id ? (
                    <input
                      value={editVal}
                      onChange={(e) => setEditVal(e.target.value)}
                      onBlur={() => {
                        setMeasurements((prev) => prev.map((x) => (x.id === m.id ? { ...x, label: editVal || x.label } : x)));
                        setEditingId(null);
                      }}
                      onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur(); }}
                      autoFocus
                      className="px-1.5 py-0.5 rounded bg-slate-950 border border-cyan-500 text-[11px] w-28"
                    />
                  ) : (
                    <span className="text-slate-300 truncate">{m.label}:</span>
                  )}
                  <span className="font-mono font-semibold text-slate-100">{m.valueText}</span>
                </div>
                <div className="flex items-center gap-1.5 text-slate-500">
                  <button onClick={() => { setEditingId(m.id); setEditVal(m.label); }} className="hover:text-cyan-300" title="Rename">
                    <Pencil className="w-3 h-3" />
                  </button>
                  <button onClick={() => setMeasurements((prev) => prev.filter((x) => x.id !== m.id))} className="hover:text-red-400" title="Delete">
                    <Trash2 className="w-3 h-3" />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
