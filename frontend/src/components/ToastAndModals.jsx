import React from 'react';
import { AlertTriangle, CheckCircle2, Info, X } from 'lucide-react';

export function ToastStack({ toasts, onDismiss }) {
  return (
    <div className="fixed bottom-10 right-4 z-50 flex flex-col gap-2 max-w-sm pointer-events-none">
      {toasts.map((t) => {
        const style =
          t.type === 'success'
            ? 'bg-emerald-950/95 border-emerald-700 text-emerald-100'
            : t.type === 'error'
            ? 'bg-red-950/95 border-red-700 text-red-100'
            : t.type === 'warning'
            ? 'bg-amber-950/95 border-amber-700 text-amber-100'
            : 'bg-slate-900/95 border-cyan-700 text-slate-100';
        const Icon = t.type === 'success' ? CheckCircle2 : t.type === 'error' || t.type === 'warning' ? AlertTriangle : Info;
        return (
          <div
            key={t.id}
            className={`pointer-events-auto flex items-center justify-between gap-2.5 px-3.5 py-2.5 rounded-lg border shadow-xl text-xs backdrop-blur ${style}`}
          >
            <div className="flex items-center gap-2">
              <Icon className="w-4 h-4 shrink-0" />
              <span>{t.message}</span>
            </div>
            <button onClick={() => onDismiss(t.id)} className="opacity-70 hover:opacity-100">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}

export function HelpModal({ open, onClose }) {
  if (!open) return null;
  const shortcuts = [
    ['Ctrl + O', 'Open Dataset Manager / DICOM Folder'],
    ['Ctrl + S', 'Save Workspace Configuration JSON'],
    ['R', 'Reset 3D Skull Camera to Default 3/4 View'],
    ['F', 'Toggle Full-Screen Mode'],
    ['Arrow Up / Down', 'Step to Next / Previous CT Slice'],
    ['Space', 'Toggle 3D Skull Auto-Rotation'],
    ['Escape', 'Exit Full-Screen or Cancel Active Measurement Tool'],
    ['Left Drag (3D)', 'Orbit / Rotate 3D Skull 360°'],
    ['Right Drag (2D/3D)', 'Pan CT Slice or 3D Viewport'],
    ['Mouse Wheel (2D)', 'Scroll Axial CT Slices (Ctrl+Wheel to Zoom)'],
    ['Double-Click (2D)', 'Reset CT Slice Zoom & Pan'],
  ];

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4" onClick={onClose}>
      <div
        className="w-full max-w-lg rounded-xl bg-[#0c121e] border border-slate-700 shadow-2xl p-5 space-y-4"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div>
            <h2 className="text-base font-bold text-cyan-300">SkullView 3D Workstation Shortcuts & Guide</h2>
            <p className="text-[11px] text-slate-400">CUDA C++ 12.4 · OpenMP · FastAPI pydicom · Three.js WebGL</p>
          </div>
          <button onClick={onClose} className="p-1 rounded hover:bg-slate-800 text-slate-400">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="divide-y divide-slate-800/80 text-xs max-h-80 overflow-y-auto">
          {shortcuts.map(([k, desc]) => (
            <div key={k} className="py-2 flex items-center justify-between gap-4">
              <kbd className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 font-mono text-cyan-300 text-[11px]">{k}</kbd>
              <span className="text-slate-300 text-right">{desc}</span>
            </div>
          ))}
        </div>

        <div className="p-2.5 rounded-lg bg-amber-950/35 border border-amber-800/60 text-[11px] text-amber-200">
          Academic visualization research tool only. Not clinically validated for medical diagnosis or surgical planning.
        </div>
      </div>
    </div>
  );
}

export function ConfirmModal({ open, title, message, onConfirm, onCancel }) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4" onClick={onCancel}>
      <div className="w-full max-w-sm rounded-xl bg-[#0c121e] border border-slate-700 shadow-2xl p-5 space-y-4" onClick={(e) => e.stopPropagation()}>
        <h3 className="text-sm font-bold text-slate-100">{title}</h3>
        <p className="text-xs text-slate-400 leading-relaxed">{message}</p>
        <div className="flex justify-end gap-2 text-xs">
          <button onClick={onCancel} className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200">
            Cancel
          </button>
          <button onClick={onConfirm} className="px-3.5 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold">
            Confirm
          </button>
        </div>
      </div>
    </div>
  );
}
