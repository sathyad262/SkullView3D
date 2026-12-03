import React from 'react';
import {
  Activity,
  Box,
  Download,
  Gauge,
  HelpCircle,
  Layers,
  PanelLeft,
  PanelRight,
  Settings,
  Sliders,
} from 'lucide-react';

const TOP_TABS = [
  { id: 'dashboard', label: 'CT Viewer', icon: Layers },
  { id: 'segment', label: 'Segmentation', icon: Sliders },
  { id: 'recon3d', label: '3D Reconstruction', icon: Box },
  { id: 'measure', label: 'Analysis', icon: Activity },
  { id: 'benchmark', label: 'Benchmark', icon: Gauge },
  { id: 'export', label: 'Export', icon: Download },
];

export default function TopToolbar({
  activeTab,
  setActiveTab,
  showLeft,
  setShowLeft,
  showRight,
  setShowRight,
  onHelp,
  onOpenSettings,
}) {
  return (
    <header className="h-12 px-3 bg-gradient-to-r from-[#080d17] via-[#0c1424] to-[#080d17] border-b border-slate-800/90 flex items-center justify-between gap-3 shrink-0 select-none">
      {/* Brand Left */}
      <div className="flex items-center gap-2.5">
        <button
          title="Toggle Left Navigation Sidebar"
          onClick={() => setShowLeft((v) => !v)}
          className={`p-1.5 rounded-lg border transition active:scale-95 ${
            showLeft ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40' : 'bg-slate-800/70 text-slate-400 border-slate-700'
          }`}
        >
          <PanelLeft className="w-4 h-4" />
        </button>

        {/* Glowing Skull Logo Mark */}
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-full bg-gradient-to-br from-cyan-400/20 to-blue-600/30 border border-cyan-400/50 flex items-center justify-center shadow-[0_0_12px_rgba(34,211,238,0.3)]">
            <svg viewBox="0 0 24 24" className="w-5 h-5 text-cyan-300" fill="none" stroke="currentColor" strokeWidth="1.7">
              <path d="M12 3C7.6 3 4 6.2 4 10.3c0 2.4 1.2 4.4 3 5.7V19a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1v-3c1.8-1.3 3-3.3 3-5.7C20 6.2 16.4 3 12 3z" />
              <circle cx="9.2" cy="11" r="1.4" fill="currentColor" />
              <circle cx="14.8" cy="11" r="1.4" fill="currentColor" />
              <path d="M10 17v3M12 17v3M14 17v3" />
            </svg>
          </div>
          <div className="leading-tight">
            <div className="text-sm font-bold tracking-tight text-white">SkullView 3D</div>
            <div className="text-[10px] text-slate-400">Professional Edition</div>
          </div>
        </div>

        <span className="hidden xl:inline-block pl-3 ml-1 border-l border-slate-800 text-xs text-slate-400">
          GPU-Accelerated CT Reconstruction Workstation
        </span>
      </div>

      {/* Center Pill Navigation */}
      <nav className="hidden md:flex items-center gap-1 bg-[#070b13]/90 p-1 rounded-xl border border-slate-800/80">
        {TOP_TABS.map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.id || (t.id === 'dashboard' && (activeTab === 'mpr' || activeTab === 'viewer'));
          return (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id)}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-lg text-xs font-medium transition ${
                active
                  ? 'bg-gradient-to-r from-cyan-500/25 to-blue-500/25 text-cyan-200 border border-cyan-400/50 shadow-[0_0_12px_rgba(34,211,238,0.18)]'
                  : 'text-slate-400 hover:text-slate-200 border border-transparent'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{t.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Right Utility Icons */}
      <div className="flex items-center gap-1.5">
        <button
          title="Keyboard Shortcuts & Help (?)"
          onClick={onHelp}
          className="p-1.5 rounded-lg bg-slate-800/70 hover:bg-slate-700 text-slate-300 border border-slate-700/80 transition"
        >
          <HelpCircle className="w-4 h-4" />
        </button>
        <button
          title="Settings & System Info"
          onClick={onOpenSettings}
          className="p-1.5 rounded-lg bg-slate-800/70 hover:bg-slate-700 text-slate-300 border border-slate-700/80 transition"
        >
          <Settings className="w-4 h-4" />
        </button>
        <button
          title="Toggle Right Properties Panel"
          onClick={() => setShowRight((v) => !v)}
          className={`p-1.5 rounded-lg border transition active:scale-95 ${
            showRight ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40' : 'bg-slate-800/70 text-slate-400 border-slate-700'
          }`}
        >
          <PanelRight className="w-4 h-4" />
        </button>
      </div>
    </header>
  );
}
