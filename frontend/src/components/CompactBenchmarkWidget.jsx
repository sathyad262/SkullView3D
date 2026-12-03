import React from 'react';
import { Play } from 'lucide-react';

export default function CompactBenchmarkWidget({ benchResult, onRunBenchmark, busy, hasSeries }) {
  const bm = benchResult?.benchmark;
  const rows = bm?.rows || [];
  const row = rows.find((r) => r.operation === 'EndToEndPipeline') || rows[0];

  const bars = row
    ? [
        { label: 'Sequential', sub: 'CPU', val: row.cpu_ms, color: 'from-rose-500 to-red-500', text: 'text-rose-300' },
        { label: 'OpenMP', sub: 'Static', val: row.omp_static_ms, color: 'from-sky-400 to-blue-600', text: 'text-sky-300' },
        { label: 'OpenMP', sub: 'Dynamic', val: row.omp_dynamic_ms, color: 'from-sky-400 to-blue-600', text: 'text-sky-300' },
        { label: 'OpenMP', sub: 'Guided', val: row.omp_guided_ms, color: 'from-sky-400 to-blue-600', text: 'text-sky-300' },
        { label: 'CUDA', sub: 'GPU', val: row.cuda_kernel_ms, color: 'from-emerald-400 to-green-600', text: 'text-emerald-300' },
      ]
    : [];

  const maxVal = Math.max(0.01, ...bars.map((b) => b.val));
  const bestEff = row
    ? Math.max(row.eff_omp_static_pct, row.eff_omp_dynamic_pct, row.eff_omp_guided_pct) / 100.0
    : 0;

  return (
    <div className="bg-[#0b111e] border border-slate-800/90 rounded-xl p-3.5 flex flex-col justify-between gap-2.5 shadow-lg">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-semibold text-slate-200">GPU Performance Benchmark</h3>
        {bm && <span className="text-[10px] font-mono text-slate-500">{bm.volume} · {bm.trials} trials</span>}
      </div>

      {!row ? (
        <div className="flex-1 flex flex-col items-center justify-center py-6 text-center gap-2">
          <p className="text-xs text-slate-400">
            {hasSeries ? 'Run 5-mode CPU / OpenMP / CUDA benchmark on active volume.' : 'Upload a CT folder to run automatic GPU benchmarking.'}
          </p>
          <button
            onClick={onRunBenchmark}
            disabled={busy || !hasSeries}
            className="px-4 py-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-blue-600 hover:from-sky-400 hover:to-blue-500 text-white font-semibold text-xs flex items-center gap-1.5 disabled:opacity-40"
          >
            <Play className="w-3 h-3 fill-current" /> Run Benchmark
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-12 gap-3 items-end">
          {/* 5-Bar Execution Time Chart (Mockup Exact Style) */}
          <div className="col-span-7 flex flex-col">
            <div className="h-[118px] flex items-end justify-between gap-2 px-2 pt-5 pb-1 border-l border-b border-slate-800 relative">
              {bars.map((b) => {
                const hPct = Math.max(10, Math.round((b.val / maxVal) * 100));
                return (
                  <div key={`${b.label}_${b.sub}`} className="flex-1 flex flex-col items-center justify-end h-full">
                    <span className="text-[10px] font-mono text-slate-200 mb-1">{b.val.toFixed(2)}</span>
                    <div
                      className={`w-full max-w-[44px] rounded-t-md bg-gradient-to-t ${b.color} shadow-md transition-all duration-500`}
                      style={{ height: `${hPct}%` }}
                    />
                  </div>
                );
              })}
            </div>
            <div className="flex justify-between gap-2 px-2 pt-1 text-center text-[9.5px] text-slate-400 leading-tight">
              {bars.map((b) => (
                <div key={`${b.label}_${b.sub}_lbl`} className="flex-1">
                  <div>{b.label}</div>
                  <div className="text-slate-500">{b.sub}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Right Telemetry Metrics + Run Benchmark Button */}
          <div className="col-span-5 flex flex-col justify-between space-y-1.5 text-[11px]">
            <div className="flex justify-between">
              <span className="text-slate-400">Speedup (vs. CPU)</span>
              <span className="font-mono font-bold text-emerald-400">{row.speedup_cuda_kernel.toFixed(2)}×</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Parallel Efficiency</span>
              <span className="font-mono font-semibold text-emerald-400">{bestEff.toFixed(2)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">CUDA Kernel Time</span>
              <span className="font-mono text-slate-200">{row.cuda_kernel_ms.toFixed(3)} ms</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">H2D + D2H Time</span>
              <span className="font-mono text-slate-200">{row.cuda_transfer_ms.toFixed(3)} ms</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">GPU Memory Usage</span>
              <span className="font-mono text-emerald-400">
                {Math.round(bm.vram_used_mb)} / {Math.round(bm.vram_total_mb)} MB
              </span>
            </div>

            <button
              onClick={onRunBenchmark}
              disabled={busy || !hasSeries}
              className="mt-1.5 w-full py-1.5 rounded-lg bg-gradient-to-r from-sky-600/80 to-blue-600/80 hover:from-sky-500 hover:to-blue-500 border border-sky-400/40 text-white font-semibold text-xs flex items-center justify-center gap-1.5 transition active:scale-95 disabled:opacity-40"
            >
              <Play className="w-3 h-3 fill-current" /> Run Benchmark
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
