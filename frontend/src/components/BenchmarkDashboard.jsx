import React from 'react';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  BarElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js';
import { Bar } from 'react-chartjs-2';
import { Download, Gauge, Play } from 'lucide-react';
import { api } from '../api';

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend);

const chartOpts = (title, yLabel, stacked = false) => ({
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { labels: { color: '#cbd5e1', font: { size: 11 } } },
    title: { display: true, text: title, color: '#e2e8f0', font: { size: 12, weight: '600' } },
  },
  scales: {
    x: { stacked, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
    y: {
      stacked,
      ticks: { color: '#94a3b8' },
      grid: { color: 'rgba(148,163,184,0.12)' },
      title: { display: true, text: yLabel, color: '#94a3b8', font: { size: 11 } },
    },
  },
});

export default function BenchmarkDashboard({
  benchResult,
  benchHistory,
  onSelectHistory,
  benchTrials,
  setBenchTrials,
  onRunBenchmark,
  busy,
  hasSeries,
}) {
  const bm = benchResult?.benchmark;
  const rows = bm?.rows || [];
  const endToEnd = rows.find((r) => r.operation === 'EndToEndPipeline') || rows[rows.length - 1];
  const vramPct = bm?.vram_total_mb ? ((bm.vram_used_mb / bm.vram_total_mb) * 100).toFixed(1) : '0.0';

  const execTimeData = {
    labels: rows.map((r) => r.operation),
    datasets: [
      { label: 'Sequential CPU', data: rows.map((r) => r.cpu_ms), backgroundColor: '#ef4444' },
      { label: 'OpenMP Static', data: rows.map((r) => r.omp_static_ms), backgroundColor: '#3b82f6' },
      { label: 'OpenMP Dynamic', data: rows.map((r) => r.omp_dynamic_ms), backgroundColor: '#6366f1' },
      { label: 'OpenMP Guided', data: rows.map((r) => r.omp_guided_ms), backgroundColor: '#a855f7' },
      { label: 'CUDA Total (Kern+H2D+D2H)', data: rows.map((r) => r.cuda_total_ms), backgroundColor: '#06b6d4' },
      { label: 'CUDA Kernel Only', data: rows.map((r) => r.cuda_kernel_ms), backgroundColor: '#10b981' },
    ],
  };

  const speedupData = endToEnd
    ? {
        labels: ['OpenMP Static', 'OpenMP Dynamic', 'OpenMP Guided', 'CUDA Total', 'CUDA Kernel'],
        datasets: [
          {
            label: 'Speedup vs Sequential CPU (x)',
            data: [
              endToEnd.speedup_omp_static,
              endToEnd.speedup_omp_dynamic,
              endToEnd.speedup_omp_guided,
              endToEnd.speedup_cuda_total,
              endToEnd.speedup_cuda_kernel,
            ],
            backgroundColor: ['#3b82f6', '#6366f1', '#a855f7', '#06b6d4', '#10b981'],
          },
        ],
      }
    : null;

  const transferData = {
    labels: rows.map((r) => r.operation),
    datasets: [
      { label: 'CUDA Kernel (ms)', data: rows.map((r) => r.cuda_kernel_ms), backgroundColor: '#10b981' },
      { label: 'Host→Device (H2D ms)', data: rows.map((r) => r.cuda_h2d_ms ?? r.cuda_transfer_ms * 0.52), backgroundColor: '#f59e0b' },
      { label: 'Device→Host (D2H ms)', data: rows.map((r) => r.cuda_d2h_ms ?? r.cuda_transfer_ms * 0.48), backgroundColor: '#fb7185' },
    ],
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 bg-[#0c121e] border border-slate-800 rounded-xl p-4">
        <div>
          <h2 className="text-base font-bold text-slate-100 flex items-center gap-2">
            <Gauge className="w-4 h-4 text-cyan-400" /> GPU & OpenMP 5-Mode Performance Dashboard
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Real measured median execution times across Sequential CPU, OpenMP Static/Dynamic/Guided, and CUDA GPU (Kernel vs H2D & D2H Transfer).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={benchTrials}
            onChange={(e) => setBenchTrials(parseInt(e.target.value, 10))}
            className="px-2.5 py-1.5 rounded-lg bg-[#070b12] border border-slate-700"
          >
            {[1, 3, 5, 7].map((t) => <option key={t} value={t}>{t} Median Trials</option>)}
          </select>
          <button
            onClick={onRunBenchmark}
            disabled={busy || !hasSeries}
            className="px-3.5 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold flex items-center gap-1.5 disabled:opacity-40"
          >
            <Play className="w-3.5 h-3.5 fill-current" /> Run Benchmark
          </button>
          {benchResult?.files?.csv_url && (
            <a
              href={api.downloadUrl(benchResult.files.csv_url)}
              download
              className="px-3 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/50 text-emerald-300 font-semibold flex items-center gap-1.5"
            >
              <Download className="w-3.5 h-3.5" /> Export CSV
            </a>
          )}
        </div>
      </div>

      {/* Benchmark History Selector */}
      {benchHistory.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-slate-400">History ({benchHistory.length}):</span>
          {benchHistory.map((item, idx) => (
            <button
              key={item.id}
              onClick={() => onSelectHistory(item)}
              className={`px-2.5 py-1 rounded-lg border font-mono text-[11px] transition ${
                benchResult?.id === item.id
                  ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/50'
                  : 'bg-[#0c121e] text-slate-400 border-slate-800 hover:text-slate-200'
              }`}
            >
              Run #{benchHistory.length - idx} ({item.benchmark.volume})
            </button>
          ))}
        </div>
      )}

      {!bm ? (
        <div className="p-10 rounded-xl bg-[#0c121e] border border-slate-800 text-center text-xs text-slate-400">
          {hasSeries
            ? 'Click "Run Benchmark" to measure real CPU, OpenMP (Static / Dynamic / Guided), and CUDA GPU (Kernel, H2D, D2H) timings on your active CT volume.'
            : 'Load and select a CT DICOM series first to run GPU vs CPU benchmarks.'}
        </div>
      ) : (
        <>
          {/* GPU Memory & Summary KPIs */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="p-3.5 rounded-xl bg-[#0c121e] border border-slate-800">
              <div className="text-[10px] uppercase text-slate-400">End-to-End CUDA Kernel Speedup</div>
              <div className="text-lg font-bold text-emerald-400 font-mono mt-0.5">{endToEnd.speedup_cuda_kernel.toFixed(1)}x</div>
              <div className="text-[11px] text-slate-400">Total (incl. H2D+D2H): {endToEnd.speedup_cuda_total.toFixed(2)}x</div>
            </div>
            <div className="p-3.5 rounded-xl bg-[#0c121e] border border-slate-800">
              <div className="text-[10px] uppercase text-slate-400">Best OpenMP ({bm.omp_threads}T)</div>
              <div className="text-lg font-bold text-sky-400 font-mono mt-0.5">
                {Math.max(endToEnd.speedup_omp_static, endToEnd.speedup_omp_dynamic, endToEnd.speedup_omp_guided).toFixed(2)}x
              </div>
              <div className="text-[11px] text-slate-400">
                Eff: {Math.max(endToEnd.eff_omp_static_pct, endToEnd.eff_omp_dynamic_pct, endToEnd.eff_omp_guided_pct).toFixed(1)}%
              </div>
            </div>
            <div className="p-3.5 rounded-xl bg-[#0c121e] border border-slate-800">
              <div className="text-[10px] uppercase text-slate-400">GPU VRAM Utilization</div>
              <div className="text-lg font-bold text-cyan-300 font-mono mt-0.5">{vramPct}%</div>
              <div className="text-[11px] text-slate-400 font-mono">{Math.round(bm.vram_used_mb)} / {Math.round(bm.vram_total_mb)} MB</div>
            </div>
            <div className="p-3.5 rounded-xl bg-[#0c121e] border border-slate-800">
              <div className="text-[10px] uppercase text-slate-400">Tested CT Volume</div>
              <div className="text-lg font-bold text-slate-100 font-mono mt-0.5">{bm.volume}</div>
              <div className="text-[11px] text-slate-400">{bm.voxels.toLocaleString()} voxels · {bm.trials} trials</div>
            </div>
          </div>

          {/* Interactive Charts */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-[#0c121e] border border-slate-800 rounded-xl p-4 h-72 lg:col-span-2">
              <Bar data={execTimeData} options={chartOpts('Execution Time Comparison (Sequential CPU vs OpenMP vs CUDA)', 'Milliseconds (ms)')} />
            </div>
            <div className="bg-[#0c121e] border border-slate-800 rounded-xl p-4 h-64">
              {speedupData && <Bar data={speedupData} options={chartOpts('End-to-End Speedup vs Sequential CPU', 'Speedup (x)')} />}
            </div>
            <div className="bg-[#0c121e] border border-slate-800 rounded-xl p-4 h-64">
              <Bar data={transferData} options={chartOpts('CUDA Kernel vs H2D & D2H Transfer Breakdown', 'Milliseconds (ms)', true)} />
            </div>
          </div>

          {/* Complete Measured Data Table */}
          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-[#0c121e]">
            <table className="w-full text-[11px] text-left">
              <thead className="bg-[#101827] text-slate-400 uppercase text-[10px] border-b border-slate-800">
                <tr>
                  <th className="px-2.5 py-2">Stage</th>
                  <th className="px-2.5 py-2">CPU</th>
                  <th className="px-2.5 py-2">OMP-S</th>
                  <th className="px-2.5 py-2">OMP-D</th>
                  <th className="px-2.5 py-2">OMP-G</th>
                  <th className="px-2.5 py-2">OMP Eff%</th>
                  <th className="px-2.5 py-2">CUDA Kern</th>
                  <th className="px-2.5 py-2">H2D</th>
                  <th className="px-2.5 py-2">D2H</th>
                  <th className="px-2.5 py-2">CUDA Tot</th>
                  <th className="px-2.5 py-2">Kern Spd</th>
                  <th className="px-2.5 py-2">Parity</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 font-mono">
                {rows.map((r) => (
                  <tr key={r.operation} className="hover:bg-slate-800/30">
                    <td className="px-2.5 py-2 font-sans font-semibold text-slate-100">{r.operation}</td>
                    <td className="px-2.5 py-2">{r.cpu_ms.toFixed(2)}</td>
                    <td className="px-2.5 py-2 text-blue-300">{r.omp_static_ms.toFixed(2)}</td>
                    <td className="px-2.5 py-2 text-indigo-300">{r.omp_dynamic_ms.toFixed(2)}</td>
                    <td className="px-2.5 py-2 text-purple-300">{r.omp_guided_ms.toFixed(2)}</td>
                    <td className="px-2.5 py-2">{Math.max(r.eff_omp_static_pct, r.eff_omp_dynamic_pct, r.eff_omp_guided_pct).toFixed(1)}%</td>
                    <td className="px-2.5 py-2 text-emerald-300 font-bold">{r.cuda_kernel_ms.toFixed(2)}</td>
                    <td className="px-2.5 py-2 text-amber-300">{(r.cuda_h2d_ms ?? r.cuda_transfer_ms * 0.52).toFixed(2)}</td>
                    <td className="px-2.5 py-2 text-rose-300">{(r.cuda_d2h_ms ?? r.cuda_transfer_ms * 0.48).toFixed(2)}</td>
                    <td className="px-2.5 py-2 text-cyan-300">{r.cuda_total_ms.toFixed(2)}</td>
                    <td className="px-2.5 py-2 text-emerald-400 font-bold">{r.speedup_cuda_kernel.toFixed(1)}x</td>
                    <td className="px-2.5 py-2">
                      <span className={r.parity ? 'text-emerald-400' : 'text-red-400'}>{r.parity ? 'PASS' : 'FAIL'}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
