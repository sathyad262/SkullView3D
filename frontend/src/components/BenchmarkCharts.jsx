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

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend);

const commonOptions = (title, yLabel) => ({
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { labels: { color: '#cbd5e1', font: { size: 11 } } },
    title: { display: true, text: title, color: '#e2e8f0', font: { size: 13, weight: '600' } },
  },
  scales: {
    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
    y: {
      ticks: { color: '#94a3b8' },
      grid: { color: 'rgba(148,163,184,0.12)' },
      title: { display: true, text: yLabel, color: '#94a3b8', font: { size: 11 } },
    },
  },
});

export default function BenchmarkCharts({ benchmark }) {
  if (!benchmark || !benchmark.rows || benchmark.rows.length === 0) return null;

  const rows = benchmark.rows;
  const endToEnd = rows.find((r) => r.operation === 'EndToEndPipeline') || rows[rows.length - 1];
  const opsLabels = rows.map((r) => r.operation);

  const timeChartData = {
    labels: opsLabels,
    datasets: [
      { label: 'Sequential CPU', data: rows.map((r) => r.cpu_ms), backgroundColor: '#ef4444' },
      { label: 'OpenMP Static', data: rows.map((r) => r.omp_static_ms), backgroundColor: '#3b82f6' },
      { label: 'OpenMP Dynamic', data: rows.map((r) => r.omp_dynamic_ms), backgroundColor: '#6366f1' },
      { label: 'OpenMP Guided', data: rows.map((r) => r.omp_guided_ms), backgroundColor: '#a855f7' },
      { label: 'CUDA Total (Kern+Xfer)', data: rows.map((r) => r.cuda_total_ms), backgroundColor: '#14b8a6' },
      { label: 'CUDA Kernel Only', data: rows.map((r) => r.cuda_kernel_ms), backgroundColor: '#22c55e' },
    ],
  };

  const speedupChartData = {
    labels: ['OpenMP Static', 'OpenMP Dynamic', 'OpenMP Guided', 'CUDA Total', 'CUDA Kernel'],
    datasets: [
      {
        label: `Speedup vs Sequential CPU (${endToEnd.operation})`,
        data: [
          endToEnd.speedup_omp_static,
          endToEnd.speedup_omp_dynamic,
          endToEnd.speedup_omp_guided,
          endToEnd.speedup_cuda_total,
          endToEnd.speedup_cuda_kernel,
        ],
        backgroundColor: ['#3b82f6', '#6366f1', '#a855f7', '#14b8a6', '#22c55e'],
      },
    ],
  };

  const breakdownData = {
    labels: opsLabels,
    datasets: [
      { label: 'CUDA Kernel (ms)', data: rows.map((r) => r.cuda_kernel_ms), backgroundColor: '#22c55e', stack: 'cuda' },
      { label: 'Host↔Device Transfer (ms)', data: rows.map((r) => r.cuda_transfer_ms), backgroundColor: '#f59e0b', stack: 'cuda' },
    ],
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div className="bg-[#0c121e] border border-slate-800 rounded-xl p-4 h-80 lg:col-span-2">
        <Bar data={timeChartData} options={commonOptions('5-Mode Execution Time Comparison (ms, lower is faster)', 'Milliseconds (ms)')} />
      </div>
      <div className="bg-[#0c121e] border border-slate-800 rounded-xl p-4 h-72">
        <Bar data={speedupChartData} options={commonOptions('End-to-End Pipeline Speedup vs Sequential CPU', 'Speedup (x)')} />
      </div>
      <div className="bg-[#0c121e] border border-slate-800 rounded-xl p-4 h-72">
        <Bar
          data={breakdownData}
          options={{
            ...commonOptions('CUDA Kernel Time vs Host-Device Transfer Overhead', 'Milliseconds (ms)'),
            scales: {
              ...commonOptions('', 'ms').scales,
              x: { stacked: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
              y: { stacked: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.12)' } },
            },
          }}
        />
      </div>
    </div>
  );
}
