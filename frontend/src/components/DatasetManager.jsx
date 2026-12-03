import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Folder,
  FolderOpen,
  Layers,
  Upload,
} from 'lucide-react';
import { api } from '../api';

export default function DatasetManager({
  folderPath,
  setFolderPath,
  onBrowseFolder,
  onScanFolder,
  onUploadFolder,
  scanResult,
  selectedSeries,
  onSelectSeries,
  metadata,
  resampleIsotropic,
  setResampleIsotropic,
  maxXyDim,
  setMaxXyDim,
  volumeInfo,
  onBuildVolume,
  busy,
  sliceRev,
}) {
  const [expandedPatients, setExpandedPatients] = useState({});
  const [expandedStudies, setExpandedStudies] = useState({});

  // Build Patient -> Study -> Series hierarchy strictly from backend grouped series
  const tree = {};
  if (scanResult?.series) {
    for (const ser of scanResult.series) {
      const pid = ser.patient_id || 'ANONYMOUS';
      const stKey = `${pid}::${ser.study_uid}`;
      if (!tree[pid]) tree[pid] = { patientId: pid, studies: {} };
      if (!tree[pid].studies[stKey]) {
        tree[pid].studies[stKey] = {
          studyUid: ser.study_uid,
          studyDescription: ser.study_description,
          series: [],
        };
      }
      tree[pid].studies[stKey].series.push(ser);
    }
  }

  return (
    <div className="space-y-4">
      {/* Top Upload / Scan Bar */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <div className="lg:col-span-2 p-4 rounded-xl bg-[#0c121e] border border-slate-800 space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
              CQ500 Local DICOM Folder Scanner (8 GB RAM Safe)
            </h2>
            <span className="text-[11px] text-slate-400">.dcm & extensionless files recursively</span>
          </div>
          <div className="flex flex-wrap gap-2">
            <input
              type="text"
              value={folderPath}
              onChange={(e) => setFolderPath(e.target.value)}
              placeholder="Paste local CQ500 folder path or click Browse..."
              className="flex-1 min-w-[200px] px-3 py-1.5 rounded-lg bg-[#070b12] border border-slate-700 text-xs text-slate-100 focus:outline-none focus:border-cyan-400"
            />
            <button
              onClick={onBrowseFolder}
              disabled={busy}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs flex items-center gap-1.5"
            >
              <FolderOpen className="w-3.5 h-3.5 text-cyan-400" /> Browse
            </button>
            <button
              onClick={() => onScanFolder(false)}
              disabled={busy || !folderPath.trim()}
              className="px-3.5 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs disabled:opacity-40"
            >
              Scan Folder
            </button>
            <button
              onClick={() => onScanFolder(true)}
              disabled={busy}
              className="px-3 py-1.5 rounded-lg bg-blue-500/20 hover:bg-blue-500/30 border border-blue-500/50 text-blue-300 font-semibold text-xs disabled:opacity-40"
            >
              Load Sample CQ500
            </button>
          </div>
        </div>

        {/* Browser Folder Dropzone */}
        <label className="p-4 rounded-xl bg-[#0c121e] border border-dashed border-slate-700 hover:border-cyan-500/70 flex flex-col items-center justify-center cursor-pointer transition text-center">
          <Upload className="w-5 h-5 text-cyan-400 mb-1" />
          <span className="text-xs font-medium text-slate-200">Upload Folder via Browser</span>
          <span className="text-[10px] text-slate-500">webkitdirectory recursive upload</span>
          <input type="file" webkitdirectory="" directory="" multiple onChange={onUploadFolder} className="hidden" />
        </label>
      </div>

      {/* Expandable Patient -> Study -> Series Tree Browser */}
      {!scanResult ? (
        <div className="p-10 rounded-xl bg-[#0c121e] border border-slate-800 text-center space-y-2">
          <Folder className="w-8 h-8 text-slate-600 mx-auto" />
          <p className="text-sm font-medium text-slate-300">No DICOM Dataset Scanned</p>
          <p className="text-xs text-slate-500">Browse to your CQ500 directory or click "Load Sample CQ500" above to inspect patients, studies, and isolated CT series.</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
          {/* Tree Panel */}
          <div className="xl:col-span-2 p-4 rounded-xl bg-[#0c121e] border border-slate-800 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <h3 className="font-semibold text-slate-200">
                Patient → Study → Series Browser ({scanResult.patient_count} patient · {scanResult.series_count} series)
              </h3>
              <span className="font-mono text-[11px] text-slate-400">
                {scanResult.valid_dicom_files} valid slices ({scanResult.scan_ms} ms)
              </span>
            </div>

            <div className="space-y-2">
              {Object.values(tree).map((pat) => {
                const pOpen = expandedPatients[pat.patientId] !== false;
                return (
                  <div key={pat.patientId} className="rounded-lg bg-[#090f1a] border border-slate-800 overflow-hidden">
                    <button
                      onClick={() => setExpandedPatients((e) => ({ ...e, [pat.patientId]: !pOpen }))}
                      className="w-full px-3 py-2 flex items-center justify-between bg-[#101827] hover:bg-slate-800/80 text-xs font-semibold"
                    >
                      <span className="flex items-center gap-2 text-cyan-300">
                        {pOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                        <FolderOpen className="w-4 h-4" />
                        Patient: <span className="font-mono">{pat.patientId}</span>
                      </span>
                      <span className="text-[11px] text-slate-400">{Object.keys(pat.studies).length} study</span>
                    </button>

                    {pOpen && (
                      <div className="p-2 space-y-2">
                        {Object.entries(pat.studies).map(([stKey, st]) => {
                          const sOpen = expandedStudies[stKey] !== false;
                          return (
                            <div key={stKey} className="pl-3 border-l border-slate-800 space-y-1.5">
                              <button
                                onClick={() => setExpandedStudies((e) => ({ ...e, [stKey]: !sOpen }))}
                                className="w-full flex items-center justify-between text-xs text-slate-300 hover:text-white py-1"
                              >
                                <span className="flex items-center gap-1.5 font-medium">
                                  {sOpen ? <ChevronDown className="w-3.5 h-3.5 text-sky-400" /> : <ChevronRight className="w-3.5 h-3.5 text-sky-400" />}
                                  Study: {st.studyDescription}
                                </span>
                                <span className="text-[11px] text-slate-500">{st.series.length} series</span>
                              </button>

                              {sOpen && (
                                <div className="space-y-1.5 pl-4">
                                  {st.series.map((ser) => {
                                    const isSel = selectedSeries?.series_uid === ser.series_uid;
                                    return (
                                      <div
                                        key={ser.series_uid}
                                        onClick={() => onSelectSeries(ser)}
                                        className={`p-2.5 rounded-lg border cursor-pointer transition flex flex-wrap items-center justify-between gap-2 text-xs ${
                                          isSel
                                            ? 'bg-cyan-950/45 border-cyan-500/60'
                                            : 'bg-[#0d1422] border-slate-800 hover:border-slate-700'
                                        }`}
                                      >
                                        <div className="space-y-0.5 min-w-0">
                                          <div className="flex items-center gap-2">
                                            <Layers className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                                            <span className="font-semibold text-slate-100 truncate">{ser.series_description}</span>
                                            <span className="px-1.5 py-0.5 rounded text-[10px] bg-sky-950 text-sky-300 border border-sky-800 font-mono">
                                              {ser.modality}
                                            </span>
                                          </div>
                                          <div className="text-[11px] font-mono text-slate-400">
                                            {ser.num_slices} slices · {ser.cols}×{ser.rows} · Pixel {ser.pixel_spacing[0]}×{ser.pixel_spacing[1]} mm · Slice {ser.slice_spacing} mm
                                          </div>
                                        </div>

                                        <div className="flex items-center gap-2">
                                          {ser.warnings.length === 0 ? (
                                            <span className="text-[11px] text-emerald-400 flex items-center gap-1">
                                              <CheckCircle2 className="w-3.5 h-3.5" /> Valid
                                            </span>
                                          ) : (
                                            <span className="text-[11px] text-amber-400 flex items-center gap-1" title={ser.warnings.join(' | ')}>
                                              <AlertTriangle className="w-3.5 h-3.5" /> {ser.warnings.length} warn
                                            </span>
                                          )}
                                          <span className={`px-2.5 py-1 rounded text-[11px] font-semibold ${isSel ? 'bg-cyan-500 text-slate-950' : 'bg-slate-800 text-slate-300'}`}>
                                            {isSel ? 'Active' : 'Select'}
                                          </span>
                                        </div>
                                      </div>
                                    );
                                  })}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* First / Middle / Last Previews for Selected Series */}
            {selectedSeries && (
              <div className="pt-2 border-t border-slate-800 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-cyan-300">First / Middle / Last Slice Verification</span>
                  <span className="text-[11px] text-slate-400">{selectedSeries.ordered_by}</span>
                </div>
                {selectedSeries.warnings.length > 0 && (
                  <div className="p-2.5 rounded-lg bg-amber-950/40 border border-amber-800/70 text-[11px] text-amber-200 space-y-1">
                    {selectedSeries.warnings.map((w, i) => <div key={i}>• {w}</div>)}
                  </div>
                )}
                <div className="grid grid-cols-3 gap-2.5">
                  {[
                    ['First', selectedSeries.preview_indices.first, metadata?.slice_samples?.first],
                    ['Middle', selectedSeries.preview_indices.middle, metadata?.slice_samples?.middle],
                    ['Last', selectedSeries.preview_indices.last, metadata?.slice_samples?.last],
                  ].map(([lbl, idx, info]) => (
                    <div key={lbl} className="bg-[#070b12] border border-slate-800 rounded-lg p-1.5 space-y-1">
                      <div className="flex justify-between text-[10px]">
                        <span className="font-semibold text-slate-200">{lbl}</span>
                        <span className="font-mono text-slate-400">#{idx + 1}</span>
                      </div>
                      <img src={api.getSliceUrl(idx, { wc: 400, ww: 1800, rev: sliceRev })} alt={lbl} className="w-full aspect-square object-contain rounded bg-black" />
                      <div className="text-[10px] font-mono text-slate-500">Z={info?.sort_position ?? '-'} mm</div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Right Volume Builder & Series Metadata */}
          <div className="p-4 rounded-xl bg-[#0c121e] border border-slate-800 space-y-3 text-xs">
            <h3 className="font-semibold text-sky-300">3D HU Volume Construction</h3>
            {!selectedSeries ? (
              <p className="text-slate-500">Select one CT series on the left to inspect its metadata and assemble a 3D HU volume.</p>
            ) : (
              <>
                <div className="divide-y divide-slate-800/80 text-[11px]">
                  {[
                    ['Series', selectedSeries.series_description],
                    ['Dimensions', selectedSeries.dimensions],
                    ['Pixel Spacing', `${selectedSeries.pixel_spacing[0]} × ${selectedSeries.pixel_spacing[1]} mm`],
                    ['Slice Spacing', `${selectedSeries.slice_spacing} mm`],
                    ['HU Slope / Int', `${selectedSeries.rescale_slope} / ${selectedSeries.rescale_intercept}`],
                    ['Anisotropic', selectedSeries.is_anisotropic ? 'Yes' : 'No'],
                  ].map(([k, v]) => (
                    <div key={k} className="py-1.5 flex justify-between gap-2">
                      <span className="text-slate-400">{k}</span>
                      <span className="font-mono text-slate-200 text-right truncate">{v}</span>
                    </div>
                  ))}
                </div>

                <label className="flex items-start gap-2 p-2.5 rounded-lg bg-[#101827] border border-slate-800 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={resampleIsotropic}
                    onChange={(e) => setResampleIsotropic(e.target.checked)}
                    className="mt-0.5 accent-cyan-400"
                  />
                  <div>
                    <div className="font-medium text-slate-200">Trilinear Isotropic Resampling</div>
                    <div className="text-[10px] text-slate-400">Matches Z slice spacing to XY spacing</div>
                  </div>
                </label>

                <div className="space-y-1">
                  <label className="text-[11px] text-slate-400">Max XY Resolution (8 GB RAM Guard)</label>
                  <select
                    value={maxXyDim}
                    onChange={(e) => setMaxXyDim(parseInt(e.target.value, 10))}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-[#070b12] border border-slate-700 text-xs"
                  >
                    <option value={128}>128 × 128 (Fastest)</option>
                    <option value={192}>192 × 192 (Balanced)</option>
                    <option value={256}>256 × 256 (Recommended RTX 2050)</option>
                    <option value={512}>512 × 512 (Full Native CT)</option>
                  </select>
                </div>

                <button
                  onClick={onBuildVolume}
                  disabled={busy}
                  className="w-full py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold transition disabled:opacity-40"
                >
                  Build 3D HU Volume
                </button>

                {volumeInfo && (
                  <div className="p-2.5 rounded-lg bg-emerald-950/35 border border-emerald-800/70 text-[11px] text-emerald-200 space-y-0.5 font-mono">
                    <div className="font-sans font-semibold">Built in {volumeInfo.build_ms} ms</div>
                    <div>Grid: {volumeInfo.width}×{volumeInfo.height}×{volumeInfo.depth} ({volumeInfo.memory_mb} MB)</div>
                    <div>Spacing: {volumeInfo.spacing_mm.join(' × ')} mm</div>
                    <div>HU: [{volumeInfo.hu_min}, {volumeInfo.hu_max}]</div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
