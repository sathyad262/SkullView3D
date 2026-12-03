const API_BASE = import.meta.env.VITE_API_BASE || '';

async function requestJson(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }
  if (!res.ok) {
    const msg = payload?.detail || payload?.error || `HTTP ${res.status} error on ${url}`;
    throw new Error(msg);
  }
  return payload;
}

export const api = {
  getSystemInfo: () => requestJson('/api/system/info'),
  browseLocalFolder: () => requestJson('/api/dicom/browse-folder', { method: 'POST' }),
  scanDicomFolder: (folderPath, useSample = false) =>
    requestJson('/api/dicom/scan', {
      method: 'POST',
      body: JSON.stringify({ folder_path: folderPath || null, use_sample: useSample }),
    }),
  uploadDicomFolder: async (fileList) => {
    const fd = new FormData();
    for (const file of fileList) {
      fd.append('files', file, file.webkitRelativePath || file.name);
    }
    const res = await fetch(`${API_BASE}/api/dicom/upload-folder`, { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data?.detail || 'Folder upload failed');
    return data;
  },
  selectSeries: (seriesUid) =>
    requestJson('/api/dicom/select-series', {
      method: 'POST',
      body: JSON.stringify({ series_uid: seriesUid }),
    }),
  getMetadata: () => requestJson('/api/dicom/metadata'),
  inspectPixel: (x, y, z, fromVolume = false) =>
    requestJson(`/api/dicom/pixel?x=${Math.round(x)}&y=${Math.round(y)}&z=${Math.round(z)}&from_volume=${fromVolume ? 'true' : 'false'}`),
  getSliceUrl: (
    index,
    { wc = 400, ww = 1800, overlay = false, huMin = 300, huMax = 3000, invert = false, useMask = false, seriesUid = '', rev = 0 } = {}
  ) => {
    const params = new URLSearchParams({
      wc: String(Math.round(wc)),
      ww: String(Math.round(ww)),
      overlay: overlay ? 'true' : 'false',
      hu_min: String(Math.round(huMin)),
      hu_max: String(Math.round(huMax)),
      invert: invert ? 'true' : 'false',
      use_mask: useMask ? 'true' : 'false',
      rev: String(rev),
    });
    if (seriesUid) params.set('series_uid', seriesUid);
    return `${API_BASE}/api/dicom/slice/${index}?${params.toString()}`;
  },
  getMprUrl: (
    plane,
    index,
    { wc = 400, ww = 1800, overlay = false, huMin = 300, huMax = 3000, invert = false, rev = 0 } = {}
  ) => {
    const params = new URLSearchParams({
      wc: String(Math.round(wc)),
      ww: String(Math.round(ww)),
      overlay: overlay ? 'true' : 'false',
      hu_min: String(Math.round(huMin)),
      hu_max: String(Math.round(huMax)),
      invert: invert ? 'true' : 'false',
      rev: String(rev),
    });
    return `${API_BASE}/api/mpr/${plane}/${index}?${params.toString()}`;
  },
  buildVolume: (resampleIsotropic, maxXyDim = 256, signal) =>
    requestJson('/api/volume/build', {
      method: 'POST',
      body: JSON.stringify({ resample_isotropic: resampleIsotropic, max_xy_dim: maxXyDim }),
      signal,
    }),
  getVolumeHistogram: () => requestJson('/api/volume/histogram'),
  runSegmentation: (params, signal) =>
    requestJson('/api/segmentation/run', {
      method: 'POST',
      body: JSON.stringify(params),
      signal,
    }),
  runReconstruction: (params, signal) =>
    requestJson('/api/reconstruction/run', {
      method: 'POST',
      body: JSON.stringify(params),
      signal,
    }),
  runBenchmark: (params, signal) =>
    requestJson('/api/benchmark/run', {
      method: 'POST',
      body: JSON.stringify(params),
      signal,
    }),
  getResult: (id) => requestJson(`/api/results/${id}`),
  fetchMeshBuffer: async (meshUrl, signal) => {
    const res = await fetch(`${API_BASE}${meshUrl}`, { signal });
    if (!res.ok) throw new Error(`Failed to fetch 3D mesh (${res.status})`);
    return res.arrayBuffer();
  },
  downloadUrl: (path) => `${API_BASE}${path}`,
};
