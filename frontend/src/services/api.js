const API_BASE = (import.meta.env?.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      detail = errBody.detail || errBody.error || detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return response.json();
}

export function fetchHealth() {
  return requestJson('/health');
}

export function fetchPredictStatus() {
  return requestJson('/predict/status');
}

export function fetchTrainingMetrics() {
  return requestJson('/predict/metrics');
}

export function postPredict(payload) {
  return requestJson('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function fetchExternalDatasets() {
  return requestJson('/datasets/external');
}

export function fetchDatasetPreview(datasetId, limit = 10) {
  return requestJson(`/datasets/external/${encodeURIComponent(datasetId)}/preview?limit=${limit}`);
}
