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
  return requestJson('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function postApiPredict(coordinates, timeSteps, options = {}) {
  return postPredict({
    coordinates,
    time_steps: timeSteps,
    inlet_temp_k: options.inletTemp ?? 1250,
    thermal_conductivity: options.conductivity ?? 11.4,
    compute_residual: options.computeResidual ?? false,
  });
}

export function postApiPredictSequence(coordinates, options = {}) {
  return requestJson('/api/predict/sequence', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      coordinates,
      t_start: options.tStart ?? 0.0,
      t_end: options.tEnd ?? 10.0,
      num_steps: options.numSteps ?? 21,
      inlet_temp_k: options.inletTemp ?? 1250,
      thermal_conductivity: options.conductivity ?? 11.4,
      compute_residual: options.computeResidual ?? false,
    }),
  });
}

export function fetchExternalDatasets() {
  return requestJson('/datasets/external');
}

export function fetchDatasetPreview(datasetId, limit = 10) {
  return requestJson(`/datasets/external/${encodeURIComponent(datasetId)}/preview?limit=${limit}`);
}
