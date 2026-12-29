import * as THREE from 'three';
import { createParametricTurbineBladeGeometry } from './turbineGeometry';

const API_BASE_URL = (import.meta.env?.VITE_API_BASE_URL || '').replace(/\/$/, '');

/**
 * Convert backend /blade/mesh JSON payload ({ vertices, indices }) into a Three.js BufferGeometry.
 */
export function buildBufferGeometryFromMeshData(meshData) {
  const vertices = meshData?.vertices;
  const indices = meshData?.indices;

  if (!Array.isArray(vertices) || vertices.length === 0) {
    throw new Error('Invalid mesh payload: missing vertices array.');
  }
  if (!Array.isArray(indices) || indices.length === 0) {
    throw new Error('Invalid mesh payload: missing indices array.');
  }

  const vertexCount = vertices.length;
  const flatPositions = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i++) {
    const v = vertices[i];
    flatPositions[i * 3] = v[0];
    flatPositions[i * 3 + 1] = v[1];
    flatPositions[i * 3 + 2] = v[2];
  }

  const flatIndices = new Uint32Array(indices.length * 3);
  for (let i = 0; i < indices.length; i++) {
    const tri = indices[i];
    flatIndices[i * 3] = tri[0];
    flatIndices[i * 3 + 1] = tri[1];
    flatIndices[i * 3 + 2] = tri[2];
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(flatPositions, 3));
  geometry.setIndex(new THREE.BufferAttribute(flatIndices, 1));
  geometry.computeVertexNormals();

  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(vertexCount * 3), 3));
  geometry.setAttribute('aTemperature', new THREE.BufferAttribute(new Float32Array(vertexCount), 1));
  return geometry;
}

/**
 * Fetch 3D blade mesh from backend GET /blade/mesh with automatic procedural fallback.
 */
export async function loadBladeMesh({
  meshSource = 'parametric',
  twistDegrees = 38,
  tipTaper = 0.32,
  spanSegments = 40,
  chordSegments = 48,
  signal,
} = {}) {
  const params = new URLSearchParams({
    source: meshSource,
    span_segments: String(spanSegments),
    chord_segments: String(chordSegments),
    twist_degrees: String(twistDegrees),
    tip_taper: String(tipTaper),
  });

  try {
    const response = await fetch(`${API_BASE_URL}/blade/mesh?${params.toString()}`, {
      signal,
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} from /blade/mesh`);
    }
    const payload = await response.json();
    const geometry = buildBufferGeometryFromMeshData(payload);
    return {
      geometry,
      source: 'api',
      vertexCount: payload.vertex_count ?? payload.vertices.length,
      faceCount: payload.face_count ?? payload.indices.length,
    };
  } catch (err) {
    if (err?.name === 'AbortError') {
      throw err;
    }
    const geometry = createParametricTurbineBladeGeometry({
      twistDegrees,
      tipTaper,
      spanSegments,
      chordSegments,
    });
    return {
      geometry,
      source: 'procedural',
      vertexCount: geometry.getAttribute('position').count,
      faceCount: geometry.index ? geometry.index.count / 3 : 0,
      fallbackReason: err?.message || 'Backend unavailable',
    };
  }
}

let cachedV03Frames = null;

/**
 * Fetch Dataset v0.3 FEM Kelvin temperature frames (21 time steps, 0..10s).
 */
export async function loadV03TemperatureFrames(signal) {
  if (cachedV03Frames) return cachedV03Frames;
  const response = await fetch(`${API_BASE_URL}/blade/mesh/v03/frames`, { signal });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} from /blade/mesh/v03/frames`);
  }
  cachedV03Frames = await response.json();
  return cachedV03Frames;
}

/**
 * Linearly interpolate Dataset v0.3 FEM Kelvin temperatures for timeSec in [0, 10s].
 */
export function interpolateV03Frame(frameData, timeSec) {
  const times = frameData?.times;
  const frames = frameData?.frames;
  if (!Array.isArray(times) || !Array.isArray(frames) || times.length === 0) return null;

  if (timeSec <= times[0]) return new Float32Array(frames[0]);
  const last = times.length - 1;
  if (timeSec >= times[last]) return new Float32Array(frames[last]);

  let idx = 0;
  while (idx < last - 1 && times[idx + 1] < timeSec) {
    idx += 1;
  }
  const t0 = times[idx];
  const t1 = times[idx + 1];
  const alpha = t1 > t0 ? (timeSec - t0) / (t1 - t0) : 0;
  const f0 = frames[idx];
  const f1 = frames[idx + 1];
  const out = new Float32Array(f0.length);
  for (let i = 0; i < f0.length; i++) {
    out[i] = f0[i] + alpha * (f1[i] - f0[i]);
  }
  return out;
}
