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
  twistDegrees = 38,
  tipTaper = 0.32,
  spanSegments = 40,
  chordSegments = 48,
  signal,
} = {}) {
  const params = new URLSearchParams({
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
