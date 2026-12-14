import * as THREE from 'three';

/**
 * Compute NACA 4-digit airfoil surface point for normalized chord parameter u in [0, 1].
 * Upper surface when isUpper=true, lower surface when isUpper=false.
 */
function nacaAirfoilPoint(u, maxThickness, maxCamber, camberPos, isUpper) {
  const x = Math.max(0, Math.min(1, u));

  // NACA 4-digit half-thickness distribution (closed trailing edge coefficient -0.1036)
  const yt =
    5 *
    maxThickness *
    (0.2969 * Math.sqrt(x) -
      0.126 * x -
      0.3516 * x * x +
      0.2843 * x * x * x -
      0.1036 * x * x * x * x);

  let yc = 0;
  let dycDx = 0;
  if (maxCamber > 0 && camberPos > 0 && camberPos < 1) {
    if (x < camberPos) {
      yc = (maxCamber / (camberPos * camberPos)) * (2 * camberPos * x - x * x);
      dycDx = ((2 * maxCamber) / (camberPos * camberPos)) * (camberPos - x);
    } else {
      const denom = (1 - camberPos) * (1 - camberPos);
      yc = (maxCamber / denom) * (1 - 2 * camberPos + 2 * camberPos * x - x * x);
      dycDx = ((2 * maxCamber) / denom) * (camberPos - x);
    }
  }

  const theta = Math.atan(dycDx);
  const sign = isUpper ? 1 : -1;
  return {
    x: x - sign * yt * Math.sin(theta),
    z: yc + sign * yt * Math.cos(theta),
  };
}

/**
 * Generate a closed, parametric 3D twisted NACA airfoil turbine blade BufferGeometry.
 */
export function createParametricTurbineBladeGeometry({
  spanHeight = 4.2,
  rootChord = 1.4,
  tipTaper = 0.32,
  twistDegrees = 38,
  maxThickness = 0.14,
  maxCamber = 0.06,
  camberPos = 0.4,
  sweep = 0.18,
  spanSegments = 40,
  chordSegments = 48,
} = {}) {
  const twistRad = THREE.MathUtils.degToRad(twistDegrees);
  const halfChordSteps = Math.floor(chordSegments / 2);
  const loopPoints = halfChordSteps * 2;

  const positions = [];
  const uvs = [];
  const indices = [];

  for (let i = 0; i <= spanSegments; i++) {
    const v = i / spanSegments;
    const y = (v - 0.5) * spanHeight;
    const chord = rootChord * (1.0 - tipTaper * v);
    const twist = v * twistRad;
    const xSweep = v * sweep;
    const cosT = Math.cos(twist);
    const sinT = Math.sin(twist);

    for (let j = 0; j <= loopPoints; j++) {
      // Map j in [0, loopPoints] around airfoil perimeter: LE -> TE (upper) -> LE (lower)
      let u;
      let isUpper;
      if (j <= halfChordSteps) {
        const s = j / halfChordSteps;
        u = 0.5 * (1 - Math.cos(s * Math.PI));
        isUpper = true;
      } else {
        const s = (j - halfChordSteps) / halfChordSteps;
        u = 0.5 * (1 + Math.cos(s * Math.PI));
        isUpper = false;
      }

      const pt = nacaAirfoilPoint(u, maxThickness, maxCamber, camberPos, isUpper);
      const localX = (pt.x - 0.35) * chord;
      const localZ = pt.z * chord;

      const x = localX * cosT - localZ * sinT + xSweep;
      const z = localX * sinT + localZ * cosT;

      positions.push(x, y, z);
      uvs.push(j / loopPoints, v);
    }
  }

  const rowStride = loopPoints + 1;
  for (let i = 0; i < spanSegments; i++) {
    for (let j = 0; j < loopPoints; j++) {
      const a = i * rowStride + j;
      const b = a + 1;
      const c = (i + 1) * rowStride + j;
      const d = c + 1;
      indices.push(a, c, b);
      indices.push(b, c, d);
    }
  }

  // Cap root (v=0) and tip (v=1) cross-sections
  const addCap = (ringStartIdx, yPos, reverseWinding) => {
    let cx = 0;
    let cz = 0;
    for (let j = 0; j < loopPoints; j++) {
      const idx = (ringStartIdx + j) * 3;
      cx += positions[idx];
      cz += positions[idx + 2];
    }
    cx /= loopPoints;
    cz /= loopPoints;

    const centerIndex = positions.length / 3;
    positions.push(cx, yPos, cz);
    uvs.push(0.5, reverseWinding ? 1 : 0);

    for (let j = 0; j < loopPoints; j++) {
      const a = ringStartIdx + j;
      const b = ringStartIdx + j + 1;
      if (reverseWinding) {
        indices.push(centerIndex, b, a);
      } else {
        indices.push(centerIndex, a, b);
      }
    }
  };

  addCap(0, -0.5 * spanHeight, false);
  addCap(spanSegments * rowStride, 0.5 * spanHeight, true);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();

  const vertexCount = positions.length / 3;
  const colors = new Float32Array(vertexCount * 3);
  const temperatures = new Float32Array(vertexCount);
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setAttribute('aTemperature', new THREE.BufferAttribute(temperatures, 1));
  return geometry;
}
