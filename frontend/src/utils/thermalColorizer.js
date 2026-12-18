import * as THREE from 'three';

/**
 * Sample RGB color in [0, 1] for normalized scalar t in [0, 1].
 */
export function sampleColormap(t, colormap = 'inferno') {
  const clamped = Math.max(0, Math.min(1, t));
  if (colormap === 'viridis') {
    const r = Math.min(1, Math.max(0, 0.267 + 0.329 * clamped + 0.4 * Math.pow(clamped, 3)));
    const g = Math.min(1, Math.max(0, 0.005 + 0.873 * clamped - 0.12 * Math.pow(clamped, 2)));
    const b = Math.min(1, Math.max(0, 0.329 + 0.45 * Math.sin(clamped * Math.PI) - 0.2 * clamped));
    return [r, g, b];
  }
  if (colormap === 'coolwarm') {
    if (clamped < 0.5) {
      const s = clamped * 2.0;
      return [0.23 + 0.64 * s, 0.3 + 0.57 * s, 0.75 + 0.12 * s];
    }
    const s = (clamped - 0.5) * 2.0;
    return [0.87 - 0.16 * s, 0.87 - 0.85 * s, 0.87 - 0.72 * s];
  }
  if (colormap === 'thermal') {
    const r = Math.min(1, Math.max(0, clamped * 1.6 - 0.2));
    const g = Math.min(1, Math.max(0, Math.sin(clamped * Math.PI) * 0.85));
    const b = Math.min(1, Math.max(0, 1.0 - clamped * 1.4));
    return [r, g, b];
  }
  // inferno
  const r = Math.min(1, Math.max(0, 0.05 + 1.35 * Math.pow(clamped, 0.75)));
  const g = Math.min(1, Math.max(0, 1.1 * Math.pow(Math.max(0, clamped - 0.25), 1.4)));
  const b = Math.min(1, Math.max(0, 0.25 + 0.6 * Math.sin(clamped * Math.PI) - 0.55 * clamped));
  return [r, g, b];
}

/**
 * Ensure `color` and `aTemperature` BufferAttributes exist with DynamicDrawUsage.
 */
export function ensureThermalBufferAttributes(geometry) {
  const posAttr = geometry.getAttribute('position');
  const count = posAttr.count;

  let colorAttr = geometry.getAttribute('color');
  if (!colorAttr || colorAttr.count !== count) {
    colorAttr = new THREE.BufferAttribute(new Float32Array(count * 3), 3);
    colorAttr.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('color', colorAttr);
  } else {
    colorAttr.setUsage(THREE.DynamicDrawUsage);
  }

  let tempAttr = geometry.getAttribute('aTemperature');
  if (!tempAttr || tempAttr.count !== count) {
    tempAttr = new THREE.BufferAttribute(new Float32Array(count), 1);
    tempAttr.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute('aTemperature', tempAttr);
  } else {
    tempAttr.setUsage(THREE.DynamicDrawUsage);
  }

  return { posAttr, colorAttr, tempAttr, count };
}

/**
 * Update per-vertex `color` and `aTemperature` BufferAttributes in-place.
 * Uses `temperatures` array if provided, otherwise computes the parametric preview field.
 */
export function applyVertexThermalColors(
  geometry,
  { temperatures = null, time = 0, inletTemp = 1250, conductivity = 28.5, colormap = 'inferno' } = {}
) {
  const { posAttr, colorAttr, tempAttr, count } = ensureThermalBufferAttributes(geometry);

  const minTemp = inletTemp * 0.45;
  const maxTemp = inletTemp + 40;
  const tempRange = Math.max(1e-5, maxTemp - minTemp);

  if (Array.isArray(temperatures) && temperatures.length === count) {
    for (let i = 0; i < count; i++) {
      const tempK = temperatures[i];
      const normalized = Math.max(0, Math.min(1, (tempK - minTemp) / tempRange));
      tempAttr.setX(i, tempK);
      const [r, g, b] = sampleColormap(normalized, colormap);
      colorAttr.setXYZ(i, r, g, b);
    }
  } else {
    const timeFactor = 0.35 + 0.65 * (1 - Math.exp(-time * (conductivity / 110)));
    const tempScale = (inletTemp - 700) / 900;

    for (let i = 0; i < count; i++) {
      const x = posAttr.getX(i);
      const y = posAttr.getY(i);
      const leadingEdgeBias = Math.max(0, Math.min(1, 1 - (x + 0.5) / 1.4));
      const spanBias = Math.max(0, Math.min(1, (y + 2.1) / 4.2));
      const normalized = Math.max(
        0,
        Math.min(1, (0.45 * leadingEdgeBias + 0.35 * spanBias + 0.2 * tempScale) * timeFactor)
      );

      tempAttr.setX(i, minTemp + normalized * tempRange);
      const [r, g, b] = sampleColormap(normalized, colormap);
      colorAttr.setXYZ(i, r, g, b);
    }
  }

  tempAttr.needsUpdate = true;
  colorAttr.needsUpdate = true;
  return { minTemp, maxTemp };
}
