export const THERMAL_PRESETS = [
  {
    id: 'parametric',
    label: 'Transient Parametric (Default)',
    description: 'Smooth leading-edge & spanwise heat diffusion over t ∈ [0, 10s].',
  },
  {
    id: 'pinn_live',
    label: 'Live PINN (/api/predict)',
    description: 'Real-time PyTorch PINN predictions streamed from FastAPI /api/predict.',
  },
  {
    id: 'leading_edge_hotspot',
    label: 'Leading-Edge Stagnation Hotspot',
    description: 'Gaussian stagnation peak along the leading edge and mid-span.',
  },
  {
    id: 'tip_shroud_gradient',
    label: 'Spanwise Root-to-Tip Gradient',
    description: 'Cooled blade root transitioning smoothly to hot tip shroud.',
  },
  {
    id: 'radial_cooling_channels',
    label: 'Internal Cooling Channel Waves',
    description: 'Periodic cooling-passage bands to test high-frequency heatmap smoothness.',
  },
];

/**
 * Generate mock per-vertex Kelvin temperatures on a BufferGeometry for heatmap testing.
 * Returns null for 'parametric' so the default time-dependent field is used.
 */
export function generatePresetTemperatures(
  presetId,
  geometry,
  { time = 3.5, inletTemp = 1250, conductivity = 11.4 } = {}
) {
  if (!geometry || presetId === 'parametric') return null;

  const posAttr = geometry.getAttribute('position');
  if (!posAttr) return null;

  const count = posAttr.count;
  const minTemp = inletTemp * 0.45;
  const maxTemp = inletTemp + 40;
  const tempRange = maxTemp - minTemp;
  const timeFactor = 0.4 + 0.6 * (1 - Math.exp(-time * (conductivity / 110)));

  const temperatures = new Array(count);

  for (let i = 0; i < count; i++) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = posAttr.getZ(i);

    const spanNorm = Math.max(0, Math.min(1, (y + 2.1) / 4.2));
    const chordNorm = Math.max(0, Math.min(1, (x + 0.5) / 1.4));
    let norm = 0.5;

    if (presetId === 'leading_edge_hotspot') {
      const dx = chordNorm - 0.15;
      const dy = spanNorm - 0.6;
      const gaussian = Math.exp(-(dx * dx * 8.0 + dy * dy * 4.5));
      norm = Math.max(0, Math.min(1, (0.2 + 0.8 * gaussian) * timeFactor));
    } else if (presetId === 'tip_shroud_gradient') {
      norm = Math.max(0, Math.min(1, Math.pow(spanNorm, 0.85) * timeFactor));
    } else if (presetId === 'radial_cooling_channels') {
      const wave = 0.5 + 0.5 * Math.sin(chordNorm * Math.PI * 4.0 + z * 2.5);
      norm = Math.max(0, Math.min(1, (0.35 * spanNorm + 0.65 * wave) * timeFactor));
    }

    temperatures[i] = +(minTemp + norm * tempRange).toFixed(2);
  }

  return temperatures;
}
