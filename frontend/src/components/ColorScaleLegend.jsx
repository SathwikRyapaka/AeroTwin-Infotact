const COLORMAP_METADATA = {
  inferno: {
    label: 'Inferno',
    gradient: 'linear-gradient(90deg, #0d082a 0%, #57106e 25%, #bc3754 50%, #f98e09 75%, #fcffa4 100%)',
  },
  viridis: {
    label: 'Viridis',
    gradient: 'linear-gradient(90deg, #440154 0%, #3b528b 25%, #21918c 50%, #5ec962 75%, #fde725 100%)',
  },
  coolwarm: {
    label: 'Coolwarm',
    gradient: 'linear-gradient(90deg, #3b4cc0 0%, #8db0fe 25%, #dddddd 50%, #f4987a 75%, #b40426 100%)',
  },
  thermal: {
    label: 'Thermal',
    gradient: 'linear-gradient(90deg, #0033ff 0%, #00ccff 33%, #ff4400 66%, #ffee00 100%)',
  },
};

export default function ColorScaleLegend({ colormap = 'inferno', minTemp, maxTemp }) {
  const meta = COLORMAP_METADATA[colormap] || COLORMAP_METADATA.inferno;
  const q25 = Math.round(minTemp + (maxTemp - minTemp) * 0.25);
  const mid = Math.round((minTemp + maxTemp) / 2);
  const q75 = Math.round(minTemp + (maxTemp - minTemp) * 0.75);

  return (
    <div className="colorbar-hud" role="region" aria-label="Scientific temperature color scale">
      <div className="colorbar-header">
        <span style={{ fontWeight: 600, color: '#f4ebd0' }}>Temperature Field (K)</span>
        <span className="colorbar-badge">{meta.label}</span>
      </div>

      <div
        className="colorbar-gradient"
        style={{ background: meta.gradient }}
      />

      <div className="colorbar-ticks">
        <span />
        <span />
        <span />
        <span />
        <span />
      </div>

      <div className="colorbar-labels">
        <span>{minTemp} K</span>
        <span>{q25}</span>
        <span>{mid} K</span>
        <span>{q75}</span>
        <span>{maxTemp} K</span>
      </div>
    </div>
  );
}
