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

export default function ColorScaleLegend({ colormap = 'inferno', minTemp, maxTemp, unit = 'K' }) {
  const meta = COLORMAP_METADATA[colormap] || COLORMAP_METADATA.inferno;
  const convert = (val) => (unit === 'C' ? Math.round(val - 273.15) : Math.round(val));
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => convert(minTemp + f * (maxTemp - minTemp)));
  const unitLabel = unit === 'C' ? '°C' : 'K';

  return (
    <div
      className="viewport-overlay overlay-bottom-right"
      role="region"
      aria-label={`Temperature color legend from ${ticks[0]} to ${ticks[4]} ${unitLabel}`}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
        <span style={{ fontWeight: 700, color: '#000000' }}>Temperature ({unitLabel})</span>
        <span className="pill pill-teal">{meta.label}</span>
      </div>
      <div className="colorbar-bar" style={{ background: meta.gradient }} />
      <div className="colorbar-ticks" aria-hidden="true">
        {ticks.map((_, idx) => (
          <span key={idx} className="colorbar-tick-mark" />
        ))}
      </div>
      <div className="colorbar-labels">
        {ticks.map((val, idx) => (
          <span key={idx}>{val}</span>
        ))}
      </div>
    </div>
  );
}
