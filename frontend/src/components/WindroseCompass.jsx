const SECTORS = [
  { angle: 0, label: 'N', preset: 'top_span', weight: 0.92 },
  { angle: 45, label: 'NE', preset: 'iso', weight: 0.78 },
  { angle: 90, label: 'E', preset: 'trailing_edge', weight: 0.64 },
  { angle: 135, label: 'SE', preset: 'iso', weight: 0.48 },
  { angle: 180, label: 'S', preset: 'root_section', weight: 0.42 },
  { angle: 225, label: 'SW', preset: 'iso', weight: 0.56 },
  { angle: 270, label: 'W', preset: 'leading_edge', weight: 0.74 },
  { angle: 315, label: 'NW', preset: 'top_span', weight: 0.86 },
];

export default function WindroseCompass({
  activePreset = 'iso',
  inletTemp = 1250,
  time = 3.5,
  onSelectPreset,
}) {
  const headingDeg =
    activePreset === 'top_span'
      ? 0
      : activePreset === 'trailing_edge'
      ? 90
      : activePreset === 'root_section'
      ? 180
      : activePreset === 'leading_edge'
      ? 270
      : 45;

  const flowIntensity = Math.min(1, 0.4 + ((inletTemp - 700) / 900) * 0.6);

  return (
    <div className="windrose-hud" role="region" aria-label="Aero-thermal windrose compass">
      <div className="windrose-header">
        <span>THERMAL FLOW ROSE</span>
        <span className="windrose-deg">{headingDeg}&deg;</span>
      </div>

      <svg viewBox="0 0 120 120" className="windrose-svg">
        <circle cx="60" cy="60" r="52" className="windrose-ring-outer" />
        <circle cx="60" cy="60" r="36" className="windrose-ring-inner" />
        <circle cx="60" cy="60" r="20" className="windrose-ring-inner" />

        {SECTORS.map((sec) => {
          const rad = ((sec.angle - 90) * Math.PI) / 180;
          const barLen = 14 + sec.weight * flowIntensity * 28;
          const x2 = 60 + Math.cos(rad) * barLen;
          const y2 = 60 + Math.sin(rad) * barLen;
          const lx = 60 + Math.cos(rad) * 45;
          const ly = 60 + Math.sin(rad) * 45;
          const isLeading = sec.angle === 0 || sec.angle === 45 || sec.angle === 315;

          return (
            <g
              key={sec.label}
              className="windrose-sector"
              onClick={() => onSelectPreset?.(sec.preset)}
              style={{ cursor: 'pointer' }}
            >
              <line
                x1="60"
                y1="60"
                x2={x2}
                y2={y2}
                stroke={isLeading ? '#d4a017' : '#13c4c2'}
                strokeWidth={isLeading ? 3.2 : 2.2}
                strokeLinecap="round"
                opacity={0.85}
              />
              <text
                x={lx}
                y={ly + 3}
                textAnchor="middle"
                className="windrose-label"
              >
                {sec.label}
              </text>
            </g>
          );
        })}

        <g transform={`rotate(${headingDeg + Math.sin(time) * 4} 60 60)`}>
          <polygon points="60,16 64,60 60,54 56,60" fill="#f0c243" />
          <polygon points="60,104 63,60 60,65 57,60" fill="#13c4c2" opacity="0.7" />
        </g>

        <circle cx="60" cy="60" r="4.5" fill="#000000" stroke="#13c4c2" strokeWidth="1.5" />
      </svg>

      <div className="windrose-footer">
        Click sector to orient 3D camera
      </div>
    </div>
  );
}
