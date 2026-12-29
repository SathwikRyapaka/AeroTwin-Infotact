import { useAeroTwin } from '../context/AeroTwinContext';
import PlotlyChart from '../components/PlotlyChart';

export default function AnalyticsPage() {
  const {
    inletTemp,
    conductivity,
    time,
    pinnedProbe,
    hoverProbe,
    formatTemp,
    tempUnit,
  } = useAeroTwin();

  const minTempK = inletTemp * 0.45;
  const maxTempK = inletTemp + 40;
  const avgTempK = (minTempK + maxTempK) * 0.52;
  const activeProbe = pinnedProbe || hoverProbe;

  const sampleTempsK = Array.from({ length: 24 }, (_, i) => {
    const frac = i / 23;
    const tK = minTempK + (maxTempK - minTempK) * (0.2 + 0.8 * Math.pow(frac, 0.8));
    return tempUnit === 'C' ? +(tK - 273.15).toFixed(1) : +tK.toFixed(1);
  });

  const timePoints = [0, 2, 4, 6, 8, 10];
  const timeCurve = timePoints.map((tVal) => {
    const f = 0.35 + 0.65 * (1 - Math.exp(-tVal * (conductivity / 110)));
    const tK = 300 + (inletTemp - 300) * f;
    return tempUnit === 'C' ? +(tK - 273.15).toFixed(1) : +tK.toFixed(1);
  });

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Thermal Analytics</h1>
          <p className="page-subtitle">
            Spatial temperature distribution, temporal evolution, and probed coordinate telemetry
          </p>
        </div>
        <span className="pill pill-blue">Snapshot t = {time.toFixed(2)} s</span>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Minimum Temperature</div>
          <div className="kpi-value">{formatTemp(minTempK)}</div>
          <div className="kpi-meta">Cooled blade root region</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Average Temperature</div>
          <div className="kpi-value">{formatTemp(avgTempK)}</div>
          <div className="kpi-meta">Mean across blade surface</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Maximum Temperature</div>
          <div className="kpi-value">{formatTemp(maxTempK)}</div>
          <div className="kpi-meta">Leading-edge stagnation peak</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Selected Probe (x, y, z)</div>
          <div className="kpi-value">
            {activeProbe ? formatTemp(activeProbe.temperatureK) : 'No Probe'}
          </div>
          <div className="kpi-meta">
            {activeProbe
              ? `(${activeProbe.x.toFixed(2)}, ${activeProbe.y.toFixed(2)}, ${activeProbe.z.toFixed(2)}) m`
              : 'Click blade in 3D Digital Twin'}
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">Temperature Distribution Histogram</div>
          <PlotlyChart
            height={300}
            data={[
              {
                x: sampleTempsK,
                type: 'histogram',
                marker: { color: '#13c4c2' },
                nbinsx: 10,
              },
            ]}
            layout={{
              xaxis: { title: tempUnit === 'C' ? 'Temperature (°C)' : 'Temperature (K)' },
              yaxis: { title: 'Vertex Frequency' },
            }}
          />
        </div>

        <div className="card">
          <div className="card-title">Thermal Variation Over Time</div>
          <PlotlyChart
            height={300}
            data={[
              {
                x: timePoints,
                y: timeCurve,
                type: 'scatter',
                mode: 'lines+markers',
                fill: 'tozeroy',
                line: { color: '#073b3a', width: 2.5 },
                fillcolor: 'rgba(19, 196, 194, 0.16)',
              },
            ]}
            layout={{
              xaxis: { title: 'Time (s)' },
              yaxis: { title: tempUnit === 'C' ? 'Temperature (°C)' : 'Temperature (K)' },
            }}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-title">Spatial Heat Distribution (Spanwise Profile)</div>
        <PlotlyChart
          height={280}
          data={[
            {
              z: [
                sampleTempsK.slice(0, 6),
                sampleTempsK.slice(6, 12),
                sampleTempsK.slice(12, 18),
                sampleTempsK.slice(18, 24),
              ],
              type: 'heatmap',
              colorscale: 'Inferno',
              colorbar: { title: tempUnit === 'C' ? '°C' : 'K' },
            },
          ]}
          layout={{
            xaxis: { title: 'Chordwise Index' },
            yaxis: { title: 'Spanwise Layer' },
          }}
        />
      </div>
    </>
  );
}
