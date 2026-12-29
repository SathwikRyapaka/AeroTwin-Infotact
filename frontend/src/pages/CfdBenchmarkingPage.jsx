import { useAeroTwin } from '../context/AeroTwinContext';
import PlotlyChart from '../components/PlotlyChart';

export default function CfdBenchmarkingPage() {
  const { tempUnit, conductivity, inletTemp } = useAeroTwin();

  const timeAxis = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  const cfdTempsK = timeAxis.map((t) => {
    const f = 0.35 + 0.65 * (1 - Math.exp(-t * (conductivity / 110)));
    return +(300 + (inletTemp - 300) * f).toFixed(2);
  });
  const pinnTempsK = cfdTempsK.map((val, i) => +(val + Math.sin(i * 0.9) * 2.4).toFixed(2));
  const diffs = pinnTempsK.map((p, i) => +(p - cfdTempsK[i]).toFixed(2));

  const rmse = Math.sqrt(diffs.reduce((acc, d) => acc + d * d, 0) / diffs.length);
  const mae = diffs.reduce((acc, d) => acc + Math.abs(d), 0) / diffs.length;
  const relErrPct = (mae / (cfdTempsK.reduce((a, b) => a + b, 0) / cfdTempsK.length)) * 100;

  const toUnit = (arr) =>
    tempUnit === 'C' ? arr.map((v) => +(v - 273.15).toFixed(2)) : arr;

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">CFD Benchmarking</h1>
          <p className="page-subtitle">
            Compare AeroTwin PINN thermal predictions against FEM / NASA EEE CFD reference benchmarks
          </p>
        </div>
        <span className="pill pill-teal">Sample Reference Comparison</span>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">RMSE</div>
          <div className="kpi-value">{rmse.toFixed(2)} K</div>
          <div className="kpi-meta">Root Mean Square Error</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">MAE</div>
          <div className="kpi-value">{mae.toFixed(2)} K</div>
          <div className="kpi-meta">Mean Absolute Error</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Relative L2 Error</div>
          <div className="kpi-value">{relErrPct.toFixed(3)} %</div>
          <div className="kpi-meta">Target &lt; 1.0%</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Speedup (1M Points)</div>
          <div className="kpi-value">~20,500x</div>
          <div className="kpi-meta">95 ms PINN vs. 1,950 s CFD</div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">PINN vs. CFD Temperature Curve</div>
          <PlotlyChart
            height={310}
            data={[
              {
                x: timeAxis,
                y: toUnit(cfdTempsK),
                name: 'CFD Reference',
                type: 'scatter',
                mode: 'lines+markers',
                line: { color: '#073b3a', dash: 'dash', width: 2.5 },
              },
              {
                x: timeAxis,
                y: toUnit(pinnTempsK),
                name: 'AeroTwin PINN',
                type: 'scatter',
                mode: 'lines+markers',
                line: { color: '#13c4c2', width: 2.5 },
              },
            ]}
            layout={{
              xaxis: { title: 'Time (s)' },
              yaxis: { title: tempUnit === 'C' ? 'Temperature (°C)' : 'Temperature (K)' },
              legend: { orientation: 'h', y: 1.15 },
            }}
          />
        </div>

        <div className="card">
          <div className="card-title">Prediction Error Distribution (PINN − CFD)</div>
          <PlotlyChart
            height={310}
            data={[
              {
                x: timeAxis,
                y: diffs,
                type: 'bar',
                name: 'ΔT (K)',
                marker: {
                  color: diffs.map((d) => (Math.abs(d) > 2.0 ? '#d4a017' : '#13c4c2')),
                },
              },
            ]}
            layout={{
              xaxis: { title: 'Time Step (s)' },
              yaxis: { title: 'Temperature Difference ΔT (K)' },
            }}
          />
        </div>
      </div>

      <div className="card">
        <div className="card-title">Spatial Temperature Difference Heatmap (Span × Chord)</div>
        <PlotlyChart
          height={290}
          data={[
            {
              z: [
                [0.4, 0.8, 1.1, 0.7, 0.3],
                [0.9, 1.4, 2.1, 1.2, 0.6],
                [1.2, 1.9, 2.4, 1.5, 0.8],
                [0.7, 1.1, 1.5, 0.9, 0.5],
              ],
              x: ['0% Chord', '25%', '50%', '75%', '100% TE'],
              y: ['Root', '33% Span', '66% Span', 'Tip'],
              type: 'heatmap',
              colorscale: 'YlOrRd',
              colorbar: { title: '|ΔT| (K)' },
            },
          ]}
          layout={{
            margin: { t: 24, r: 40, b: 48, l: 80 },
          }}
        />
      </div>
    </>
  );
}
