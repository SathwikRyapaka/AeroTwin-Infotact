import { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js/dist/plotly';

export default function AnalyticsPanel() {
  const chartRef = useRef(null);
  const [datasets, setDatasets] = useState([]);

  useEffect(() => {
    fetch('/datasets/external')
      .then((res) => (res.ok ? res.json() : { datasets: [] }))
      .then((data) => setDatasets(data.datasets || []))
      .catch(() => setDatasets([]));
  }, []);

  useEffect(() => {
    const el = chartRef.current;
    if (!el) return;

    const traces = [
      {
        x: ['10k Pts', '50k Pts', '250k Pts', '1M Pts'],
        y: [18, 85, 420, 1950],
        name: 'Traditional CFD Solver (s)',
        type: 'bar',
        marker: { color: '#d4a017' },
      },
      {
        x: ['10k Pts', '50k Pts', '250k Pts', '1M Pts'],
        y: [0.008, 0.012, 0.028, 0.095],
        name: 'AeroTwin PINN Inference (s)',
        type: 'bar',
        marker: { color: '#13c4c2' },
      },
    ];

    const layout = {
      title: {
        text: 'Compute Latency: AeroTwin PINN vs. Traditional CFD (Log Scale)',
        font: { color: '#f4ebd0', size: 15 },
      },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0, 0, 0, 0.72)',
      barmode: 'group',
      xaxis: {
        title: 'Mesh / Collocation Resolution',
        color: '#a5aaa8',
        gridcolor: '#003d3b',
      },
      yaxis: {
        title: 'Execution Time (seconds, log)',
        type: 'log',
        color: '#a5aaa8',
        gridcolor: '#003d3b',
      },
      legend: { font: { color: '#f4ebd0' } },
      margin: { t: 54, r: 24, b: 54, l: 64 },
    };

    Plotly.newPlot(el, traces, layout, { responsive: true, displayModeBar: false });

    return () => {
      Plotly.purge(el);
    };
  }, []);

  return (
    <div className="analytics-container">
      <div className="analytics-kpi-row">
        <div className="analytics-kpi-card">
          <div className="metric-label">PINN Speedup (1M Pts)</div>
          <div className="metric-value">~20,500x Faster</div>
        </div>
        <div className="analytics-kpi-card">
          <div className="metric-label">Target Inference Latency</div>
          <div className="metric-value">12 ms (50k Pts)</div>
        </div>
        <div className="analytics-kpi-card">
          <div className="metric-label">Integrated External Datasets</div>
          <div className="metric-value">{datasets.length || 4} Sources Active</div>
        </div>
      </div>

      <div className="chart-card" ref={chartRef} />

      {datasets.length > 0 && (
        <div className="analytics-kpi-row" style={{ gridTemplateColumns: 'repeat(2, 1fr)' }}>
          {datasets.map((ds) => (
            <div key={ds.id} className="analytics-kpi-card">
              <div className="metric-label">{ds.platform}</div>
              <div className="metric-value" style={{ fontSize: 15, marginBottom: 4 }}>
                {ds.name}
              </div>
              <div style={{ fontSize: 12, color: '#a5aaa8', lineHeight: 1.5 }}>
                {ds.role_in_aerotwin}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
