import { useEffect, useRef } from 'react';
import Plotly from 'plotly.js/dist/plotly';

export default function AnalyticsPanel() {
  const chartRef = useRef(null);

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
          <div className="metric-label">Physics Residual Target</div>
          <div className="metric-value">&lt; 1.5e-4</div>
        </div>
      </div>
      <div className="chart-card" ref={chartRef} />
    </div>
  );
}
