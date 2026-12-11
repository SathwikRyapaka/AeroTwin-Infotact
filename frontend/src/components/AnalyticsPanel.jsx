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
        marker: { color: '#f59e0b' },
      },
      {
        x: ['10k Pts', '50k Pts', '250k Pts', '1M Pts'],
        y: [0.008, 0.012, 0.028, 0.095],
        name: 'AeroTwin PINN Inference (s)',
        type: 'bar',
        marker: { color: '#38bdf8' },
      },
    ];

    const layout = {
      title: {
        text: 'Compute Latency: AeroTwin PINN vs. Traditional CFD (Log Scale)',
        font: { color: '#f3f4f6', size: 15 },
      },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(10,14,23,0.6)',
      barmode: 'group',
      xaxis: {
        title: 'Mesh / Collocation Resolution',
        color: '#9ca3af',
        gridcolor: '#1f2937',
      },
      yaxis: {
        title: 'Execution Time (seconds, log)',
        type: 'log',
        color: '#9ca3af',
        gridcolor: '#1f2937',
      },
      legend: { font: { color: '#e5e7eb' } },
      margin: { t: 54, r: 24, b: 54, l: 64 },
    };

    Plotly.newPlot(el, traces, layout, { responsive: true, displayModeBar: false });

    return () => {
      Plotly.purge(el);
    };
  }, []);

  return (
    <div className="analytics-container">
      <div className="chart-card" ref={chartRef} />
    </div>
  );
}
