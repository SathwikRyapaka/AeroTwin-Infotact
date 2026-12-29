import { useEffect, useRef } from 'react';
import Plotly from 'plotly.js/dist/plotly';

export default function PlotlyChart({ data, layout = {}, height = 320 }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return undefined;

    const mergedLayout = {
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#f6f5f0',
      font: { family: 'Lato, system-ui, sans-serif', color: '#073b3a', size: 12 },
      margin: { t: 40, r: 20, b: 48, l: 58 },
      ...layout,
      xaxis: {
        gridcolor: '#e4e8e5',
        zerolinecolor: '#cbd5e1',
        ...(layout.xaxis || {}),
      },
      yaxis: {
        gridcolor: '#e4e8e5',
        zerolinecolor: '#cbd5e1',
        ...(layout.yaxis || {}),
      },
    };

    Plotly.newPlot(el, data, mergedLayout, {
      responsive: true,
      displayModeBar: false,
    });

    return () => {
      Plotly.purge(el);
    };
  }, [data, layout]);

  return <div ref={containerRef} style={{ width: '100%', height }} />;
}
