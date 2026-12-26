import { useState } from 'react';
import { Upload, CheckCircle2, AlertTriangle, Eye } from 'lucide-react';
import { useAeroTwin } from '../context/AeroTwinContext';
import { fetchDatasetPreview } from '../services/api';
import PlotlyChart from '../components/PlotlyChart';

function parseCsvText(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) return { headers: [], rows: [], missingCount: 0 };
  const headers = lines[0].split(',').map((h) => h.trim());
  const rows = [];
  let missingCount = 0;

  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(',');
    const row = {};
    headers.forEach((h, idx) => {
      const raw = (parts[idx] ?? '').trim();
      if (raw === '' || raw.toLowerCase() === 'nan') missingCount += 1;
      row[h] = raw;
    });
    rows.push(row);
  }
  return { headers, rows, missingCount };
}

export default function DataManagementPage() {
  const { externalDatasets, uploadedDatasets, setUploadedDatasets } = useAeroTwin();
  const [selectedColumns, setSelectedColumns] = useState(['x', 'y', 'z', 't', 'T']);
  const [previewData, setPreviewData] = useState(null);
  const [previewSource, setPreviewSource] = useState('');
  const [uploadError, setUploadError] = useState(null);

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);

    const reader = new FileReader();
    reader.onload = () => {
      const parsed = parseCsvText(String(reader.result || ''));
      if (parsed.headers.length === 0) {
        setUploadError('Uploaded CSV has no readable header or rows.');
        return;
      }
      const requiredCols = ['x', 'y', 'z', 't'];
      const hasCoords = requiredCols.every((c) => parsed.headers.includes(c));
      const newItem = {
        id: `upload-${Date.now()}`,
        name: file.name,
        origin: 'Uploaded CSV',
        headers: parsed.headers,
        rows: parsed.rows,
        rowCount: parsed.rows.length,
        missingCount: parsed.missingCount,
        valid: hasCoords && parsed.missingCount === 0,
      };
      setUploadedDatasets((prev) => [newItem, ...prev]);
      setSelectedColumns(parsed.headers.slice(0, 6));
      setPreviewData(parsed.rows.slice(0, 8));
      setPreviewSource(`Uploaded: ${file.name}`);
    };
    reader.readAsText(file);
  };

  const handlePreviewExternal = async (dataset) => {
    try {
      const res = await fetchDatasetPreview(dataset.id, 8);
      if (Array.isArray(res.sample)) {
        setPreviewData(res.sample);
        setSelectedColumns(Object.keys(res.sample[0] || {}));
      } else {
        setPreviewData([res.sample]);
        setSelectedColumns(Object.keys(res.sample || {}));
      }
      setPreviewSource(`Ingested External: ${dataset.name}`);
    } catch (err) {
      setUploadError(err?.message || 'Failed to load dataset preview');
    }
  };

  const toggleColumn = (col) => {
    setSelectedColumns((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const activeScatterRows = Array.isArray(previewData) ? previewData : [];
  const canPlot =
    activeScatterRows.length > 0 &&
    activeScatterRows[0].x !== undefined &&
    activeScatterRows[0].y !== undefined;

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Data Management</h1>
          <p className="page-subtitle">
            Upload, validate, and preview CSV sensor datasets alongside ingested NASA &amp; Hugging Face datasets
          </p>
        </div>
        <label className="btn btn-primary" style={{ cursor: 'pointer' }}>
          <Upload size={14} />
          Upload CSV Dataset
          <input
            type="file"
            accept=".csv"
            style={{ display: 'none' }}
            onChange={handleFileUpload}
          />
        </label>
      </div>

      {uploadError && (
        <div className="alert alert-error">
          <AlertTriangle size={16} />
          <span>{uploadError}</span>
        </div>
      )}

      <div className="card">
        <div className="card-title">
          <span>Uploaded User Datasets</span>
          <span className="pill pill-blue">{uploadedDatasets.length} Uploaded</span>
        </div>
        {uploadedDatasets.length === 0 ? (
          <div style={{ fontSize: 13, color: '#718096' }}>
            No user CSV uploaded yet. Upload a CSV containing <code>x, y, z, t, T</code> columns to validate and inspect it.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>File Name</th>
                  <th>Source</th>
                  <th>Rows</th>
                  <th>Missing Values</th>
                  <th>Validation</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {uploadedDatasets.map((ds) => (
                  <tr key={ds.id}>
                    <td style={{ fontWeight: 600 }}>{ds.name}</td>
                    <td><span className="pill pill-green">{ds.origin}</span></td>
                    <td>{ds.rowCount}</td>
                    <td>{ds.missingCount}</td>
                    <td>
                      {ds.valid ? (
                        <span className="pill pill-green"><CheckCircle2 size={11} /> Validated</span>
                      ) : (
                        <span className="pill pill-amber">Needs Review</span>
                      )}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setPreviewData(ds.rows.slice(0, 8));
                          setSelectedColumns(ds.headers);
                          setPreviewSource(`Uploaded: ${ds.name}`);
                        }}
                      >
                        <Eye size={12} /> Preview
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="card">
        <div className="card-title">
          <span>Ingested Scientific &amp; Sample Datasets (Backend /datasets/external)</span>
          <span className="pill pill-teal">{externalDatasets.length} Sources</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th>Platform &amp; License</th>
                <th>Geometry / Scope</th>
                <th>Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {externalDatasets.map((ds) => (
                <tr key={ds.id}>
                  <td style={{ fontWeight: 600 }}>{ds.name}</td>
                  <td>{ds.platform} ({ds.license})</td>
                  <td>{ds.geometry_type}</td>
                  <td>
                    <span className={`pill ${ds.available_locally ? 'pill-green' : 'pill-amber'}`}>
                      {ds.available_locally ? 'Ingested Locally' : 'Remote Only'}
                    </span>
                  </td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => handlePreviewExternal(ds)}
                    >
                      <Eye size={12} /> Preview
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {previewData && (
        <div className="grid-2">
          <div className="card">
            <div className="card-title">
              <span>Dataset Preview — {previewSource}</span>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 10 }}>
              {Object.keys(previewData[0] || {}).map((col) => (
                <button
                  key={col}
                  type="button"
                  className={`btn btn-sm ${selectedColumns.includes(col) ? 'btn-active' : ''}`}
                  onClick={() => toggleColumn(col)}
                >
                  {col}
                </button>
              ))}
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    {selectedColumns.map((col) => (
                      <th key={col}>{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {previewData.map((row, rIdx) => (
                    <tr key={rIdx}>
                      {selectedColumns.map((col) => (
                        <td key={col}>{String(row[col] ?? '—')}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div className="card-title">Spatial-Temporal Distribution Preview</div>
            {canPlot ? (
              <PlotlyChart
                height={280}
                data={[
                  {
                    x: activeScatterRows.map((r) => parseFloat(r.x)),
                    y: activeScatterRows.map((r) => parseFloat(r.y)),
                    mode: 'markers',
                    type: 'scatter',
                    marker: {
                      size: 10,
                      color: activeScatterRows.map((r) => parseFloat(r.T || r.temperature || 300)),
                      colorscale: 'Inferno',
                      showscale: true,
                    },
                  },
                ]}
                layout={{
                  xaxis: { title: 'x (m)' },
                  yaxis: { title: 'y (m)' },
                }}
              />
            ) : (
              <div style={{ fontSize: 13, color: '#718096' }}>
                Select a coordinate-bearing CSV dataset (such as SISSA Unsteady Heat or an uploaded CSV with x, y columns) to plot spatial distribution.
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}
