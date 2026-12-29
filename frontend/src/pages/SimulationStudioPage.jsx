import { Play, Pause, RotateCcw, CheckCircle2, AlertTriangle } from 'lucide-react';
import { useAeroTwin } from '../context/AeroTwinContext';

export default function SimulationStudioPage() {
  const {
    inletTemp,
    setInletTemp,
    conductivity,
    setConductivity,
    duration,
    setDuration,
    initialTemp,
    setInitialTemp,
    meshSource,
    setMeshSource,
    twistDegrees,
    setTwistDegrees,
    tipTaper,
    setTipTaper,
    colormap,
    setColormap,
    meshResolution,
    setMeshResolution,
    isPlaying,
    setIsPlaying,
    simRunning,
    simProgress,
    simError,
    lastPrediction,
    runBackendSimulation,
    resetSimulation,
    formatTemp,
  } = useAeroTwin();

  const validationErrors = [];
  if (inletTemp <= initialTemp) {
    validationErrors.push('Inlet gas temperature (T_in) should exceed initial temperature.');
  }
  if (conductivity <= 0) {
    validationErrors.push('Thermal conductivity (k) must be positive.');
  }
  if (duration < 1 || duration > 60) {
    validationErrors.push('Simulation duration must be between 1s and 60s.');
  }

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Simulation Studio</h1>
          <p className="page-subtitle">
            Configure boundary conditions, blade geometry, and run PINN inference via POST /predict
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={simRunning || validationErrors.length > 0}
            onClick={runBackendSimulation}
          >
            <Play size={14} />
            {simRunning ? 'Running Inference...' : 'Run Simulation'}
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => setIsPlaying((p) => !p)}
          >
            <Pause size={14} />
            {isPlaying ? 'Pause Playback' : 'Resume Playback'}
          </button>
          <button type="button" className="btn" onClick={resetSimulation}>
            <RotateCcw size={14} />
            Reset
          </button>
        </div>
      </div>

      {validationErrors.length > 0 && (
        <div className="alert alert-error">
          <AlertTriangle size={16} />
          <span>{validationErrors[0]}</span>
        </div>
      )}

      {simError && (
        <div className="alert alert-error">
          <AlertTriangle size={16} />
          <span>Backend /predict error: {simError}</span>
        </div>
      )}

      {lastPrediction && !simError && (
        <div className="alert alert-success">
          <CheckCircle2 size={16} />
          <span>
            PINN inference completed in {lastPrediction.inference_time_ms} ms ({lastPrediction.num_coordinates} points × {lastPrediction.time_steps.length} time steps) — PDE residual: {lastPrediction.pde_residual?.toExponential(3)}
          </span>
        </div>
      )}

      <div className="card">
        <div className="card-title">
          <span>Simulation Progress &amp; Status</span>
          <span className={`pill ${simRunning ? 'pill-amber' : lastPrediction ? 'pill-green' : 'pill-blue'}`}>
            {simRunning ? 'Running' : lastPrediction ? 'Completed' : 'Ready'}
          </span>
        </div>
        <div className="progress-track">
          <div className="progress-fill" style={{ width: `${simProgress}%` }} />
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">Thermal &amp; Temporal Parameters</div>

          <div className="form-group">
            <div className="form-label">
              <span>Inlet Gas Temperature (T_in)</span>
              <span className="form-value">{formatTemp(inletTemp, 0)}</span>
            </div>
            <input
              type="range"
              min={600}
              max={1800}
              step={10}
              value={inletTemp}
              onChange={(e) => setInletTemp(parseFloat(e.target.value))}
            />
          </div>

          <div className="form-group">
            <div className="form-label">
              <span>Initial Blade Temperature (T_0)</span>
              <span className="form-value">{formatTemp(initialTemp, 0)}</span>
            </div>
            <input
              type="range"
              min={250}
              max={600}
              step={10}
              value={initialTemp}
              onChange={(e) => setInitialTemp(parseFloat(e.target.value))}
            />
          </div>

          <div className="form-group">
            <div className="form-label">
              <span>Thermal Conductivity (k)</span>
              <span className="form-value">{conductivity.toFixed(1)} W/m·K</span>
            </div>
            <input
              type="range"
              min={5}
              max={80}
              step={0.5}
              value={conductivity}
              onChange={(e) => setConductivity(parseFloat(e.target.value))}
            />
          </div>

          <div className="form-group">
            <div className="form-label">
              <span>Simulation Duration (t_end)</span>
              <span className="form-value">{duration.toFixed(1)} s</span>
            </div>
            <input
              type="range"
              min={2}
              max={30}
              step={1}
              value={duration}
              onChange={(e) => setDuration(parseFloat(e.target.value))}
            />
          </div>
        </div>

        <div className="card">
          <div className="card-title">Blade Geometry &amp; Rendering</div>

          <div className="form-group">
            <div className="form-label"><span>Blade Geometry Source</span></div>
            <select
              className="select"
              value={meshSource}
              onChange={(e) => setMeshSource(e.target.value)}
            >
              <option value="dataset_v03">Dataset v0.3 FEM Blade (10,932 verts)</option>
              <option value="parametric">Parametric NACA Blade</option>
              <option value="nasa_eee_rotor1">NASA EEE HPT Rotor-1 (Real Grid)</option>
            </select>
          </div>

          <div className="form-group">
            <div className="form-label">
              <span>Spanwise Twist Angle</span>
              <span className="form-value">{twistDegrees}&deg;</span>
            </div>
            <input
              type="range"
              min={0}
              max={75}
              step={1}
              value={twistDegrees}
              onChange={(e) => setTwistDegrees(parseFloat(e.target.value))}
            />
          </div>

          <div className="form-group">
            <div className="form-label">
              <span>Tip Taper Ratio</span>
              <span className="form-value">{Math.round(tipTaper * 100)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.6}
              step={0.02}
              value={tipTaper}
              onChange={(e) => setTipTaper(parseFloat(e.target.value))}
            />
          </div>

          <div className="grid-2">
            <div className="form-group">
              <div className="form-label"><span>Thermal Colormap</span></div>
              <select
                className="select"
                value={colormap}
                onChange={(e) => setColormap(e.target.value)}
              >
                <option value="inferno">Inferno</option>
                <option value="viridis">Viridis</option>
                <option value="coolwarm">Coolwarm</option>
                <option value="thermal">Thermal</option>
              </select>
            </div>
            <div className="form-group">
              <div className="form-label"><span>Mesh Resolution</span></div>
              <select
                className="select"
                value={meshResolution}
                onChange={(e) => setMeshResolution(e.target.value)}
              >
                <option value="low">Coarse (20×24)</option>
                <option value="medium">Standard (40×48)</option>
                <option value="high">High (72×72, 5k+ verts)</option>
              </select>
            </div>
          </div>
        </div>
      </div>

      {lastPrediction && (
        <div className="card">
          <div className="card-title">Latest Backend POST /predict Response</div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time Step (s)</th>
                  <th>Min Predicted</th>
                  <th>Max Predicted</th>
                  <th>Sample Count</th>
                </tr>
              </thead>
              <tbody>
                {lastPrediction.fields.map((f) => (
                  <tr key={f.t}>
                    <td>{f.t.toFixed(2)} s</td>
                    <td>{formatTemp(f.min_temp_k, 2)}</td>
                    <td>{formatTemp(f.max_temp_k, 2)}</td>
                    <td>{f.temperatures_k.length}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
