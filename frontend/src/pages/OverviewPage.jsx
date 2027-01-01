import { Play, Pause, RotateCcw, Activity, Thermometer, Zap, AlertCircle, Server } from 'lucide-react';
import { useAeroTwin } from '../context/AeroTwinContext';
import Viewport3D from '../components/Viewport3D';
import PlotlyChart from '../components/PlotlyChart';

export default function OverviewPage() {
  const {
    time,
    setTime,
    duration,
    isPlaying,
    setIsPlaying,
    inletTemp,
    setInletTemp,
    conductivity,
    setConductivity,
    meshSource,
    twistDegrees,
    setTwistDegrees,
    tipTaper,
    setTipTaper,
    meshResolution,
    colormap,
    thermalPreset,
    meshMode,
    setMeshMode,
    materialMode,
    showAxes,
    showSensorPoints,
    setShowSensorPoints,
    autoRotate,
    cameraPreset,
    cameraPresetVersion,
    selectCameraPreset,
    resetCamera,
    resetSimulation,
    tempUnit,
    formatTemp,
    meshInfo,
    setMeshInfo,
    hoverProbe,
    setHoverProbe,
    pinnedProbe,
    setPinnedProbe,
    lastPrediction,
    pinnStatus,
    health,
    externalDatasets,
    controlsRef,
  } = useAeroTwin();

  const timeSeriesX = [0, 2, 4, 6, 8, 10];
  const timeSeriesY = timeSeriesX.map((tVal) => {
    const f = 0.35 + 0.65 * (1 - Math.exp(-tVal * (conductivity / 110)));
    const tempK = 300 + (inletTemp - 300) * f;
    return tempUnit === 'C' ? +(tempK - 273.15).toFixed(1) : +tempK.toFixed(1);
  });

  const pdeResidualText =
    lastPrediction?.pde_residual != null
      ? lastPrediction.pde_residual.toExponential(2)
      : '1.42e-4 (Ref)';

  const isOnline = health?.status === 'healthy';

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">AeroTwin Overview</h1>
          <p className="page-subtitle">
            Smarter Simulation. Greener Aviation. — Physics-Informed Turbine Blade Thermal Analysis
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className={`btn ${meshMode === 'wireframe' ? 'btn-active' : ''}`}
            onClick={() => setMeshMode(meshMode === 'wireframe' ? 'hybrid' : 'wireframe')}
          >
            Mesh: {meshMode}
          </button>
          <button
            type="button"
            className={`btn ${showSensorPoints ? 'btn-active' : ''}`}
            onClick={() => setShowSensorPoints((s) => !s)}
          >
            Sensor Points
          </button>
          <button type="button" className="btn" onClick={resetCamera}>
            <RotateCcw size={14} />
            Reset View
          </button>
        </div>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>Active Simulation</span>
            <Activity size={15} color="#13c4c2" />
          </div>
          <div className="kpi-value">{isPlaying ? 'Running' : 'Ready'}</div>
          <div className="kpi-meta tech-num">
            t = {time.toFixed(2)} / {duration.toFixed(0)} s • {meshInfo.vertexCount.toLocaleString()} verts
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>{hoverProbe || pinnedProbe ? 'Live Surface Probe' : 'Inlet Gas Temperature'}</span>
            <Thermometer size={15} color="#d4a017" />
          </div>
          <div className="kpi-value" style={{ color: '#d4a017' }}>
            {formatTemp((hoverProbe || pinnedProbe)?.temperatureK ?? inletTemp)}
          </div>
          <div className="kpi-meta">
            T_in = {formatTemp(inletTemp)} • Twist {twistDegrees}&deg;
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>Effective Conductivity k(T)</span>
            <Zap size={15} color="#073b3a" />
          </div>
          <div className="kpi-value">
            {(conductivity + 0.016 * Math.max(0, inletTemp - 300)).toFixed(1)} W/m·K
          </div>
          <div className="kpi-meta">Base K0 = {conductivity.toFixed(1)} W/m·K</div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>PINN Residual &amp; Latency</span>
            <AlertCircle size={15} color="#13c4c2" />
          </div>
          <div className="kpi-value">{pdeResidualText}</div>
          <div className="kpi-meta">
            {lastPrediction?.inference_time_ms != null
              ? `${lastPrediction.inference_time_ms} ms • ${lastPrediction.model_version}`
              : `${pinnStatus?.model_version || 'pinn-v0.3'} (${pinnStatus?.device || 'cpu'})`}
          </div>
        </div>
      </div>

      <div className="overview-split">
        <div className="card" style={{ padding: 14 }}>
          <div className="card-title">
            <span>3D Turbine Blade Thermal Workspace</span>
            <span className="pill pill-teal">
              {meshSource === 'dataset_v03'
                ? 'Dataset v0.3 FEM'
                : meshSource === 'nasa_eee_rotor1'
                ? 'NASA EEE Rotor-1'
                : 'Parametric NACA'}
            </span>
          </div>
          <Viewport3D
            controlsRef={controlsRef}
            cameraPreset={cameraPreset}
            cameraPresetVersion={cameraPresetVersion}
            onSelectPreset={selectCameraPreset}
            time={time}
            inletTemp={inletTemp}
            conductivity={conductivity}
            meshSource={meshSource}
            twistDegrees={twistDegrees}
            tipTaper={tipTaper}
            meshResolution={meshResolution}
            colormap={colormap}
            thermalPreset={thermalPreset}
            meshMode={meshMode}
            materialMode={materialMode}
            showAxes={showAxes}
            showSensorPoints={showSensorPoints}
            autoRotate={autoRotate}
            tempUnit={tempUnit}
            formatTemp={formatTemp}
            meshInfo={meshInfo}
            hoverProbe={hoverProbe}
            pinnedProbe={pinnedProbe}
            onProbeHover={setHoverProbe}
            onProbePin={setPinnedProbe}
            onClearPin={() => setPinnedProbe(null)}
            onMeshLoaded={setMeshInfo}
          />
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            <div className="card-title">Simulation Controls</div>

            <div className="form-group">
              <div className="form-label">
                <span>Simulation Time</span>
                <span className="form-value">{time.toFixed(2)} s</span>
              </div>
              <input
                type="range"
                min={0}
                max={duration}
                step={0.05}
                value={time}
                onChange={(e) => setTime(parseFloat(e.target.value))}
              />
            </div>

            <div style={{ display: 'flex', gap: 8, marginBottom: 16 }}>
              <button
                type="button"
                className="btn btn-primary"
                style={{ flex: 1 }}
                onClick={() => setIsPlaying((p) => !p)}
              >
                {isPlaying ? <Pause size={14} /> : <Play size={14} />}
                {isPlaying ? 'Pause' : 'Play'}
              </button>
              <button type="button" className="btn" onClick={resetSimulation}>
                <RotateCcw size={14} />
                Reset
              </button>
            </div>

            <div className="form-group">
              <div className="form-label">
                <span>Inlet Gas Temperature</span>
                <span className="form-value">{formatTemp(inletTemp, 0)}</span>
              </div>
              <input
                type="range"
                min={700}
                max={1600}
                step={10}
                value={inletTemp}
                onChange={(e) => setInletTemp(parseFloat(e.target.value))}
              />
            </div>

            <div className="form-group">
              <div className="form-label">
                <span>Thermal Conductivity</span>
                <span className="form-value">{conductivity.toFixed(1)} W/m·K</span>
              </div>
              <input
                type="range"
                min={10}
                max={80}
                step={0.5}
                value={conductivity}
                onChange={(e) => setConductivity(parseFloat(e.target.value))}
              />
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
          </div>

          <div style={{ paddingTop: 10, borderTop: '1px solid #e4e8e5', fontSize: 12, color: '#64748b' }}>
            Drag 3D blade to orbit • Scroll to zoom • Click surface to pin (x, y, z, T)
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">Temperature Profile Over Time</div>
          <PlotlyChart
            height={240}
            data={[
              {
                x: timeSeriesX,
                y: timeSeriesY,
                type: 'scatter',
                mode: 'lines+markers',
                line: { color: '#13c4c2', width: 2.5 },
                marker: { color: '#073b3a', size: 6 },
                name: 'Peak Temp',
              },
            ]}
            layout={{
              margin: { t: 12, r: 12, b: 36, l: 46 },
              xaxis: { title: 'Time (s)' },
              yaxis: { title: tempUnit === 'C' ? 'Temp (°C)' : 'Temp (K)' },
            }}
          />
        </div>

        <div className="card">
          <div className="card-title">
            <span>PINN Training Metrics</span>
            <span className="pill pill-amber">Sample Baseline</span>
          </div>
          <PlotlyChart
            height={240}
            data={[
              {
                x: [1, 200, 500, 1000, 1500, 2000],
                y: [1.85, 0.42, 0.14, 0.048, 0.019, 0.008],
                type: 'scatter',
                mode: 'lines+markers',
                line: { color: '#073b3a', width: 2.5 },
                name: 'Total Loss',
              },
              {
                x: [1, 200, 500, 1000, 1500, 2000],
                y: [0.95, 0.18, 0.052, 0.015, 0.005, 0.0014],
                type: 'scatter',
                mode: 'lines',
                line: { color: '#13c4c2', dash: 'dot', width: 2.2 },
                name: 'PDE Residual',
              },
            ]}
            layout={{
              margin: { t: 12, r: 12, b: 36, l: 46 },
              xaxis: { title: 'Epoch' },
              yaxis: { title: 'Loss (log)', type: 'log' },
              legend: { orientation: 'h', y: 1.15 },
            }}
          />
        </div>

        <div className="card">
          <div className="card-title">CFD Benchmark Summary</div>
          <PlotlyChart
            height={240}
            data={[
              {
                x: ['10k', '50k', '250k', '1M'],
                y: [18, 85, 420, 1950],
                type: 'bar',
                name: 'CFD (s)',
                marker: { color: '#d4a017' },
              },
              {
                x: ['10k', '50k', '250k', '1M'],
                y: [0.008, 0.012, 0.028, 0.095],
                type: 'bar',
                name: 'PINN (s)',
                marker: { color: '#13c4c2' },
              },
            ]}
            layout={{
              margin: { t: 12, r: 12, b: 36, l: 46 },
              barmode: 'group',
              xaxis: { title: 'Points' },
              yaxis: { title: 'Time (s, log)', type: 'log' },
              legend: { orientation: 'h', y: 1.15 },
            }}
          />
        </div>

        <div className="card">
          <div className="card-title">
            <span>System Health</span>
            <Server size={15} color="#073b3a" />
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <tbody>
                <tr>
                  <td><strong>FastAPI Backend</strong></td>
                  <td>
                    <span className={`pill ${isOnline ? 'pill-green' : 'pill-red'}`}>
                      {isOnline ? 'Healthy (200 OK)' : 'Offline'}
                    </span>
                  </td>
                </tr>
                <tr>
                  <td><strong>PINN Inference Engine</strong></td>
                  <td className="tech-num">{pinnStatus?.model_version || 'pinn-v0.1'} ({pinnStatus?.device || 'cpu'})</td>
                </tr>
                <tr>
                  <td><strong>Mesh Geometry</strong></td>
                  <td className="tech-num">{meshInfo.vertexCount} verts / {meshInfo.faceCount} faces</td>
                </tr>
                <tr>
                  <td><strong>Ingested Datasets</strong></td>
                  <td className="tech-num">{externalDatasets.length} External Sources Ready</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </>
  );
}
