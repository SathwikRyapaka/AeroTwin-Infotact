import { Play, Pause, RotateCcw } from 'lucide-react';
import { useAeroTwin } from '../context/AeroTwinContext';
import Viewport3D, { CAMERA_PRESETS } from '../components/Viewport3D';
import { THERMAL_PRESETS } from '../utils/thermalPresets';

export default function DigitalTwinPage() {
  const {
    time,
    setTime,
    duration,
    isPlaying,
    setIsPlaying,
    inletTemp,
    conductivity,
    meshSource,
    setMeshSource,
    twistDegrees,
    tipTaper,
    meshResolution,
    colormap,
    setColormap,
    thermalPreset,
    setThermalPreset,
    meshMode,
    setMeshMode,
    materialMode,
    setMaterialMode,
    showAxes,
    setShowAxes,
    showSensorPoints,
    setShowSensorPoints,
    autoRotate,
    setAutoRotate,
    cameraPreset,
    cameraPresetVersion,
    selectCameraPreset,
    resetCamera,
    tempUnit,
    formatTemp,
    meshInfo,
    setMeshInfo,
    hoverProbe,
    setHoverProbe,
    pinnedProbe,
    setPinnedProbe,
    controlsRef,
  } = useAeroTwin();

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">3D Digital Twin Viewer</h1>
          <p className="page-subtitle">
            Inspect the turbine blade thermal field, mesh topology, and spatial coordinates
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setIsPlaying((p) => !p)}
          >
            {isPlaying ? <Pause size={14} /> : <Play size={14} />}
            {isPlaying ? 'Pause' : 'Play 10s Cycle'}
          </button>
          <button type="button" className="btn" onClick={resetCamera}>
            <RotateCcw size={14} />
            Reset Camera
          </button>
        </div>
      </div>

      {meshInfo.error && (
        <div className="alert alert-info">
          <span>
            Backend mesh fallback active ({meshInfo.error}) — rendering local procedural NACA geometry.
          </span>
        </div>
      )}

      <div className="twin-split">
        <div className="card">
          <div className="card-title">Visualization Controls</div>

          <div className="form-group">
            <div className="form-label">
              <span>Simulation Time (t)</span>
              <span className="form-value">{time.toFixed(2)} s / {duration.toFixed(1)} s</span>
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

          <div className="form-group">
            <div className="form-label"><span>Geometry Source</span></div>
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
            <div className="form-label"><span>Thermal Field Preset</span></div>
            <select
              className="select"
              value={thermalPreset}
              onChange={(e) => setThermalPreset(e.target.value)}
            >
              {THERMAL_PRESETS.map((p) => (
                <option key={p.id} value={p.id}>{p.label}</option>
              ))}
            </select>
          </div>

          <div className="form-group">
            <div className="form-label"><span>Mesh Display Mode</span></div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 6 }}>
              {['solid', 'wireframe', 'hybrid'].map((mode) => (
                <button
                  key={mode}
                  type="button"
                  className={`btn btn-sm ${meshMode === mode ? 'btn-active' : ''}`}
                  onClick={() => setMeshMode(mode)}
                >
                  {mode}
                </button>
              ))}
            </div>
          </div>

          <div className="form-group">
            <div className="form-label"><span>Material Shader</span></div>
            <select
              className="select"
              value={materialMode}
              onChange={(e) => setMaterialMode(e.target.value)}
            >
              <option value="shader">Custom GLSL Thermal Shader</option>
              <option value="pbr">Standard PBR Vertex Colors</option>
            </select>
          </div>

          <div className="form-group">
            <div className="form-label"><span>Camera Angles</span></div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              {Object.entries(CAMERA_PRESETS).map(([key, preset]) => (
                <button
                  key={key}
                  type="button"
                  className={`btn btn-sm ${cameraPreset === key ? 'btn-active' : ''}`}
                  onClick={() => selectCameraPreset(key)}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          </div>

          <label className="toggle-row">
            <span>Show 3D Axes Helper</span>
            <input
              type="checkbox"
              checked={showAxes}
              onChange={(e) => setShowAxes(e.target.checked)}
            />
          </label>
          <label className="toggle-row">
            <span>Show Sensor / Collocation Points</span>
            <input
              type="checkbox"
              checked={showSensorPoints}
              onChange={(e) => setShowSensorPoints(e.target.checked)}
            />
          </label>
          <label className="toggle-row">
            <span>Auto-Rotate Blade</span>
            <input
              type="checkbox"
              checked={autoRotate}
              onChange={(e) => setAutoRotate(e.target.checked)}
            />
          </label>
        </div>

        <Viewport3D
          tall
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
    </>
  );
}
