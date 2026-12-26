import { Play, Pause, Sliders, Eye, Activity } from 'lucide-react';
import { THERMAL_PRESETS } from '../utils/thermalPresets';

export default function SidebarControls({
  time,
  onTimeChange,
  isPlaying,
  onTogglePlay,
  inletTemp,
  onInletTempChange,
  conductivity,
  onConductivityChange,
  meshSource,
  onMeshSourceChange,
  twistDegrees,
  onTwistDegreesChange,
  tipTaper,
  onTipTaperChange,
  colormap,
  onColormapChange,
  thermalPreset,
  onThermalPresetChange,
  meshMode,
  onMeshModeChange,
  materialMode,
  onMaterialModeChange,
  showAxes,
  onToggleAxes,
  autoRotate,
  onToggleAutoRotate,
}) {
  const maxPredictedTemp = Math.round(
    inletTemp - 45 + Math.min(1, time / 10) * 85
  );

  const sliderStyle = (val, min, max) => ({
    '--slider-pct': `${Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100))}%`,
  });

  return (
    <aside className="sidebar">
      <section className="control-section">
        <div className="section-title">
          <Sliders size={13} />
          Time-Series Playback
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Simulation Time (t)</span>
            <span className="control-value">{time.toFixed(2)} s / 10.00 s</span>
          </div>
          <input
            type="range"
            min={0}
            max={10}
            step={0.05}
            value={time}
            style={sliderStyle(time, 0, 10)}
            onChange={(e) => onTimeChange(parseFloat(e.target.value))}
          />
        </div>

        <button type="button" className="btn btn-primary" onClick={onTogglePlay}>
          {isPlaying ? <Pause size={14} /> : <Play size={14} />}
          {isPlaying ? 'Pause Propagation' : 'Play 10s Heat Propagation'}
        </button>
      </section>

      <section className="control-section">
        <div className="section-title">
          <Activity size={13} />
          PDE &amp; Material Parameters
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Inlet Gas Temp (T_in)</span>
            <span className="control-value">{inletTemp} K</span>
          </div>
          <input
            type="range"
            min={700}
            max={1600}
            step={10}
            value={inletTemp}
            style={sliderStyle(inletTemp, 700, 1600)}
            onChange={(e) => onInletTempChange(parseFloat(e.target.value))}
          />
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Thermal Conductivity (k)</span>
            <span className="control-value">{conductivity.toFixed(1)} W/m·K</span>
          </div>
          <input
            type="range"
            min={10}
            max={80}
            step={0.5}
            value={conductivity}
            style={sliderStyle(conductivity, 10, 80)}
            onChange={(e) => onConductivityChange(parseFloat(e.target.value))}
          />
        </div>
      </section>

      <section className="control-section">
        <div className="section-title">
          <Eye size={13} />
          Parametric Blade &amp; Heatmap
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Blade Geometry Source</span>
          </div>
          <select
            value={meshSource}
            onChange={(e) => onMeshSourceChange(e.target.value)}
          >
            <option value="dataset_v03">Dataset v0.3 FEM Blade (10,932 verts)</option>
            <option value="parametric">Parametric NACA Blade</option>
            <option value="nasa_eee_rotor1">NASA EEE HPT Rotor-1 (Real Grid)</option>
          </select>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Spanwise Twist Angle</span>
            <span className="control-value">{twistDegrees}&deg;</span>
          </div>
          <input
            type="range"
            min={0}
            max={75}
            step={1}
            value={twistDegrees}
            style={sliderStyle(twistDegrees, 0, 75)}
            onChange={(e) => onTwistDegreesChange(parseFloat(e.target.value))}
          />
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Tip Taper Ratio</span>
            <span className="control-value">{Math.round(tipTaper * 100)}%</span>
          </div>
          <input
            type="range"
            min={0}
            max={0.6}
            step={0.02}
            value={tipTaper}
            style={sliderStyle(tipTaper, 0, 0.6)}
            onChange={(e) => onTipTaperChange(parseFloat(e.target.value))}
          />
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Thermal Colormap</span>
          </div>
          <select value={colormap} onChange={(e) => onColormapChange(e.target.value)}>
            <option value="inferno">Inferno (High Contrast)</option>
            <option value="viridis">Viridis (Perceptual)</option>
            <option value="coolwarm">Coolwarm (Diverging)</option>
            <option value="thermal">Thermal (Blue → Red → Yellow)</option>
          </select>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Mock Thermal Gradient</span>
          </div>
          <select
            value={thermalPreset}
            onChange={(e) => onThermalPresetChange(e.target.value)}
          >
            {THERMAL_PRESETS.map((preset) => (
              <option key={preset.id} value={preset.id}>
                {preset.label}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Mesh Display Mode</span>
          </div>
          <div className="segmented-control">
            {[
              { id: 'solid', label: 'Solid' },
              { id: 'wireframe', label: 'Wireframe' },
              { id: 'hybrid', label: 'Solid + Wire' },
            ].map((mode) => (
              <button
                key={mode.id}
                type="button"
                className={`btn btn-sm ${meshMode === mode.id ? 'btn-active' : ''}`}
                onClick={() => onMeshModeChange(mode.id)}
              >
                {mode.label}
              </button>
            ))}
          </div>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Material Shader</span>
          </div>
          <select
            value={materialMode}
            onChange={(e) => onMaterialModeChange(e.target.value)}
          >
            <option value="shader">Custom Thermal GLSL Shader</option>
            <option value="pbr">Standard PBR Vertex Colors</option>
          </select>
        </div>

        <label className="toggle-row">
          <span>Show 3D Axes Helper</span>
          <input
            type="checkbox"
            checked={showAxes}
            onChange={(e) => onToggleAxes(e.target.checked)}
          />
        </label>

        <label className="toggle-row">
          <span>Auto-Rotate Blade</span>
          <input
            type="checkbox"
            checked={autoRotate}
            onChange={(e) => onToggleAutoRotate(e.target.checked)}
          />
        </label>
      </section>

      <section className="control-section">
        <div className="section-title">PINN Telemetry (Preview)</div>
        <div className="metrics-grid">
          <div className="metric-card">
            <div className="metric-label">Peak Temp</div>
            <div className="metric-value">{maxPredictedTemp} K</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">PDE Residual</div>
            <div className="metric-value">1.4e-4</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">PINN Inference</div>
            <div className="metric-value">12 ms</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Collocation Pts</div>
            <div className="metric-value">50,000</div>
          </div>
        </div>
      </section>
    </aside>
  );
}
