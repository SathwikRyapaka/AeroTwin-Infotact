import { Save } from 'lucide-react';
import { useState } from 'react';
import { useAeroTwin } from '../context/AeroTwinContext';

export default function SettingsPage() {
  const {
    profileName,
    setProfileName,
    profileRole,
    setProfileRole,
    tempUnit,
    setTempUnit,
    inletTemp,
    setInletTemp,
    conductivity,
    setConductivity,
    pinnStatus,
  } = useAeroTwin();

  const [savedMsg, setSavedMsg] = useState(false);

  const handleSave = (e) => {
    e.preventDefault();
    setSavedMsg(true);
    setTimeout(() => setSavedMsg(false), 2500);
  };

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Settings &amp; Preferences</h1>
          <p className="page-subtitle">
            Manage engineer profile, temperature units, simulation defaults, and model config
          </p>
        </div>
      </div>

      {savedMsg && (
        <div className="alert alert-success">
          <span>Preferences updated across the AeroTwin workspace.</span>
        </div>
      )}

      <form onSubmit={handleSave} className="grid-2">
        <div className="card">
          <div className="card-title">User Profile &amp; Display Preferences</div>

          <div className="form-group">
            <label className="form-label"><span>Engineer Name</span></label>
            <input
              className="input"
              value={profileName}
              onChange={(e) => setProfileName(e.target.value)}
            />
          </div>

          <div className="form-group">
            <label className="form-label"><span>Role</span></label>
            <input
              className="input"
              value={profileRole}
              onChange={(e) => setProfileRole(e.target.value)}
            />
          </div>

          <div className="form-group">
            <label className="form-label"><span>Temperature Display Unit</span></label>
            <select
              className="select"
              value={tempUnit}
              onChange={(e) => setTempUnit(e.target.value)}
            >
              <option value="K">Kelvin (K) — SI Standard</option>
              <option value="C">Celsius (°C)</option>
            </select>
          </div>

          <div className="form-group">
            <label className="form-label"><span>Application Theme</span></label>
            <select className="select" value="light" disabled>
              <option value="light">Professional Scientific Light Theme (Default)</option>
            </select>
          </div>

          <button type="submit" className="btn btn-primary">
            <Save size={14} />
            Save Preferences
          </button>
        </div>

        <div className="card">
          <div className="card-title">Simulation Defaults &amp; Backend Model Config</div>

          <div className="form-group">
            <label className="form-label"><span>Default Inlet Temp (K)</span></label>
            <input
              type="number"
              className="input"
              value={inletTemp}
              onChange={(e) => setInletTemp(parseFloat(e.target.value) || 1250)}
            />
          </div>

          <div className="form-group">
            <label className="form-label"><span>Default Conductivity k (W/m·K)</span></label>
            <input
              type="number"
              step="0.5"
              className="input"
              value={conductivity}
              onChange={(e) => setConductivity(parseFloat(e.target.value) || 28.5)}
            />
          </div>

          <div className="table-wrap" style={{ marginTop: 12 }}>
            <table className="data-table">
              <tbody>
                <tr><td><strong>Backend Model</strong></td><td>{pinnStatus?.model_version || 'pinn-v0.1'}</td></tr>
                <tr><td><strong>Learning Rate</strong></td><td>{pinnStatus?.hyperparameters?.lr ?? 0.001}</td></tr>
                <tr><td><strong>Activation</strong></td><td>{pinnStatus?.hyperparameters?.activation ?? 'tanh'}</td></tr>
                <tr><td><strong>Hidden Layers</strong></td><td>{pinnStatus?.hyperparameters?.num_hidden_layers ?? 4} × {pinnStatus?.hyperparameters?.hidden_dim ?? 64}</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </form>
    </>
  );
}
