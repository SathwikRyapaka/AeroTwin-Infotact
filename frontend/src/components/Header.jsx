import { Flame, Box, BarChart3, RotateCcw } from 'lucide-react';

export default function Header({ activeView, onViewChange, onResetCamera }) {
  return (
    <header className="app-header">
      <div className="header-brand">
        <div className="brand-icon">
          <Flame size={20} />
        </div>
        <div>
          <div className="brand-title">AeroTwin Digital Twin</div>
          <div className="brand-subtitle">
            Physics-Informed Neural Network (PINN) • Turbine Blade Thermal Stress
          </div>
        </div>
      </div>

      <div className="header-actions">
        <span className="status-pill">
          <span className="status-dot" />
          PINN Solver Ready
        </span>

        <button
          type="button"
          className={`btn ${activeView === 'viewport' ? 'btn-active' : ''}`}
          onClick={() => onViewChange('viewport')}
        >
          <Box size={14} />
          3D Viewport
        </button>

        <button
          type="button"
          className={`btn ${activeView === 'analytics' ? 'btn-active' : ''}`}
          onClick={() => onViewChange('analytics')}
        >
          <BarChart3 size={14} />
          CFD Benchmarks
        </button>

        {activeView === 'viewport' && (
          <button type="button" className="btn" onClick={onResetCamera}>
            <RotateCcw size={14} />
            Reset Camera
          </button>
        )}
      </div>
    </header>
  );
}
