import { useState } from 'react';
import { Flame, Box, BarChart3, RotateCcw, Sparkles, Menu, X } from 'lucide-react';

export default function Header({
  activeView,
  onViewChange,
  onResetCamera,
  isScrolled = false,
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleNav = (view) => {
    onViewChange(view);
    setMobileOpen(false);
  };

  return (
    <header className={`app-header ${isScrolled ? 'header-scrolled' : ''}`}>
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

      <button
        type="button"
        className="btn btn-sm mobile-menu-btn"
        aria-label="Toggle navigation menu"
        onClick={() => setMobileOpen((o) => !o)}
      >
        {mobileOpen ? <X size={16} /> : <Menu size={16} />}
      </button>

      <div className={`header-actions ${mobileOpen ? 'header-actions-open' : ''}`}>
        <span className="status-pill">
          <span className="status-dot" />
          PINN Solver Ready
        </span>

        <button
          type="button"
          className={`btn ${activeView === 'showcase' ? 'btn-active' : ''}`}
          onClick={() => handleNav('showcase')}
        >
          <Sparkles size={14} />
          Windrose Showcase
        </button>

        <button
          type="button"
          className={`btn ${activeView === 'viewport' ? 'btn-active' : ''}`}
          onClick={() => handleNav('viewport')}
        >
          <Box size={14} />
          3D Studio
        </button>

        <button
          type="button"
          className={`btn ${activeView === 'analytics' ? 'btn-active' : ''}`}
          onClick={() => handleNav('analytics')}
        >
          <BarChart3 size={14} />
          CFD Benchmarks
        </button>

        {activeView === 'viewport' && (
          <button
            type="button"
            className="btn"
            onClick={() => {
              onResetCamera();
              setMobileOpen(false);
            }}
          >
            <RotateCcw size={14} />
            Reset Camera
          </button>
        )}
      </div>
    </header>
  );
}
