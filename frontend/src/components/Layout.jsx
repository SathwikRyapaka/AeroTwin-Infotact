import { useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  Flame,
  LayoutDashboard,
  Box,
  Sliders,
  Cpu,
  Database,
  GitCompare,
  BarChart3,
  FileText,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
  Bell,
  Menu,
  ChevronRight,
} from 'lucide-react';
import { useAeroTwin } from '../context/AeroTwinContext';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/digital-twin', label: '3D Digital Twin', icon: Box },
  { to: '/simulation-studio', label: 'Simulation Studio', icon: Sliders },
  { to: '/pinn-solver', label: 'PINN Solver', icon: Cpu },
  { to: '/data-management', label: 'Data Management', icon: Database },
  { to: '/cfd-benchmarking', label: 'CFD Benchmarking', icon: GitCompare },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/reports', label: 'Reports', icon: FileText },
  { to: '/settings', label: 'Settings', icon: Settings },
];

export default function Layout({ children }) {
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [notifOpen, setNotifOpen] = useState(false);
  const location = useLocation();

  const {
    projectName,
    setProjectName,
    dateRange,
    setDateRange,
    health,
    externalDatasets,
    profileName,
  } = useAeroTwin();

  const activeNav = NAV_ITEMS.find((n) => n.to === location.pathname) || NAV_ITEMS[0];
  const isOnline = health?.status === 'healthy';

  return (
    <div className="app-layout">
      <aside className={`app-sidebar ${collapsed ? 'collapsed' : ''} ${mobileOpen ? 'mobile-open' : ''}`}>
        <div className="sidebar-brand">
          <div className="brand-lockup">
            <div className="brand-badge">
              <Flame size={18} />
            </div>
            <div className="brand-text">
              <div className="brand-name">AeroTwin</div>
              <div className="brand-tag">Digital Twin Platform</div>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setCollapsed((c) => !c)}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label="Toggle sidebar"
          >
            {collapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
          </button>
        </div>

        <nav className="sidebar-nav" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                className={({ isActive }) => `nav-item ${isActive ? 'active' : ''}`}
                onClick={() => setMobileOpen(false)}
                title={item.label}
              >
                <Icon size={17} style={{ flexShrink: 0 }} />
                <span className="nav-label">{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        {!collapsed && (
          <div className="sidebar-footer">
            <div className="sidebar-tagline">Smarter Simulation. Greener Aviation.</div>
            <div>v{health?.version || '0.1.0'} • PyTorch + Three.js</div>
          </div>
        )}
      </aside>

      <div className="main-column">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-nav-btn"
              onClick={() => setMobileOpen((o) => !o)}
              aria-label="Open mobile menu"
            >
              <Menu size={16} />
            </button>

            <div className="breadcrumb" aria-label="Breadcrumb">
              <span>AeroTwin</span>
              <ChevronRight size={14} />
              <span className="breadcrumb-current">{activeNav.label}</span>
            </div>
          </div>

          <div className="topbar-right">
            <select
              className="topbar-select"
              aria-label="Current project"
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
            >
              <option value="Inconel 718 HPT Blade (v0.2)">Inconel 718 HPT Blade (v0.2)</option>
              <option value="NASA EEE Rotor-1 Stage 1">NASA EEE Rotor-1 Stage 1</option>
              <option value="SISSA 2D Heat Benchmark">SISSA 2D Heat Benchmark</option>
            </select>

            <select
              className="topbar-select"
              aria-label="Date range"
              value={dateRange}
              onChange={(e) => setDateRange(e.target.value)}
            >
              <option value="Dec 10 – Dec 21, 2026">Dec 10 – Dec 21, 2026</option>
              <option value="Week 2 Sprint">Week 2 Sprint</option>
              <option value="Week 1 Foundation">Week 1 Foundation</option>
            </select>

            <div style={{ position: 'relative' }}>
              <button
                type="button"
                className="icon-btn"
                aria-label="Notifications"
                onClick={() => setNotifOpen((o) => !o)}
              >
                <Bell size={15} />
                <span className="notif-dot" />
              </button>

              {notifOpen && (
                <div className="popover-menu">
                  <div style={{ fontWeight: 600, fontSize: 13, color: '#142d55', marginBottom: 8 }}>
                    System Notifications
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8, fontSize: 12 }}>
                    <div style={{ padding: 8, background: '#f5f8fc', borderRadius: 6 }}>
                      <strong>Backend API:</strong> {isOnline ? 'Connected (FastAPI /health 200)' : 'Offline'}
                    </div>
                    <div style={{ padding: 8, background: '#f5f8fc', borderRadius: 6 }}>
                      <strong>External Datasets:</strong> {externalDatasets.length} datasets ingested locally
                    </div>
                    <div style={{ padding: 8, background: '#f5f8fc', borderRadius: 6 }}>
                      <strong>Release Tag:</strong> v0.1-foundation merged to main
                    </div>
                  </div>
                </div>
              )}
            </div>

            <span className={`status-badge ${isOnline ? 'status-online' : 'status-offline'}`}>
              <span className="status-dot" />
              {isOnline ? 'API Connected' : 'API Offline'}
            </span>

            <div className="user-chip" title={profileName}>
              <div className="user-avatar">{profileName.slice(0, 2).toUpperCase()}</div>
              <span>{profileName}</span>
            </div>
          </div>
        </header>

        <main className="page-scroll">{children}</main>
      </div>
    </div>
  );
}
