import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AeroTwinProvider } from './context/AeroTwinContext';
import Layout from './components/Layout';
import OverviewPage from './pages/OverviewPage';
import DigitalTwinPage from './pages/DigitalTwinPage';
import SimulationStudioPage from './pages/SimulationStudioPage';
import PinnSolverPage from './pages/PinnSolverPage';
import DataManagementPage from './pages/DataManagementPage';
import CfdBenchmarkingPage from './pages/CfdBenchmarkingPage';
import AnalyticsPage from './pages/AnalyticsPage';
import ReportsPage from './pages/ReportsPage';
import SettingsPage from './pages/SettingsPage';

export default function App() {
  return (
    <AeroTwinProvider>
      <BrowserRouter>
        <Layout>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/digital-twin" element={<DigitalTwinPage />} />
            <Route path="/simulation-studio" element={<SimulationStudioPage />} />
            <Route path="/pinn-solver" element={<PinnSolverPage />} />
            <Route path="/data-management" element={<DataManagementPage />} />
            <Route path="/cfd-benchmarking" element={<CfdBenchmarkingPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Layout>
      </BrowserRouter>
    </AeroTwinProvider>
  );
}
