import { useState, useEffect, useRef } from 'react';
import Header from './components/Header';
import SidebarControls from './components/SidebarControls';
import Viewport3D from './components/Viewport3D';
import AnalyticsPanel from './components/AnalyticsPanel';

export default function App() {
  const [activeView, setActiveView] = useState('viewport');
  const [time, setTime] = useState(3.5);
  const [isPlaying, setIsPlaying] = useState(false);
  const [inletTemp, setInletTemp] = useState(1250);
  const [conductivity, setConductivity] = useState(28.5);
  const [colormap, setColormap] = useState('inferno');
  const [showWireframe, setShowWireframe] = useState(false);
  const [autoRotate, setAutoRotate] = useState(false);

  const controlsRef = useRef(null);

  useEffect(() => {
    if (!isPlaying) return undefined;
    const interval = setInterval(() => {
      setTime((prev) => (prev >= 10 ? 0 : +(prev + 0.05).toFixed(2)));
    }, 50);
    return () => clearInterval(interval);
  }, [isPlaying]);

  const handleResetCamera = () => {
    if (controlsRef.current) {
      controlsRef.current.reset();
    }
  };

  return (
    <div className="app-shell">
      <Header
        activeView={activeView}
        onViewChange={setActiveView}
        onResetCamera={handleResetCamera}
      />
      <div className="app-body">
        <SidebarControls
          time={time}
          onTimeChange={setTime}
          isPlaying={isPlaying}
          onTogglePlay={() => setIsPlaying((p) => !p)}
          inletTemp={inletTemp}
          onInletTempChange={setInletTemp}
          conductivity={conductivity}
          onConductivityChange={setConductivity}
          colormap={colormap}
          onColormapChange={setColormap}
          showWireframe={showWireframe}
          onToggleWireframe={setShowWireframe}
          autoRotate={autoRotate}
          onToggleAutoRotate={setAutoRotate}
        />
        {activeView === 'viewport' ? (
          <Viewport3D
            controlsRef={controlsRef}
            time={time}
            inletTemp={inletTemp}
            conductivity={conductivity}
            colormap={colormap}
            showWireframe={showWireframe}
            autoRotate={autoRotate}
          />
        ) : (
          <AnalyticsPanel />
        )}
      </div>
    </div>
  );
}
