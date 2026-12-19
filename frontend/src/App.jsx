import { useState, useEffect, useRef, useCallback } from 'react';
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
  const [twistDegrees, setTwistDegrees] = useState(38);
  const [tipTaper, setTipTaper] = useState(0.32);
  const [colormap, setColormap] = useState('inferno');
  const [meshMode, setMeshMode] = useState('hybrid');
  const [materialMode, setMaterialMode] = useState('shader');
  const [showAxes, setShowAxes] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);
  const [cameraPreset, setCameraPreset] = useState('iso');
  const [cameraPresetVersion, setCameraPresetVersion] = useState(0);
  const [meshInfo, setMeshInfo] = useState({
    source: 'procedural',
    vertexCount: 0,
    faceCount: 0,
  });
  const [hoverProbe, setHoverProbe] = useState(null);
  const [pinnedProbe, setPinnedProbe] = useState(null);

  const controlsRef = useRef(null);

  const handleMeshLoaded = useCallback((info) => {
    setMeshInfo(info);
  }, []);

  useEffect(() => {
    if (!isPlaying) return undefined;
    const interval = setInterval(() => {
      setTime((prev) => (prev >= 10 ? 0 : +(prev + 0.05).toFixed(2)));
    }, 50);
    return () => clearInterval(interval);
  }, [isPlaying]);

  const handleSelectPreset = (presetKey) => {
    setCameraPreset(presetKey);
    setCameraPresetVersion((v) => v + 1);
  };

  const handleResetCamera = () => {
    setCameraPreset('iso');
    setCameraPresetVersion((v) => v + 1);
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
          twistDegrees={twistDegrees}
          onTwistDegreesChange={setTwistDegrees}
          tipTaper={tipTaper}
          onTipTaperChange={setTipTaper}
          colormap={colormap}
          onColormapChange={setColormap}
          meshMode={meshMode}
          onMeshModeChange={setMeshMode}
          materialMode={materialMode}
          onMaterialModeChange={setMaterialMode}
          showAxes={showAxes}
          onToggleAxes={setShowAxes}
          autoRotate={autoRotate}
          onToggleAutoRotate={setAutoRotate}
        />
        {activeView === 'viewport' ? (
          <Viewport3D
            controlsRef={controlsRef}
            cameraPreset={cameraPreset}
            cameraPresetVersion={cameraPresetVersion}
            onSelectPreset={handleSelectPreset}
            time={time}
            inletTemp={inletTemp}
            conductivity={conductivity}
            twistDegrees={twistDegrees}
            tipTaper={tipTaper}
            colormap={colormap}
            meshMode={meshMode}
            materialMode={materialMode}
            showAxes={showAxes}
            autoRotate={autoRotate}
            isPlaying={isPlaying}
            meshInfo={meshInfo}
            hoverProbe={hoverProbe}
            pinnedProbe={pinnedProbe}
            onProbeHover={setHoverProbe}
            onProbePin={setPinnedProbe}
            onClearPin={() => setPinnedProbe(null)}
            onMeshLoaded={handleMeshLoaded}
          />
        ) : (
          <AnalyticsPanel />
        )}
      </div>
    </div>
  );
}
