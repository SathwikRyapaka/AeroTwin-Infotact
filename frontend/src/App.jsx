import { useState, useEffect, useRef, useCallback } from 'react';
import Preloader from './components/Preloader';
import Header from './components/Header';
import SidebarControls from './components/SidebarControls';
import Viewport3D from './components/Viewport3D';
import ScrollShowcase from './components/ScrollShowcase';
import AnalyticsPanel from './components/AnalyticsPanel';

export default function App() {
  const [showPreloader, setShowPreloader] = useState(true);
  const [activeView, setActiveView] = useState('showcase');
  const [time, setTime] = useState(3.5);
  const [isPlaying, setIsPlaying] = useState(false);
  const [inletTemp, setInletTemp] = useState(1250);
  const [conductivity, setConductivity] = useState(28.5);
  const [twistDegrees, setTwistDegrees] = useState(38);
  const [tipTaper, setTipTaper] = useState(0.32);
  const [colormap, setColormap] = useState('inferno');
  const [thermalPreset, setThermalPreset] = useState('parametric');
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
  const [isHeaderScrolled, setIsHeaderScrolled] = useState(false);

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
      {showPreloader && <Preloader onComplete={() => setShowPreloader(false)} />}

      <Header
        activeView={activeView}
        onViewChange={setActiveView}
        onResetCamera={handleResetCamera}
        isScrolled={isHeaderScrolled}
      />

      <div className="app-body">
        {activeView === 'showcase' ? (
          <ScrollShowcase
            controlsRef={controlsRef}
            inletTemp={inletTemp}
            conductivity={conductivity}
            twistDegrees={twistDegrees}
            tipTaper={tipTaper}
            colormap={colormap}
            meshInfo={meshInfo}
            hoverProbe={hoverProbe}
            pinnedProbe={pinnedProbe}
            onProbeHover={setHoverProbe}
            onProbePin={setPinnedProbe}
            onClearPin={() => setPinnedProbe(null)}
            onMeshLoaded={handleMeshLoaded}
            onEnterStudio={() => setActiveView('viewport')}
            onOpenBenchmarks={() => setActiveView('analytics')}
            onScrollStateChange={setIsHeaderScrolled}
          />
        ) : (
          <>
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
              thermalPreset={thermalPreset}
              onThermalPresetChange={setThermalPreset}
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
                thermalPreset={thermalPreset}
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
          </>
        )}
      </div>
    </div>
  );
}
