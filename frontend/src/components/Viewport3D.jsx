import { useEffect, useRef, useState } from 'react';
import { Canvas, useThree, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid } from '@react-three/drei';
import * as THREE from 'three';
import TurbineBladeMesh from './TurbineBladeMesh';
import ColorScaleLegend from './ColorScaleLegend';

export const CAMERA_PRESETS = {
  iso: { label: 'Isometric', position: [4.2, 2.4, 4.8] },
  leading_edge: { label: 'Leading Edge', position: [-4.8, 0.2, 1.4] },
  trailing_edge: { label: 'Trailing Edge', position: [4.8, 0.2, -1.4] },
  top_span: { label: 'Top Span', position: [0, 6.2, 0.4] },
  root_section: { label: 'Root Section', position: [0, -5.2, 1.2] },
};

function CameraController({ presetKey, presetVersion, controlsRef }) {
  const { camera } = useThree();
  const targetPos = useRef(new THREE.Vector3(...CAMERA_PRESETS.iso.position));
  const isAnimating = useRef(false);

  useEffect(() => {
    const preset = CAMERA_PRESETS[presetKey] || CAMERA_PRESETS.iso;
    targetPos.current.set(...preset.position);
    isAnimating.current = true;
  }, [presetKey, presetVersion]);

  useFrame((_, delta) => {
    if (!isAnimating.current) return;
    const step = 1 - Math.exp(-delta * 6.5);
    camera.position.lerp(targetPos.current, step);
    if (controlsRef.current) {
      controlsRef.current.target.lerp(new THREE.Vector3(0, 0, 0), step);
      controlsRef.current.update();
    }
    if (camera.position.distanceTo(targetPos.current) < 0.02) {
      camera.position.copy(targetPos.current);
      isAnimating.current = false;
    }
  });

  return null;
}

export default function Viewport3D({
  controlsRef,
  cameraPreset,
  cameraPresetVersion,
  onSelectPreset,
  time,
  inletTemp,
  conductivity,
  meshSource = 'parametric',
  twistDegrees,
  tipTaper,
  meshResolution = 'medium',
  colormap,
  thermalPreset = 'parametric',
  meshMode,
  materialMode,
  showAxes,
  showSensorPoints = false,
  autoRotate,
  tempUnit = 'K',
  formatTemp,
  meshInfo,
  hoverProbe,
  pinnedProbe,
  onProbeHover,
  onProbePin,
  onClearPin,
  onMeshLoaded,
  tall = false,
}) {
  const minTemp = Math.round(inletTemp * 0.45);
  const maxTemp = Math.round(inletTemp + 40);
  const [livePredictState, setLivePredictState] = useState({ loading: false, error: null });
  const viewportRef = useRef(null);

  const handleExportSnapshot = () => {
    const canvas = viewportRef.current?.querySelector('canvas');
    if (!canvas) return;
    const link = document.createElement('a');
    link.download = `aerotwin-blade-t${time.toFixed(2)}s.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  return (
    <div ref={viewportRef} className={`viewport-box ${tall ? 'viewport-box-tall' : ''}`}>
      <div className="viewport-canvas-stage">
        <Canvas
          camera={{ position: CAMERA_PRESETS.iso.position, fov: 42 }}
          gl={{ preserveDrawingBuffer: true }}
          shadows
        >
        <color attach="background" args={['#073b3a']} />
        <ambientLight intensity={0.78} color="#f6f5f0" />
        <directionalLight position={[6, 8, 5]} intensity={1.45} color="#ffffff" castShadow />
        <directionalLight position={[-5, -4, -3]} intensity={0.55} color="#13c4c2" />

        <CameraController
          presetKey={cameraPreset}
          presetVersion={cameraPresetVersion}
          controlsRef={controlsRef}
        />

        {showAxes && <axesHelper args={[2.5]} />}

        <TurbineBladeMesh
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
          autoRotate={autoRotate}
          showSensorPoints={showSensorPoints}
          hoverProbe={hoverProbe}
          pinnedProbe={pinnedProbe}
          onProbeHover={onProbeHover}
          onProbePin={onProbePin}
          onMeshLoaded={onMeshLoaded}
          onLivePredictState={setLivePredictState}
        />

        <Grid
          position={[0, -2.35, 0]}
          args={[14, 14]}
          cellSize={0.5}
          cellThickness={0.6}
          cellColor="#0c5452"
          sectionSize={2}
          sectionThickness={1}
          sectionColor="#13c4c2"
          fadeDistance={16}
        />

        <OrbitControls
          ref={controlsRef}
          enableDamping
          dampingFactor={0.08}
          rotateSpeed={0.85}
          zoomSpeed={0.9}
          panSpeed={0.85}
          minDistance={2.2}
          maxDistance={12}
        />
        </Canvas>
      </div>

      <div className="viewport-top-bar">
        <div className="viewport-overlay overlay-top-left">
          <div style={{ fontWeight: 700, color: '#000000', marginBottom: 2 }}>
            3D Turbine Blade Thermal Field
          </div>
          <div style={{ color: '#64748b' }}>
            t = {time.toFixed(2)}s • k = {conductivity.toFixed(1)} W/m·K •{' '}
            {meshInfo.loading
              ? 'Loading mesh...'
              : meshInfo.source === 'api'
              ? `API Mesh (${meshInfo.vertexCount} verts)`
              : `Procedural Fallback (${meshInfo.vertexCount} verts)`}
          </div>
          {livePredictState.loading && (
            <div style={{ marginTop: 4 }}>
              <span className="pill pill-teal">Predicting via /api/predict...</span>
            </div>
          )}
          {livePredictState.error && (
            <div style={{ marginTop: 4 }}>
              <span className="pill pill-red">PINN API: {livePredictState.error}</span>
            </div>
          )}
        </div>

        <div className="viewport-overlay overlay-top-right" role="toolbar" aria-label="3D camera view presets">
          {Object.entries(CAMERA_PRESETS).map(([key, preset]) => (
            <button
              key={key}
              type="button"
              aria-pressed={cameraPreset === key}
              className={`btn btn-sm ${cameraPreset === key ? 'btn-active' : ''}`}
              onClick={() => onSelectPreset(key)}
            >
              {preset.label}
            </button>
          ))}
          <button
            type="button"
            className="btn btn-sm"
            onClick={handleExportSnapshot}
            title="Export 3D Thermal Snapshot (PNG)"
          >
            Export PNG
          </button>
        </div>
      </div>

      <div className="viewport-bottom-bar">
        <div
          className="viewport-overlay overlay-bottom-left"
          role="region"
          aria-label="Coordinate and temperature probe"
          aria-live="polite"
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
            <span style={{ fontWeight: 700, color: '#000000' }}>Surface Probe (x, y, z, T)</span>
            {pinnedProbe && (
              <button type="button" className="btn btn-sm" onClick={onClearPin}>
                Clear Pin
              </button>
            )}
          </div>

          {pinnedProbe && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 3 }}>
              <span className="pill pill-amber">PINNED</span>
              <span>({pinnedProbe.x.toFixed(3)}, {pinnedProbe.y.toFixed(3)}, {pinnedProbe.z.toFixed(3)}) m</span>
              <strong className="tech-num" style={{ color: '#d4a017' }}>{formatTemp(pinnedProbe.temperatureK)}</strong>
            </div>
          )}

          {hoverProbe ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <span className="pill pill-teal">HOVER</span>
              <span>({hoverProbe.x.toFixed(3)}, {hoverProbe.y.toFixed(3)}, {hoverProbe.z.toFixed(3)}) m</span>
              <strong className="tech-num" style={{ color: '#073b3a' }}>{formatTemp(hoverProbe.temperatureK)}</strong>
            </div>
          ) : (
            <div style={{ color: '#64748b' }}>
              Hover over the blade to inspect (x, y, z, T), or click to pin.
            </div>
          )}
        </div>

        <ColorScaleLegend colormap={colormap} minTemp={minTemp} maxTemp={maxTemp} unit={tempUnit} />
      </div>
    </div>
  );
}
