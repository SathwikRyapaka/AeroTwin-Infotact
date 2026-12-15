import { useEffect } from 'react';
import { Canvas, useThree } from '@react-three/fiber';
import { OrbitControls, Grid } from '@react-three/drei';
import TurbineBladeMesh from './TurbineBladeMesh';

const COLORBAR_GRADIENTS = {
  inferno: 'linear-gradient(90deg, #0d082a, #7e1e6e, #dd513a, #fca50a, #fcffa4)',
  thermal: 'linear-gradient(90deg, #0033ff, #00ccff, #ff4400, #ffee00)',
  viridis: 'linear-gradient(90deg, #440154, #31688e, #35b779, #fde725)',
};

export const CAMERA_PRESETS = {
  iso: { label: 'Isometric', position: [4.2, 2.4, 4.8] },
  front: { label: 'Front', position: [0, 0.3, 6.2] },
  top: { label: 'Top', position: [0, 6.5, 0.01] },
  side: { label: 'Side', position: [6.2, 0.3, 0] },
};

function CameraController({ presetKey, presetVersion, controlsRef }) {
  const { camera } = useThree();

  useEffect(() => {
    const preset = CAMERA_PRESETS[presetKey] || CAMERA_PRESETS.iso;
    camera.position.set(...preset.position);
    camera.lookAt(0, 0, 0);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, [presetKey, presetVersion, camera, controlsRef]);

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
  twistDegrees,
  tipTaper,
  colormap,
  meshMode,
  materialMode,
  showAxes,
  autoRotate,
  meshInfo,
  onMeshLoaded,
}) {
  const minTemp = Math.round(inletTemp * 0.45);
  const maxTemp = Math.round(inletTemp + 40);

  return (
    <div className="viewport-container">
      <Canvas
        camera={{ position: CAMERA_PRESETS.iso.position, fov: 42 }}
        shadows
      >
        <color attach="background" args={['#090d16']} />
        <ambientLight intensity={0.65} />
        <directionalLight position={[6, 8, 5]} intensity={1.4} castShadow />
        <directionalLight position={[-5, -4, -3]} intensity={0.45} color="#38bdf8" />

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
          twistDegrees={twistDegrees}
          tipTaper={tipTaper}
          colormap={colormap}
          meshMode={meshMode}
          materialMode={materialMode}
          autoRotate={autoRotate}
          onMeshLoaded={onMeshLoaded}
        />

        <Grid
          position={[0, -2.35, 0]}
          args={[14, 14]}
          cellSize={0.5}
          cellThickness={0.6}
          cellColor="#1e293b"
          sectionSize={2}
          sectionThickness={1}
          sectionColor="#334155"
          fadeDistance={16}
        />

        <OrbitControls
          ref={controlsRef}
          enableDamping
          dampingFactor={0.08}
          minDistance={2.2}
          maxDistance={12}
        />
      </Canvas>

      <div className="viewport-hud">
        <div style={{ fontWeight: 600, marginBottom: 4 }}>
          3D Turbine Blade Thermal Field
        </div>
        <div style={{ color: '#9ca3af' }}>
          t = {time.toFixed(2)}s • k = {conductivity.toFixed(1)} W/m·K •{' '}
          {meshInfo.source === 'api' ? 'Mesh: /blade/mesh API' : 'Mesh: Procedural Fallback'} (
          {meshInfo.vertexCount} verts)
        </div>
      </div>

      <div className="camera-presets-hud">
        {Object.entries(CAMERA_PRESETS).map(([key, preset]) => (
          <button
            key={key}
            type="button"
            className={`btn btn-sm ${cameraPreset === key ? 'btn-active' : ''}`}
            onClick={() => onSelectPreset(key)}
          >
            {preset.label}
          </button>
        ))}
      </div>

      <div className="colorbar-hud">
        <div style={{ fontWeight: 600 }}>Temperature Distribution (K)</div>
        <div
          className="colorbar-gradient"
          style={{ background: COLORBAR_GRADIENTS[colormap] }}
        />
        <div className="colorbar-labels">
          <span>{minTemp} K</span>
          <span>{Math.round((minTemp + maxTemp) / 2)} K</span>
          <span>{maxTemp} K</span>
        </div>
      </div>
    </div>
  );
}
