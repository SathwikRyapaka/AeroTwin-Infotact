import { useEffect, useRef } from 'react';
import { Canvas, useThree, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid } from '@react-three/drei';
import * as THREE from 'three';
import TurbineBladeMesh from './TurbineBladeMesh';
import ThermalStreamlines from './ThermalStreamlines';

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
  twistDegrees,
  tipTaper,
  colormap,
  meshMode,
  materialMode,
  showAxes,
  autoRotate,
  isPlaying,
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
        <color attach="background" args={['#020506']} />
        <ambientLight intensity={0.7} color="#e6f7f7" />
        <directionalLight position={[6, 8, 5]} intensity={1.45} color="#fff7df" castShadow />
        <directionalLight position={[-5, -4, -3]} intensity={0.65} color="#13c4c2" />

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

        <ThermalStreamlines isPlaying={isPlaying} inletTemp={inletTemp} />

        <Grid
          position={[0, -2.35, 0]}
          args={[14, 14]}
          cellSize={0.5}
          cellThickness={0.6}
          cellColor="#0e2426"
          sectionSize={2}
          sectionThickness={1}
          sectionColor="#164245"
          fadeDistance={16}
        />

        <OrbitControls
          ref={controlsRef}
          enableDamping
          dampingFactor={0.07}
          minDistance={2.2}
          maxDistance={12}
        />
      </Canvas>

      <div className="viewport-hud">
        <div style={{ fontWeight: 600, marginBottom: 4, color: '#eef6f6' }}>
          3D Turbine Blade Thermal Field
        </div>
        <div style={{ color: '#8ab0b0' }}>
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
        <div style={{ fontWeight: 600, color: '#eef6f6' }}>Temperature Distribution (K)</div>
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
