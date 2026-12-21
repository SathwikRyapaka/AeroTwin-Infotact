import { useEffect, useRef } from 'react';
import { Canvas, useThree, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid } from '@react-three/drei';
import * as THREE from 'three';
import TurbineBladeMesh from './TurbineBladeMesh';
import ThermalStreamlines from './ThermalStreamlines';
import ColorScaleLegend from './ColorScaleLegend';
import WindroseCompass from './WindroseCompass';

export const CAMERA_PRESETS = {
  iso: { label: 'Isometric', position: [4.2, 2.4, 4.8] },
  leading_edge: { label: 'Leading Edge', position: [-4.8, 0.2, 1.4] },
  trailing_edge: { label: 'Trailing Edge', position: [4.8, 0.2, -1.4] },
  top_span: { label: 'Top Span', position: [0, 6.2, 0.4] },
  root_section: { label: 'Root Cross-Section', position: [0, -5.2, 1.2] },
};

function MouseParallaxRig({ offsetX = 0, children }) {
  const rigRef = useRef(null);

  useFrame((state, delta) => {
    if (!rigRef.current) return;
    const targetRotY = state.pointer.x * 0.08;
    const targetRotX = -state.pointer.y * 0.05;
    rigRef.current.rotation.y = THREE.MathUtils.lerp(rigRef.current.rotation.y, targetRotY, delta * 3);
    rigRef.current.rotation.x = THREE.MathUtils.lerp(rigRef.current.rotation.x, targetRotX, delta * 3);
  });

  return (
    <group ref={rigRef} position={[offsetX, 0, 0]}>
      {children}
    </group>
  );
}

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
  thermalPreset = 'parametric',
  meshMode,
  materialMode,
  showAxes,
  autoRotate,
  isPlaying,
  meshInfo,
  hoverProbe,
  pinnedProbe,
  onProbeHover,
  onProbePin,
  onClearPin,
  onMeshLoaded,
  compactHud = false,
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

        <MouseParallaxRig offsetX={compactHud ? 1.35 : 0}>
          <TurbineBladeMesh
            time={time}
            inletTemp={inletTemp}
            conductivity={conductivity}
            twistDegrees={twistDegrees}
            tipTaper={tipTaper}
            colormap={colormap}
            thermalPreset={thermalPreset}
            meshMode={meshMode}
            materialMode={materialMode}
            autoRotate={autoRotate}
            hoverProbe={hoverProbe}
            pinnedProbe={pinnedProbe}
            onProbeHover={onProbeHover}
            onProbePin={onProbePin}
            onMeshLoaded={onMeshLoaded}
          />

          <ThermalStreamlines isPlaying={isPlaying} inletTemp={inletTemp} />
        </MouseParallaxRig>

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

      {!compactHud && (
        <>
          <div className="viewport-hud">
            <div style={{ fontWeight: 600, marginBottom: 4, color: '#f4ebd0' }}>
              3D Turbine Blade Thermal Field
            </div>
            <div style={{ color: '#a5aaa8' }}>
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

          <WindroseCompass
            activePreset={cameraPreset}
            inletTemp={inletTemp}
            time={time}
            onSelectPreset={onSelectPreset}
          />

          <div className="probe-hud" role="region" aria-label="Coordinate and temperature probe">
            <div className="probe-header">
              <span style={{ fontWeight: 600, color: '#f4ebd0' }}>
                3D Surface Probe (x, y, z, T)
              </span>
              {pinnedProbe && (
                <button type="button" className="btn btn-sm" onClick={onClearPin}>
                  Clear Pin
                </button>
              )}
            </div>

            {pinnedProbe ? (
              <div className="probe-row">
                <span className="probe-tag probe-tag-pin">PINNED</span>
                <span>
                  ({pinnedProbe.x.toFixed(3)}, {pinnedProbe.y.toFixed(3)}, {pinnedProbe.z.toFixed(3)}) m
                </span>
                <strong style={{ color: '#d4a017' }}>
                  {pinnedProbe.temperatureK.toFixed(1)} K ({(pinnedProbe.temperatureK - 273.15).toFixed(1)} °C)
                </strong>
              </div>
            ) : null}

            {hoverProbe ? (
              <div className="probe-row">
                <span className="probe-tag probe-tag-hover">HOVER</span>
                <span>
                  ({hoverProbe.x.toFixed(3)}, {hoverProbe.y.toFixed(3)}, {hoverProbe.z.toFixed(3)}) m
                </span>
                <strong style={{ color: '#13c4c2' }}>
                  {hoverProbe.temperatureK.toFixed(1)} K ({(hoverProbe.temperatureK - 273.15).toFixed(1)} °C)
                </strong>
              </div>
            ) : (
              <div style={{ color: '#a5aaa8', fontSize: 11 }}>
                Hover over the blade to inspect (x, y, z, T), or click to pin a point.
              </div>
            )}
          </div>

          <ColorScaleLegend colormap={colormap} minTemp={minTemp} maxTemp={maxTemp} />
        </>
      )}
    </div>
  );
}
