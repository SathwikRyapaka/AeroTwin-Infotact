import { Canvas } from '@react-three/fiber';
import { OrbitControls, Grid } from '@react-three/drei';
import TurbineBladeMesh from './TurbineBladeMesh';

const COLORBAR_GRADIENTS = {
  inferno: 'linear-gradient(90deg, #0d082a, #7e1e6e, #dd513a, #fca50a, #fcffa4)',
  thermal: 'linear-gradient(90deg, #0033ff, #00ccff, #ff4400, #ffee00)',
  viridis: 'linear-gradient(90deg, #440154, #31688e, #35b779, #fde725)',
};

export default function Viewport3D({
  controlsRef,
  time,
  inletTemp,
  conductivity,
  colormap,
  showWireframe,
  autoRotate,
}) {
  const minTemp = Math.round(inletTemp * 0.45);
  const maxTemp = Math.round(inletTemp + 40);

  return (
    <div className="viewport-container">
      <Canvas
        camera={{ position: [4.2, 2.4, 4.8], fov: 42 }}
        shadows
      >
        <color attach="background" args={['#090d16']} />
        <ambientLight intensity={0.65} />
        <directionalLight position={[6, 8, 5]} intensity={1.4} castShadow />
        <directionalLight position={[-5, -4, -3]} intensity={0.45} color="#38bdf8" />

        <TurbineBladeMesh
          time={time}
          inletTemp={inletTemp}
          conductivity={conductivity}
          colormap={colormap}
          showWireframe={showWireframe}
          autoRotate={autoRotate}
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
          t = {time.toFixed(2)}s • k = {conductivity.toFixed(1)} W/m·K • Drag to orbit, scroll to zoom
        </div>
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
