import { useMemo, useRef, useEffect } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { createParametricTurbineBladeGeometry } from '../utils/turbineGeometry';

function sampleColormap(t, colormap) {
  const clamped = Math.max(0, Math.min(1, t));
  if (colormap === 'viridis') {
    const r = Math.min(1, Math.max(0, 0.267 + 0.329 * clamped + 0.4 * Math.pow(clamped, 3)));
    const g = Math.min(1, Math.max(0, 0.005 + 0.873 * clamped - 0.12 * Math.pow(clamped, 2)));
    const b = Math.min(1, Math.max(0, 0.329 + 0.45 * Math.sin(clamped * Math.PI) - 0.2 * clamped));
    return [r, g, b];
  }
  if (colormap === 'thermal') {
    const r = Math.min(1, Math.max(0, clamped * 1.6 - 0.2));
    const g = Math.min(1, Math.max(0, Math.sin(clamped * Math.PI) * 0.85));
    const b = Math.min(1, Math.max(0, 1.0 - clamped * 1.4));
    return [r, g, b];
  }
  // inferno
  const r = Math.min(1, Math.max(0, 0.05 + 1.35 * Math.pow(clamped, 0.75)));
  const g = Math.min(1, Math.max(0, 1.1 * Math.pow(Math.max(0, clamped - 0.25), 1.4)));
  const b = Math.min(1, Math.max(0, 0.25 + 0.6 * Math.sin(clamped * Math.PI) - 0.55 * clamped));
  return [r, g, b];
}

export default function TurbineBladeMesh({
  time,
  inletTemp,
  conductivity,
  twistDegrees,
  tipTaper,
  colormap,
  showWireframe,
  autoRotate,
}) {
  const groupRef = useRef(null);

  const geometry = useMemo(
    () =>
      createParametricTurbineBladeGeometry({
        twistDegrees,
        tipTaper,
      }),
    [twistDegrees, tipTaper]
  );

  useEffect(() => {
    return () => {
      geometry.dispose();
    };
  }, [geometry]);

  useEffect(() => {
    const posAttr = geometry.getAttribute('position');
    const colorAttr = geometry.getAttribute('color');
    const count = posAttr.count;

    const timeFactor = 0.35 + 0.65 * (1 - Math.exp(-time * (conductivity / 110)));
    const tempScale = (inletTemp - 700) / 900;

    for (let i = 0; i < count; i++) {
      const x = posAttr.getX(i);
      const y = posAttr.getY(i);
      const leadingEdgeBias = Math.max(0, Math.min(1, 1 - (x + 0.5) / 1.4));
      const spanBias = Math.max(0, Math.min(1, (y + 2.1) / 4.2));
      const normalizedTemp = Math.max(
        0,
        Math.min(
          1,
          (0.45 * leadingEdgeBias + 0.35 * spanBias + 0.2 * tempScale) * timeFactor
        )
      );
      const [r, g, b] = sampleColormap(normalizedTemp, colormap);
      colorAttr.setXYZ(i, r, g, b);
    }
    colorAttr.needsUpdate = true;
  }, [geometry, time, inletTemp, conductivity, colormap]);

  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.35;
    }
  });

  return (
    <group ref={groupRef}>
      <mesh geometry={geometry} castShadow receiveShadow>
        <meshStandardMaterial
          vertexColors
          roughness={0.38}
          metalness={0.22}
          side={THREE.DoubleSide}
        />
      </mesh>
      {showWireframe && (
        <mesh geometry={geometry}>
          <meshBasicMaterial
            color="#38bdf8"
            wireframe
            transparent
            opacity={0.22}
          />
        </mesh>
      )}
    </group>
  );
}
