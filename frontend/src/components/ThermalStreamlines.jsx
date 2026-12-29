import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

function createHelixLine(radiusBase, phaseOffset, height, turns, segments = 90) {
  const points = [];
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const y = (t - 0.5) * height;
    const radius = radiusBase * (1.0 - 0.28 * t) + 0.08 * Math.sin(t * Math.PI * 2);
    const angle = phaseOffset + t * Math.PI * 2 * turns;
    points.push(new THREE.Vector3(Math.cos(angle) * radius, y, Math.sin(angle) * radius));
  }
  const curve = new THREE.CatmullRomCurve3(points);
  return new THREE.TubeGeometry(curve, 80, 0.012, 6, false);
}

export default function ThermalStreamlines({ isPlaying, inletTemp }) {
  const groupRef = useRef(null);
  const particlesRef = useRef(null);

  const ribbons = useMemo(() => {
    return [
      createHelixLine(0.95, 0, 4.4, 1.35),
      createHelixLine(1.05, Math.PI * 0.66, 4.3, 1.25),
      createHelixLine(0.9, Math.PI * 1.33, 4.5, 1.45),
    ];
  }, []);

  const particleCount = 110;
  const { positions, seeds } = useMemo(() => {
    const pos = new Float32Array(particleCount * 3);
    const seedArr = new Float32Array(particleCount * 3);
    for (let i = 0; i < particleCount; i++) {
      const t = (i / particleCount);
      const angle = i * 2.39996;
      const radius = 0.65 + (i % 7) * 0.09;
      pos[i * 3] = Math.cos(angle) * radius;
      pos[i * 3 + 1] = (t - 0.5) * 4.4;
      pos[i * 3 + 2] = Math.sin(angle) * radius;

      seedArr[i * 3] = radius;
      seedArr[i * 3 + 1] = 0.35 + (i % 5) * 0.14;
      seedArr[i * 3 + 2] = angle;
    }
    return { positions: pos, seeds: seedArr };
  }, []);

  useFrame((state, delta) => {
    const speed = isPlaying ? 1.4 : 0.45;
    if (groupRef.current) {
      groupRef.current.rotation.y += delta * 0.22 * speed;
    }
    if (particlesRef.current) {
      const posAttr = particlesRef.current.geometry.getAttribute('position');
      const elapsed = state.clock.elapsedTime;
      for (let i = 0; i < particleCount; i++) {
        const radius = seeds[i * 3];
        const riseSpeed = seeds[i * 3 + 1] * speed;
        const baseAngle = seeds[i * 3 + 2];

        let y = posAttr.getY(i) + delta * riseSpeed;
        if (y > 2.25) y = -2.25;

        const angle = baseAngle + elapsed * 0.45 * speed + y * 0.4;
        posAttr.setXYZ(i, Math.cos(angle) * radius, y, Math.sin(angle) * radius);
      }
      posAttr.needsUpdate = true;
    }
  });

  const tempIntensity = Math.min(1, Math.max(0.4, (inletTemp - 700) / 900));

  return (
    <group>
      <group ref={groupRef}>
        {ribbons.map((geom, idx) => (
          <mesh key={idx} geometry={geom}>
            <meshBasicMaterial
              color={idx === 0 ? '#13c4c2' : '#d4a017'}
              transparent
              opacity={0.25 + 0.14 * tempIntensity}
              blending={THREE.AdditiveBlending}
              depthWrite={false}
            />
          </mesh>
        ))}
      </group>

      <points ref={particlesRef}>
        <bufferGeometry>
          <bufferAttribute
            attach="attributes-position"
            count={particleCount}
            array={positions}
            itemSize={3}
          />
        </bufferGeometry>
        <pointsMaterial
          color="#13c4c2"
          size={0.048}
          transparent
          opacity={0.82}
          blending={THREE.AdditiveBlending}
          depthWrite={false}
          sizeAttenuation
        />
      </points>
    </group>
  );
}
