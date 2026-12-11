import { useMemo, useRef, useEffect } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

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
  colormap,
  showWireframe,
  autoRotate,
}) {
  const groupRef = useRef(null);

  const geometry = useMemo(() => {
    const spanSegments = 36;
    const chordSegments = 40;
    const bladeHeight = 4.2;
    const positions = [];
    const indices = [];
    const uvCoords = [];

    for (let i = 0; i <= spanSegments; i++) {
      const v = i / spanSegments;
      const y = (v - 0.5) * bladeHeight;
      const twist = v * 0.65;
      const taper = 1.0 - 0.32 * v;
      const chord = 1.35 * taper;
      const thickness = 0.24 * taper;

      for (let j = 0; j <= chordSegments; j++) {
        const theta = (j / chordSegments) * Math.PI * 2;
        const localX = (0.5 * Math.cos(theta) - 0.1) * chord;
        const camber = 0.12 * Math.sin((0.5 * (1 - Math.cos(theta))) * Math.PI);
        const localZ =
          (Math.sin(theta) * (0.6 + 0.4 * Math.cos(theta * 0.5)) * thickness) + camber;

        const cosT = Math.cos(twist);
        const sinT = Math.sin(twist);
        const x = localX * cosT - localZ * sinT;
        const z = localX * sinT + localZ * cosT;

        positions.push(x, y, z);
        uvCoords.push(j / chordSegments, v);
      }
    }

    const rowStride = chordSegments + 1;
    for (let i = 0; i < spanSegments; i++) {
      for (let j = 0; j < chordSegments; j++) {
        const a = i * rowStride + j;
        const b = a + 1;
        const c = (i + 1) * rowStride + j;
        const d = c + 1;
        indices.push(a, c, b);
        indices.push(b, c, d);
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(uvCoords, 2));
    geom.setIndex(indices);
    geom.computeVertexNormals();

    const colors = new Float32Array((positions.length / 3) * 3);
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return geom;
  }, []);

  useEffect(() => {
    const posAttr = geometry.getAttribute('position');
    const colorAttr = geometry.getAttribute('color');
    const count = posAttr.count;

    const timeFactor = 0.35 + 0.65 * (1 - Math.exp(-time * (conductivity / 110)));
    const tempScale = (inletTemp - 700) / 900;

    for (let i = 0; i < count; i++) {
      const x = posAttr.getX(i);
      const y = posAttr.getY(i);
      const leadingEdgeBias = Math.max(0, Math.min(1, (x + 0.75) / 1.4));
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
