import { useMemo, useRef, useEffect, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { createParametricTurbineBladeGeometry } from '../utils/turbineGeometry';
import { loadBladeMesh } from '../utils/bladeMeshLoader';
import { applyVertexThermalColors } from '../utils/thermalColorizer';
import {
  COLORMAP_IDS,
  thermalVertexShader,
  thermalFragmentShader,
  createThermalShaderUniforms,
} from '../shaders/thermalShader';

export default function TurbineBladeMesh({
  time,
  inletTemp,
  conductivity,
  twistDegrees,
  tipTaper,
  colormap,
  meshMode,
  materialMode,
  autoRotate,
  temperatures = null,
  onMeshLoaded,
}) {
  const groupRef = useRef(null);
  const shaderRef = useRef(null);

  const [geometry, setGeometry] = useState(() =>
    createParametricTurbineBladeGeometry({ twistDegrees, tipTaper })
  );

  const shaderUniforms = useMemo(() => createThermalShaderUniforms(), []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    loadBladeMesh({
      twistDegrees,
      tipTaper,
      signal: controller.signal,
    })
      .then((result) => {
        if (!active) {
          result.geometry.dispose();
          return;
        }
        setGeometry((prev) => {
          if (prev && prev !== result.geometry) {
            prev.dispose();
          }
          return result.geometry;
        });
        onMeshLoaded?.({
          source: result.source,
          vertexCount: result.vertexCount,
          faceCount: result.faceCount,
        });
      })
      .catch((err) => {
        if (err?.name !== 'AbortError') {
          // loadBladeMesh handles fallback internally
        }
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [twistDegrees, tipTaper, onMeshLoaded]);

  useEffect(() => {
    return () => {
      geometry?.dispose();
    };
  }, [geometry]);

  useEffect(() => {
    const { minTemp, maxTemp } = applyVertexThermalColors(geometry, {
      temperatures,
      time,
      inletTemp,
      conductivity,
      colormap,
    });

    if (shaderRef.current) {
      shaderRef.current.uniforms.uMinTemp.value = minTemp;
      shaderRef.current.uniforms.uMaxTemp.value = maxTemp;
      shaderRef.current.uniforms.uColormap.value =
        COLORMAP_IDS[colormap] ?? COLORMAP_IDS.inferno;
    }
  }, [geometry, temperatures, time, inletTemp, conductivity, colormap]);

  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.35;
    }
  });

  const showSolid = meshMode === 'solid' || meshMode === 'hybrid';
  const showWire = meshMode === 'wireframe' || meshMode === 'hybrid';

  return (
    <group ref={groupRef}>
      {showSolid && (
        <mesh geometry={geometry} castShadow receiveShadow>
          {materialMode === 'shader' ? (
            <shaderMaterial
              ref={shaderRef}
              vertexShader={thermalVertexShader}
              fragmentShader={thermalFragmentShader}
              uniforms={shaderUniforms}
              side={THREE.DoubleSide}
            />
          ) : (
            <meshStandardMaterial
              vertexColors
              roughness={0.38}
              metalness={0.22}
              side={THREE.DoubleSide}
            />
          )}
        </mesh>
      )}

      {showWire && (
        <mesh geometry={geometry}>
          <meshBasicMaterial
            color="#13c4c2"
            wireframe
            transparent
            opacity={meshMode === 'wireframe' ? 0.85 : 0.16}
          />
        </mesh>
      )}
    </group>
  );
}
