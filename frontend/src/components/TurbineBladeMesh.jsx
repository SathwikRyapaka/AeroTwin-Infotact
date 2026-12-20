import { useMemo, useRef, useEffect, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { createParametricTurbineBladeGeometry } from '../utils/turbineGeometry';
import { loadBladeMesh } from '../utils/bladeMeshLoader';
import { applyVertexThermalColors } from '../utils/thermalColorizer';
import { generatePresetTemperatures } from '../utils/thermalPresets';
import {
  COLORMAP_IDS,
  thermalVertexShader,
  thermalFragmentShader,
  createThermalShaderUniforms,
} from '../shaders/thermalShader';

function sampleProbeFromEvent(geometry, group, event) {
  if (!geometry || !event?.face) return null;
  const posAttr = geometry.getAttribute('position');
  const tempAttr = geometry.getAttribute('aTemperature');
  if (!posAttr || !tempAttr) return null;

  const localPoint = event.point.clone();
  if (group) {
    group.worldToLocal(localPoint);
  }

  const { a, b, c } = event.face;
  const va = new THREE.Vector3().fromBufferAttribute(posAttr, a);
  const vb = new THREE.Vector3().fromBufferAttribute(posAttr, b);
  const vc = new THREE.Vector3().fromBufferAttribute(posAttr, c);
  const bary = new THREE.Vector3();
  THREE.Triangle.getBarycoord(localPoint, va, vb, vc, bary);

  const ta = tempAttr.getX(a);
  const tb = tempAttr.getX(b);
  const tc = tempAttr.getX(c);
  const temperatureK = bary.x * ta + bary.y * tb + bary.z * tc;

  return {
    x: +localPoint.x.toFixed(4),
    y: +localPoint.y.toFixed(4),
    z: +localPoint.z.toFixed(4),
    temperatureK: +temperatureK.toFixed(2),
    localPosition: [localPoint.x, localPoint.y, localPoint.z],
  };
}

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
  thermalPreset = 'parametric',
  hoverProbe = null,
  pinnedProbe = null,
  onProbeHover,
  onProbePin,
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
    const resolvedTemps =
      temperatures ||
      generatePresetTemperatures(thermalPreset, geometry, {
        time,
        inletTemp,
        conductivity,
      });

    const { minTemp, maxTemp } = applyVertexThermalColors(geometry, {
      temperatures: resolvedTemps,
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
  }, [geometry, temperatures, thermalPreset, time, inletTemp, conductivity, colormap]);

  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.35;
    }
  });

  const handlePointerMove = (e) => {
    e.stopPropagation();
    const probe = sampleProbeFromEvent(geometry, groupRef.current, e);
    if (probe) onProbeHover?.(probe);
  };

  const handlePointerOut = () => {
    onProbeHover?.(null);
  };

  const handleClick = (e) => {
    e.stopPropagation();
    const probe = sampleProbeFromEvent(geometry, groupRef.current, e);
    if (probe) onProbePin?.(probe);
  };

  const showSolid = meshMode === 'solid' || meshMode === 'hybrid';
  const showWire = meshMode === 'wireframe' || meshMode === 'hybrid';

  return (
    <group ref={groupRef}>
      {showSolid && (
        <mesh
          geometry={geometry}
          castShadow
          receiveShadow
          onPointerMove={handlePointerMove}
          onPointerOut={handlePointerOut}
          onClick={handleClick}
        >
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
        <mesh
          geometry={geometry}
          onPointerMove={!showSolid ? handlePointerMove : undefined}
          onPointerOut={!showSolid ? handlePointerOut : undefined}
          onClick={!showSolid ? handleClick : undefined}
        >
          <meshBasicMaterial
            color="#13c4c2"
            wireframe
            transparent
            opacity={meshMode === 'wireframe' ? 0.85 : 0.16}
          />
        </mesh>
      )}

      {hoverProbe?.localPosition && (
        <mesh position={hoverProbe.localPosition}>
          <sphereGeometry args={[0.045, 16, 16]} />
          <meshBasicMaterial color="#13c4c2" />
        </mesh>
      )}

      {pinnedProbe?.localPosition && (
        <mesh position={pinnedProbe.localPosition}>
          <sphereGeometry args={[0.06, 18, 18]} />
          <meshBasicMaterial color="#f0c243" />
        </mesh>
      )}
    </group>
  );
}
