import { useMemo, useRef, useEffect, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { createParametricTurbineBladeGeometry } from '../utils/turbineGeometry';
import {
  loadBladeMesh,
  loadV03TemperatureFrames,
  interpolateV03Frame,
} from '../utils/bladeMeshLoader';
import { applyVertexThermalColors } from '../utils/thermalColorizer';
import { generatePresetTemperatures } from '../utils/thermalPresets';
import { postApiPredict } from '../services/api';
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
  if (group) group.worldToLocal(localPoint);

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
  meshSource = 'parametric',
  twistDegrees,
  tipTaper,
  meshResolution = 'medium',
  colormap,
  meshMode,
  materialMode,
  autoRotate,
  showSensorPoints = false,
  thermalPreset = 'parametric',
  hoverProbe = null,
  pinnedProbe = null,
  onProbeHover,
  onProbePin,
  onMeshLoaded,
  onLivePredictState,
}) {
  const groupRef = useRef(null);
  const shaderRef = useRef(null);

  const segMap = {
    low: { spanSegments: 20, chordSegments: 24 },
    medium: { spanSegments: 40, chordSegments: 48 },
    high: { spanSegments: 72, chordSegments: 72 },
  };
  const { spanSegments, chordSegments } = segMap[meshResolution] || segMap.medium;

  const [geometry, setGeometry] = useState(() =>
    createParametricTurbineBladeGeometry({ twistDegrees, tipTaper, spanSegments, chordSegments })
  );
  const [v03Frames, setV03Frames] = useState(null);

  const shaderUniforms = useMemo(() => createThermalShaderUniforms(), []);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;

    onMeshLoaded?.((prev) => ({ ...prev, loading: true, error: null }));

    const framesPromise =
      meshSource === 'dataset_v03'
        ? loadV03TemperatureFrames(controller.signal).catch(() => null)
        : Promise.resolve(null);

    Promise.all([
      loadBladeMesh({
        meshSource,
        twistDegrees,
        tipTaper,
        spanSegments,
        chordSegments,
        signal: controller.signal,
      }),
      framesPromise,
    ])
      .then(([result, frames]) => {
        if (!active) {
          result.geometry.dispose();
          return;
        }
        setV03Frames(frames);
        setGeometry((prev) => {
          if (prev && prev !== result.geometry) prev.dispose();
          return result.geometry;
        });
        onMeshLoaded?.({
          source: result.source,
          vertexCount: result.vertexCount,
          faceCount: result.faceCount,
          loading: false,
          error: result.fallbackReason || null,
        });
      })
      .catch((err) => {
        if (err?.name !== 'AbortError') {
          onMeshLoaded?.((prev) => ({ ...prev, loading: false, error: err?.message }));
        }
      });

    return () => {
      active = false;
      controller.abort();
    };
  }, [meshSource, twistDegrees, tipTaper, spanSegments, chordSegments, onMeshLoaded]);

  useEffect(() => {
    return () => {
      geometry?.dispose();
    };
  }, [geometry]);

  useEffect(() => {
    const posAttr = geometry?.getAttribute('position');
    const posCount = posAttr?.count ?? 0;
    const useV03 =
      meshSource === 'dataset_v03' &&
      thermalPreset === 'parametric' &&
      v03Frames &&
      v03Frames.vertex_count === posCount;

    if (thermalPreset === 'pinn_live' && posAttr && posCount > 0) {
      let cancelled = false;
      onLivePredictState?.({ loading: true, error: null });
      const coords = [];
      // Map normalized Three.js viewer coords into physical blade meters [0..0.05, 0..0.02, 0..0.10]
      for (let i = 0; i < posCount; i++) {
        coords.push({
          x: +((posAttr.getX(i) + 1.0) * 0.025).toFixed(5),
          y: +(posAttr.getZ(i) * 0.01).toFixed(5),
          z: +((posAttr.getY(i) + 1.8) * 0.028).toFixed(5),
        });
      }
      postApiPredict(coords, [time], { inletTemp, conductivity })
        .then((res) => {
          if (cancelled) return;
          const temps = res?.fields?.[0]?.temperatures_k;
          if (Array.isArray(temps) && temps.length === posCount) {
            const { minTemp, maxTemp } = applyVertexThermalColors(geometry, {
              temperatures: new Float32Array(temps),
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
          }
          onLivePredictState?.({ loading: false, error: null });
        })
        .catch((err) => {
          if (!cancelled) {
            onLivePredictState?.({
              loading: false,
              error: err?.message || 'Live /api/predict request failed',
            });
          }
        });
      return () => {
        cancelled = true;
      };
    }

    onLivePredictState?.({ loading: false, error: null });

    const resolvedTemps = useV03
      ? interpolateV03Frame(v03Frames, time)
      : generatePresetTemperatures(thermalPreset, geometry, {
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
    return undefined;
  }, [geometry, meshSource, v03Frames, thermalPreset, time, inletTemp, conductivity, colormap]);

  // Sample sparse sensor/collocation overlay points from the blade geometry
  const sensorPositions = useMemo(() => {
    const posAttr = geometry.getAttribute('position');
    if (!posAttr) return new Float32Array(0);
    const step = Math.max(1, Math.floor(posAttr.count / 120));
    const sampled = [];
    for (let i = 0; i < posAttr.count; i += step) {
      sampled.push(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i));
    }
    return new Float32Array(sampled);
  }, [geometry]);

  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.3;
    }
  });

  const handlePointerMove = (e) => {
    e.stopPropagation();
    const probe = sampleProbeFromEvent(geometry, groupRef.current, e);
    if (probe) onProbeHover?.(probe);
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
          onPointerOut={() => onProbeHover?.(null)}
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
              metalness={0.2}
              side={THREE.DoubleSide}
            />
          )}
        </mesh>
      )}

      {showWire && (
        <mesh
          geometry={geometry}
          onPointerMove={!showSolid ? handlePointerMove : undefined}
          onPointerOut={!showSolid ? () => onProbeHover?.(null) : undefined}
          onClick={!showSolid ? handleClick : undefined}
        >
          <meshBasicMaterial
            color="#13c4c2"
            wireframe
            transparent
            opacity={meshMode === 'wireframe' ? 0.85 : 0.18}
          />
        </mesh>
      )}

      {showSensorPoints && sensorPositions.length > 0 && (
        <points>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              count={sensorPositions.length / 3}
              array={sensorPositions}
              itemSize={3}
            />
          </bufferGeometry>
          <pointsMaterial color="#13c4c2" size={0.055} sizeAttenuation />
        </points>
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
          <meshBasicMaterial color="#d4a017" />
        </mesh>
      )}
    </group>
  );
}
