import { createContext, useContext, useEffect, useState, useCallback, useRef } from 'react';
import { fetchHealth, fetchPredictStatus, fetchExternalDatasets, postPredict } from '../services/api';

const AeroTwinContext = createContext(null);

export function AeroTwinProvider({ children }) {
  // Simulation & Geometry State
  const [projectName, setProjectName] = useState('Inconel 718 HPT Blade (v0.3)');
  const [dateRange, setDateRange] = useState('Dec 10 – Dec 23, 2026');
  const [time, setTime] = useState(3.5);
  const [duration, setDuration] = useState(10.0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [inletTemp, setInletTemp] = useState(1250);
  const [initialTemp, setInitialTemp] = useState(300);
  const [conductivity, setConductivity] = useState(11.4);
  const [meshSource, setMeshSource] = useState('dataset_v03');
  const [twistDegrees, setTwistDegrees] = useState(38);
  const [tipTaper, setTipTaper] = useState(0.32);
  const [meshResolution, setMeshResolution] = useState('medium');
  const [colormap, setColormap] = useState('inferno');
  const [thermalPreset, setThermalPreset] = useState('parametric');
  const [meshMode, setMeshMode] = useState('hybrid');
  const [materialMode, setMaterialMode] = useState('shader');
  const [showAxes, setShowAxes] = useState(true);
  const [showSensorPoints, setShowSensorPoints] = useState(true);
  const [autoRotate, setAutoRotate] = useState(false);
  const [cameraPreset, setCameraPreset] = useState('iso');
  const [cameraPresetVersion, setCameraPresetVersion] = useState(0);

  // Settings
  const [tempUnit, setTempUnit] = useState('K');
  const [profileName, setProfileName] = useState('Sathwik R.');
  const [profileRole, setProfileRole] = useState('Lead & Integration Engineer');

  // 3D Probe & Mesh Info
  const [meshInfo, setMeshInfo] = useState({
    source: 'procedural',
    vertexCount: 0,
    faceCount: 0,
    loading: false,
    error: null,
  });
  const [hoverProbe, setHoverProbe] = useState(null);
  const [pinnedProbe, setPinnedProbe] = useState(null);

  // Backend Health, PINN Status, Live Inference & Datasets
  const [health, setHealth] = useState({ status: 'checking', version: '0.1.0' });
  const [pinnStatus, setPinnStatus] = useState(null);
  const [externalDatasets, setExternalDatasets] = useState([]);
  const [uploadedDatasets, setUploadedDatasets] = useState([]);
  const [simRunning, setSimRunning] = useState(false);
  const [simProgress, setSimProgress] = useState(0);
  const [simError, setSimError] = useState(null);
  const [lastPrediction, setLastPrediction] = useState(null);

  const controlsRef = useRef(null);

  useEffect(() => {
    fetchHealth()
      .then((res) => setHealth(res))
      .catch(() => setHealth({ status: 'offline', version: '—' }));

    fetchPredictStatus()
      .then((res) => setPinnStatus(res))
      .catch(() => setPinnStatus(null));

    fetchExternalDatasets()
      .then((res) => setExternalDatasets(res.datasets || []))
      .catch(() => setExternalDatasets([]));
  }, []);

  useEffect(() => {
    if (!isPlaying) return undefined;
    const interval = setInterval(() => {
      setTime((prev) => (prev >= duration ? 0 : +(prev + 0.1).toFixed(2)));
    }, 60);
    return () => clearInterval(interval);
  }, [isPlaying, duration]);

  const selectCameraPreset = useCallback((presetKey) => {
    setCameraPreset(presetKey);
    setCameraPresetVersion((v) => v + 1);
  }, []);

  const resetCamera = useCallback(() => {
    setCameraPreset('iso');
    setCameraPresetVersion((v) => v + 1);
  }, []);

  const formatTemp = useCallback(
    (tempK, decimals = 1) => {
      if (tempK == null || Number.isNaN(tempK)) return '—';
      if (tempUnit === 'C') {
        return `${(tempK - 273.15).toFixed(decimals)} °C`;
      }
      return `${Number(tempK).toFixed(decimals)} K`;
    },
    [tempUnit]
  );

  const runBackendSimulation = useCallback(async () => {
    setSimRunning(true);
    setSimError(null);
    setSimProgress(25);
    try {
      const sampleCoords = [
        { x: 0.01, y: -1.5, z: 0.02 },
        { x: 0.02, y: 0.0, z: 0.05 },
        { x: 0.03, y: 1.5, z: 0.08 },
        { x: -0.01, y: 0.5, z: -0.02 },
      ];
      const steps = [0.0, +(duration * 0.25).toFixed(2), +(duration * 0.5).toFixed(2), +(duration * 0.75).toFixed(2), duration];
      setSimProgress(60);
      const res = await postPredict({
        coordinates: sampleCoords,
        time_steps: steps,
        inlet_temp_k: inletTemp,
        thermal_conductivity: conductivity,
        compute_residual: true,
      });
      setLastPrediction(res);
      setSimProgress(100);
      setIsPlaying(true);
    } catch (err) {
      setSimError(err?.message || 'Failed to run PINN inference');
      setSimProgress(0);
    } finally {
      setSimRunning(false);
    }
  }, [duration, inletTemp, conductivity]);

  const resetSimulation = useCallback(() => {
    setIsPlaying(false);
    setTime(0);
    setInletTemp(1250);
    setInitialTemp(300);
    setConductivity(28.5);
    setDuration(10);
    setTwistDegrees(38);
    setTipTaper(0.32);
    setSimProgress(0);
    setSimError(null);
  }, []);

  const value = {
    projectName,
    setProjectName,
    dateRange,
    setDateRange,
    time,
    setTime,
    duration,
    setDuration,
    isPlaying,
    setIsPlaying,
    inletTemp,
    setInletTemp,
    initialTemp,
    setInitialTemp,
    conductivity,
    setConductivity,
    meshSource,
    setMeshSource,
    twistDegrees,
    setTwistDegrees,
    tipTaper,
    setTipTaper,
    meshResolution,
    setMeshResolution,
    colormap,
    setColormap,
    thermalPreset,
    setThermalPreset,
    meshMode,
    setMeshMode,
    materialMode,
    setMaterialMode,
    showAxes,
    setShowAxes,
    showSensorPoints,
    setShowSensorPoints,
    autoRotate,
    setAutoRotate,
    cameraPreset,
    cameraPresetVersion,
    selectCameraPreset,
    resetCamera,
    tempUnit,
    setTempUnit,
    formatTemp,
    profileName,
    setProfileName,
    profileRole,
    setProfileRole,
    meshInfo,
    setMeshInfo,
    hoverProbe,
    setHoverProbe,
    pinnedProbe,
    setPinnedProbe,
    health,
    pinnStatus,
    externalDatasets,
    uploadedDatasets,
    setUploadedDatasets,
    simRunning,
    simProgress,
    simError,
    lastPrediction,
    runBackendSimulation,
    resetSimulation,
    controlsRef,
  };

  return <AeroTwinContext.Provider value={value}>{children}</AeroTwinContext.Provider>;
}

export function useAeroTwin() {
  const ctx = useContext(AeroTwinContext);
  if (!ctx) throw new Error('useAeroTwin must be used within AeroTwinProvider');
  return ctx;
}
