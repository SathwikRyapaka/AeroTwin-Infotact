import * as THREE from 'three';

export const COLORMAP_IDS = {
  inferno: 0,
  thermal: 1,
  viridis: 2,
  coolwarm: 3,
};

export const thermalVertexShader = /* glsl */ `
  attribute float aTemperature;
  varying float vTemperature;
  varying vec3 vNormalDir;

  void main() {
    vTemperature = aTemperature;
    vNormalDir = normalize(normalMatrix * normal);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

export const thermalFragmentShader = /* glsl */ `
  uniform float uMinTemp;
  uniform float uMaxTemp;
  uniform int uColormap;
  uniform vec3 uLightDir;

  varying float vTemperature;
  varying vec3 vNormalDir;

  vec3 sampleInferno(float t) {
    float r = clamp(0.05 + 1.35 * pow(t, 0.75), 0.0, 1.0);
    float g = clamp(1.1 * pow(max(0.0, t - 0.25), 1.4), 0.0, 1.0);
    float b = clamp(0.25 + 0.6 * sin(t * 3.14159265) - 0.55 * t, 0.0, 1.0);
    return vec3(r, g, b);
  }

  vec3 sampleThermal(float t) {
    float r = clamp(t * 1.6 - 0.2, 0.0, 1.0);
    float g = clamp(sin(t * 3.14159265) * 0.85, 0.0, 1.0);
    float b = clamp(1.0 - t * 1.4, 0.0, 1.0);
    return vec3(r, g, b);
  }

  vec3 sampleViridis(float t) {
    float r = clamp(0.267 + 0.329 * t + 0.4 * pow(t, 3.0), 0.0, 1.0);
    float g = clamp(0.005 + 0.873 * t - 0.12 * pow(t, 2.0), 0.0, 1.0);
    float b = clamp(0.329 + 0.45 * sin(t * 3.14159265) - 0.2 * t, 0.0, 1.0);
    return vec3(r, g, b);
  }

  vec3 sampleCoolwarm(float t) {
    if (t < 0.5) {
      float s = t * 2.0;
      return vec3(0.23 + 0.64 * s, 0.30 + 0.57 * s, 0.75 + 0.12 * s);
    }
    float s = (t - 0.5) * 2.0;
    return vec3(0.87 - 0.16 * s, 0.87 - 0.85 * s, 0.87 - 0.72 * s);
  }

  void main() {
    float denom = max(1e-5, uMaxTemp - uMinTemp);
    float normT = clamp((vTemperature - uMinTemp) / denom, 0.0, 1.0);

    vec3 baseColor;
    if (uColormap == 1) {
      baseColor = sampleThermal(normT);
    } else if (uColormap == 2) {
      baseColor = sampleViridis(normT);
    } else if (uColormap == 3) {
      baseColor = sampleCoolwarm(normT);
    } else {
      baseColor = sampleInferno(normT);
    }

    float diffuse = max(dot(normalize(vNormalDir), normalize(uLightDir)), 0.0);
    float lighting = 0.45 + 0.55 * diffuse;
    gl_FragColor = vec4(baseColor * lighting, 1.0);
  }
`;

export function createThermalShaderUniforms() {
  return {
    uMinTemp: { value: 550.0 },
    uMaxTemp: { value: 1290.0 },
    uColormap: { value: COLORMAP_IDS.inferno },
    uLightDir: { value: new THREE.Vector3(0.6, 0.8, 0.5).normalize() },
  };
}
