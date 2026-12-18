export type EngineBackend =
  | 'webgpu-mesh'
  | 'inswapper-128-fp16'
  | 'hyperswap-1a-256'
  | 'hyperswap-1b-256'
  | 'hyperswap-1c-256'
  | 'local-ws';

export type SwapMode = 'live-swap' | 'live-anchor';

export type BodyBackgroundMode = 'original' | 'studio' | 'chroma-green' | 'blurred-room';

export type InputSourceMode = 'webcam' | 'video' | 'demo';

export type LipSyncSource = 'camera' | 'mic' | 'hybrid';

export type BroadcastExpression = 'neutral' | 'smile' | 'serious' | 'surprised';

export interface NormalizedPoint {
  x: number;
  y: number;
  z?: number;
  visibility?: number;
}

export interface FaceDetectionResult {
  landmarks: NormalizedPoint[];
  blendshapes: Record<string, number>;
  timestampMs: number;
}

export interface PoseTrackingResult {
  landmarks: NormalizedPoint[];
  worldLandmarks: NormalizedPoint[];
}

export interface HandTrackingResult {
  handedness: 'Left' | 'Right';
  landmarks: NormalizedPoint[];
  worldLandmarks: NormalizedPoint[];
}

export interface BodyRigAnchors {
  shoulderCenter: [number, number];
  shoulderWidth: number;
  shoulderAngle: number;
  neckPivot: [number, number];
  headCenter: [number, number];
  headScale: number;
  leftElbow?: [number, number];
  rightElbow?: [number, number];
}

export type BodyBuild = 'slim' | 'fit' | 'athletic' | 'large';

export type BodyGender = 'female' | 'male' | 'neutral';

export type SkinToneClass = 'fair' | 'light' | 'medium' | 'tan' | 'deep';

export type BaseSceneType = 'streamer-desk' | 'video-call' | 'standing-creator';

export interface PersonaTraitProfile {
  bodyBuild: BodyBuild;
  gender: BodyGender;
  ageGroup: 'young-adult' | 'adult' | 'mature';
  skinTone: SkinToneClass;
  hairSummary: string;
  outfitSummary: string;
  lightingTone: 'warm' | 'neutral' | 'cool';
  idealScene: BaseSceneType;
  baseVideoPrompt: string;
  recommendedCalibration?: Partial<SwapCalibration>;
}

export interface BaseHumanClip {
  id: string;
  name: string;
  bodyBuild: BodyBuild;
  gender: BodyGender;
  skinTone: SkinToneClass;
  scene: BaseSceneType;
  sourceType: 'upload' | 'veo' | 'recorded' | 'free-ai' | 'stock';
  durationSec: number;
  createdAt: number;
}

export interface PersonaProfile {
  id: string;
  name: string;
  tag: string;
  imageUrl: string;
  sourceType: 'upload' | 'gemini';
  landmarks?: NormalizedPoint[];
  poseLandmarks?: NormalizedPoint[];
  bodyRig?: BodyRigAnchors;
  bodyCutoutUrl?: string;
  fivePoints?: [number, number][];
  arcfaceEmbedding?: number[];
  traits?: PersonaTraitProfile;
  matchedBaseClipId?: string;
  alignmentWarning?: string;
  createdAt: number;
}

export interface SwapCalibration {
  // Lip sync & speech controls
  lipSyncSource: LipSyncSource;
  micGain: number;
  noiseGate: number;
  mouthOpenScale: number;
  lipResponsiveness: number;
  mouthPassthrough: number;

  // Eye, blink & gaze controls
  eyeContactLock: number;
  blinkSensitivity: number;
  symmetricalBlink: boolean;
  autoBlink: boolean;
  eyePassthrough: number;

  // Head, expression & fit controls
  headSmoothing: number;
  expressionIntensity: number;
  bodyMotionGain: number;
  maskScale: number;
  maskOffsetY: number;
  smoothing: number;

  // Lighting, skin & edge blending + neural enhancers
  swapOpacity: number;
  skinMatch: number;
  colorTemp: number;
  relightStrength: number;
  featherRadius: number;
  jawBlend: number;
  foreheadBlend: number;
  sharpness: number;
  neuralRestore: boolean;
  neuralOcclusion: boolean;
  labColorMatch: boolean;
}

export const DEFAULT_CALIBRATION: SwapCalibration = {
  lipSyncSource: 'hybrid',
  micGain: 1.35,
  noiseGate: 0.06,
  mouthOpenScale: 1.15,
  lipResponsiveness: 0.82,
  mouthPassthrough: 0.55,

  eyeContactLock: 0.65,
  blinkSensitivity: 1.15,
  symmetricalBlink: true,
  autoBlink: true,
  eyePassthrough: 0.0,

  headSmoothing: 0.72,
  expressionIntensity: 1.1,
  bodyMotionGain: 1.0,
  maskScale: 1.0,
  maskOffsetY: 0.0,
  smoothing: 0.68,

  swapOpacity: 0.96,
  skinMatch: 0.86,
  colorTemp: 0.0,
  relightStrength: 0.78,
  featherRadius: 0.54,
  jawBlend: 0.78,
  foreheadBlend: 0.68,
  sharpness: 0.28,
  neuralRestore: true,
  neuralOcclusion: true,
  labColorMatch: true,
};

export interface LipSyncTelemetry {
  micActive: boolean;
  voiceLevel: number;
  speaking: boolean;
  aa: number;
  oh: number;
  ih: number;
  mouthOpen: number;
  blinkL: number;
  blinkR: number;
}

export interface ModelWeightInfo {
  id: string;
  label: string;
  fileName: string;
  sizeLabel: string;
  description: string;
  downloadUrl: string;
  requiredFor: EngineBackend[];
}

export interface ModelCacheStatus {
  cached: boolean;
  loading: boolean;
  progress: number;
  byteLength?: number;
  error?: string;
}

export interface SnapshotItem {
  id: string;
  dataUrl: string;
  personaName: string;
  refined: boolean;
  createdAt: number;
}

export interface RecordedClip {
  id: string;
  blobUrl: string;
  mimeType: string;
  durationSec: number;
  sizeBytes: number;
  createdAt: number;
}

export interface StudioMetrics {
  fps: number;
  frameTimeMs: number;
  trackingDetected: boolean;
  poseDetected: boolean;
  handsDetected: number;
  activeBackendLabel: string;
  resolutionLabel: string;
  executionDevice: 'WebGPU' | 'WebGL2' | 'WASM' | 'Local GPU';
}
