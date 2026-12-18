import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Video,
  Columns2,
  Circle,
  Square,
  Aperture,
  FlipHorizontal2,
  Cpu,
  Download,
  Sparkles,
  Power,
  X,
  AlertCircle,
  User,
  Radio,
  Mic,
  MicOff,
  Upload,
} from 'lucide-react';
import { TopBar, type StudioPanelTarget } from './components/TopBar';
import { IdentityDock } from './components/IdentityDock';
import { RealismInspector } from './components/RealismInspector';
import { ModelEngineModal } from './components/ModelEngineModal';
import { PersonaForgeModal } from './components/PersonaForgeModal';
import { ObsOutputModal } from './components/ObsOutputModal';
import { BaseHumanModal } from './components/BaseHumanModal';
import { AudioLipSyncAnalyzer, type AudioLipValues } from './engine/audioLipSync';
import {
  deleteBaseClip,
  findBestBaseClip,
  getBaseClipUrl,
  listBaseClips,
  saveBaseClip,
} from './engine/baseVideoStore';
import { LiveHumanAnchorEngine } from './engine/liveHumanAnchorEngine';
import { tracker } from './engine/mediapipeTracker';
import { LandmarkOneEuroFilter } from './engine/oneEuroFilter';
import {
  deleteCachedWeight,
  listCachedWeights,
  MODEL_CATALOG,
  onnxEngine,
} from './engine/onnxSwapEngine';
import { localBridge } from './engine/localBridgeClient';
import { WebGLSwapRenderer } from './engine/webglSwapRenderer';
import {
  DEFAULT_CALIBRATION,
  type BaseHumanClip,
  type BodyBackgroundMode,
  type BroadcastExpression,
  type EngineBackend,
  type FaceDetectionResult,
  type InputSourceMode,
  type LipSyncTelemetry,
  type ModelCacheStatus,
  type NormalizedPoint,
  type PersonaProfile,
  type PersonaTraitProfile,
  type PoseTrackingResult,
  type RecordedClip,
  type SnapshotItem,
  type StudioMetrics,
  type SwapCalibration,
  type SwapMode,
} from './types/studio';

const STORAGE_PERSONAS_KEY = 'personalab_user_identities_v2';
const STORAGE_CALIBRATION_KEY = 'personalab_calibration_v4';
const STORAGE_BACKEND_KEY = 'personalab_backend_v1';

function formatDuration(sec: number): string {
  const m = Math.floor(sec / 60)
    .toString()
    .padStart(2, '0');
  const s = Math.floor(sec % 60)
    .toString()
    .padStart(2, '0');
  return `${m}:${s}`;
}

function loadImageElement(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Unable to load uploaded photo.'));
    img.src = url;
  });
}

async function toDataUrl(url: string): Promise<string> {
  if (url.startsWith('data:')) return url;
  const img = await loadImageElement(url);
  const c = document.createElement('canvas');
  c.width = img.naturalWidth || img.width || 512;
  c.height = img.naturalHeight || img.height || 512;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(img, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.92);
}

function computeCombinedMouthOpen(
  face: FaceDetectionResult | null,
  audioLip: AudioLipValues,
  cal: SwapCalibration
): number {
  const camJaw = Math.min(1, (face?.blendshapes.jawOpen ?? 0) * 1.45);
  const micOpen = audioLip.active
    ? Math.min(1, audioLip.aa * 1.3 + audioLip.oh * 0.95 + audioLip.volume * 0.55)
    : 0;
  let raw = camJaw;
  if (cal.lipSyncSource === 'mic' && audioLip.active) raw = micOpen;
  else if (cal.lipSyncSource === 'hybrid' && audioLip.active) raw = Math.max(camJaw, micOpen);
  return Math.min(1.2, raw * cal.mouthOpenScale);
}

export default function App() {
  const isInitialClean =
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('obs') === 'clean';

  const [personas, setPersonas] = useState<PersonaProfile[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_PERSONAS_KEY);
      if (raw) {
        const custom = JSON.parse(raw) as PersonaProfile[];
        if (Array.isArray(custom)) return custom;
      }
    } catch {
      // Ignore corrupt storage
    }
    return [];
  });

  const [selectedPersonaId, setSelectedPersonaId] = useState<string | null>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_PERSONAS_KEY);
      if (raw) {
        const custom = JSON.parse(raw) as PersonaProfile[];
        if (Array.isArray(custom) && custom.length > 0) return custom[0].id;
      }
    } catch {
      // Ignore
    }
    return null;
  });
  const [extractingId, setExtractingId] = useState<string | null>(null);

  const [calibration, setCalibration] = useState<SwapCalibration>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_CALIBRATION_KEY);
      if (raw) return { ...DEFAULT_CALIBRATION, ...JSON.parse(raw) };
    } catch {
      // Ignore
    }
    return DEFAULT_CALIBRATION;
  });

  const [swapMode, setSwapMode] = useState<SwapMode>('live-swap');
  const [bodyBgMode, setBodyBgMode] = useState<BodyBackgroundMode>('original');
  const [broadcastExpr, setBroadcastExpr] = useState<BroadcastExpression>('neutral');
  const [micLipSyncOn, setMicLipSyncOn] = useState(false);
  const [inputMode, setInputMode] = useState<InputSourceMode>('webcam');
  const [cameraActive, setCameraActive] = useState(false);
  const [webcamRes, setWebcamRes] = useState<'720p' | '1080p'>('720p');
  const [mirror, setMirror] = useState(true);
  const [swapEnabled, setSwapEnabled] = useState(true);
  const [splitEnabled, setSplitEnabled] = useState(false);
  const [splitRatio, setSplitRatio] = useState(0.5);
  const [isDraggingSplit, setIsDraggingSplit] = useState(false);

  const [activeBackend, setActiveBackend] = useState<EngineBackend>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_BACKEND_KEY) as EngineBackend | null;
      if (saved && saved !== 'local-ws') return saved;
    } catch {
      // Ignore
    }
    return 'webgpu-mesh';
  });
  const [webgpuSupported, setWebgpuSupported] = useState(false);
  const [modelStatuses, setModelStatuses] = useState<Record<string, ModelCacheStatus>>({});
  const [wsUrl, setWsUrl] = useState('ws://localhost:8765');
  const [wsConnected, setWsConnected] = useState(false);
  const [wsConnecting, setWsConnecting] = useState(false);
  const [wsError, setWsError] = useState<string | null>(null);

  const [engineReady, setEngineReady] = useState(false);
  const [pendingNeuralActivate, setPendingNeuralActivate] = useState(false);
  const [hasGeminiKey, setHasGeminiKey] = useState(false);
  const [noticeBanner, setNoticeBanner] = useState<string | null>(null);
  const [analyzingId, setAnalyzingId] = useState<string | null>(null);
  const [aiDirectorLoading, setAiDirectorLoading] = useState(false);
  const [aiDirectorNote, setAiDirectorNote] = useState<string | null>(null);

  const [baseClips, setBaseClips] = useState<BaseHumanClip[]>([]);
  const [activeBaseClipId, setActiveBaseClipId] = useState<string | null>(null);
  const [activeBaseClipUrl, setActiveBaseClipUrl] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<LipSyncTelemetry>({
    micActive: false,
    voiceLevel: 0,
    speaking: false,
    aa: 0,
    oh: 0,
    ih: 0,
    mouthOpen: 0,
    blinkL: 0,
    blinkR: 0,
  });

  const [metrics, setMetrics] = useState<StudioMetrics>({
    fps: 0,
    frameTimeMs: 0,
    trackingDetected: false,
    poseDetected: false,
    handsDetected: 0,
    activeBackendLabel: 'WebGL Studio Blend',
    resolutionLabel: '1280×720',
    executionDevice: 'WebGL2',
  });

  const [activeSection, setActiveSection] = useState<StudioPanelTarget>('studio');
  const [showEngineModal, setShowEngineModal] = useState(false);
  const [showForgeModal, setShowForgeModal] = useState(false);
  const [showObsModal, setShowObsModal] = useState(false);
  const [showBaseModal, setShowBaseModal] = useState(false);
  const [isCleanFeed, setIsCleanFeed] = useState(isInitialClean);
  const [cleanCursorActive, setCleanCursorActive] = useState(true);

  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [recordedClips, setRecordedClips] = useState<RecordedClip[]>([]);
  const [snapshots, setSnapshots] = useState<SnapshotItem[]>([]);
  const [refiningSnapId, setRefiningSnapId] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const baseVideoRef = useRef<HTMLVideoElement>(null);
  const stageContainerRef = useRef<HTMLDivElement>(null);
  const videoFileInputRef = useRef<HTMLInputElement>(null);
  const quickUploadInputRef = useRef<HTMLInputElement>(null);

  const rendererRef = useRef<WebGLSwapRenderer | null>(null);
  const baseSwapCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const baseSwapRendererRef = useRef<WebGLSwapRenderer | null>(null);
  const anchorEngineRef = useRef<LiveHumanAnchorEngine | null>(null);
  const audioLipSyncRef = useRef<AudioLipSyncAnalyzer | null>(null);
  const faceFilterRef = useRef(new LandmarkOneEuroFilter());
  const baseFaceFilterRef = useRef(new LandmarkOneEuroFilter());
  const poseFilterRef = useRef(new LandmarkOneEuroFilter());
  const streamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordChunksRef = useRef<Blob[]>([]);
  const recordStartRef = useRef<number>(0);

  const calibrationRef = useRef(calibration);
  calibrationRef.current = calibration;
  const swapModeRef = useRef(swapMode);
  swapModeRef.current = swapMode;
  const bodyBgModeRef = useRef(bodyBgMode);
  bodyBgModeRef.current = bodyBgMode;
  const broadcastExprRef = useRef(broadcastExpr);
  broadcastExprRef.current = broadcastExpr;
  const swapEnabledRef = useRef(swapEnabled);
  swapEnabledRef.current = swapEnabled;
  const mirrorRef = useRef(mirror);
  mirrorRef.current = mirror;
  const splitRatioRef = useRef(splitEnabled ? splitRatio : 0);
  splitRatioRef.current = splitEnabled ? splitRatio : 0;
  const inputModeRef = useRef(inputMode);
  inputModeRef.current = inputMode;
  const backendRef = useRef(activeBackend);
  backendRef.current = activeBackend;
  const activeBaseClipIdRef = useRef(activeBaseClipId);
  activeBaseClipIdRef.current = activeBaseClipId;
  const baseClipsRef = useRef(baseClips);
  baseClipsRef.current = baseClips;
  const selectedPersonaRef = useRef<PersonaProfile | undefined>(undefined);
  selectedPersonaRef.current = personas.find((p) => p.id === selectedPersonaId);

  useEffect(() => {
    try {
      const serializable = personas.map(
        ({ bodyCutoutUrl: _cutout, poseLandmarks: _pose, ...rest }) => rest
      );
      localStorage.setItem(STORAGE_PERSONAS_KEY, JSON.stringify(serializable));
    } catch {
      // Storage full fallback
    }
  }, [personas]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CALIBRATION_KEY, JSON.stringify(calibration));
    } catch {
      // Ignore
    }
    if (localBridge.isConnected()) {
      localBridge.sendOptions({
        restoreFace: calibration.neuralRestore,
        parseOcclusion: calibration.neuralOcclusion,
        colorMatch: calibration.labColorMatch,
        enhance: calibration.sharpness > 0.45,
      });
    }
  }, [calibration]);

  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((d) => setHasGeminiKey(Boolean(d.hasGeminiKey)))
      .catch(() => setHasGeminiKey(false));

    onnxEngine.isWebGPUAvailable().then(setWebgpuSupported);
    listCachedWeights().then((statuses) => {
      setModelStatuses(statuses);
      if (statuses.w600k_r50?.cached) {
        setActiveBackend((prev) => {
          if (prev === 'local-ws') return prev;
          if (prev !== 'webgpu-mesh') {
            const key = prev.replace(/-/g, '_');
            if (statuses[key]?.cached) return prev;
          }
          if (statuses.hyperswap_1c_256?.cached) return 'hyperswap-1c-256';
          if (statuses.hyperswap_1b_256?.cached) return 'hyperswap-1b-256';
          if (statuses.hyperswap_1a_256?.cached) return 'hyperswap-1a-256';
          if (statuses.inswapper_128_fp16?.cached) return 'inswapper-128-fp16';
          return 'webgpu-mesh';
        });
      }
    });
    listBaseClips().then((clips) => {
      setBaseClips(clips);
      if (clips.length > 0) {
        setActiveBaseClipId((prev) => prev ?? clips[0].id);
      }
    });
  }, []);

  useEffect(() => {
    try {
      if (activeBackend !== 'local-ws') {
        localStorage.setItem(STORAGE_BACKEND_KEY, activeBackend);
      }
    } catch {
      // Ignore
    }
  }, [activeBackend]);

  // Load selected living base streamer/video-call clip into hidden looping video element
  useEffect(() => {
    let revoked = false;
    let nextUrl: string | null = null;
    baseFaceFilterRef.current.reset();

    if (!activeBaseClipId) {
      setActiveBaseClipUrl(null);
      if (baseVideoRef.current) {
        baseVideoRef.current.removeAttribute('src');
        baseVideoRef.current.load();
      }
      return;
    }

    getBaseClipUrl(activeBaseClipId)
      .then((url) => {
        if (revoked) {
          if (url) URL.revokeObjectURL(url);
          return;
        }
        nextUrl = url;
        setActiveBaseClipUrl(url);
        if (url && baseVideoRef.current) {
          baseVideoRef.current.src = url;
          baseVideoRef.current.loop = true;
          baseVideoRef.current.muted = true;
          baseVideoRef.current.play().catch(() => undefined);
        }
      })
      .catch(() => undefined);

    return () => {
      revoked = true;
      if (nextUrl) URL.revokeObjectURL(nextUrl);
    };
  }, [activeBaseClipId]);

  // Auto-switch to Neural WebGPU swap once 1-click download finishes
  useEffect(() => {
    if (!pendingNeuralActivate) return;
    if (!modelStatuses.w600k_r50?.cached) return;
    if (modelStatuses.hyperswap_1c_256?.cached) {
      setActiveBackend('hyperswap-1c-256');
      setPendingNeuralActivate(false);
      setShowEngineModal(false);
    } else if (modelStatuses.inswapper_128_fp16?.cached) {
      setActiveBackend('inswapper-128-fp16');
      setPendingNeuralActivate(false);
      setShowEngineModal(false);
    }
  }, [pendingNeuralActivate, modelStatuses]);

  // Extract 478 landmarks, person segmentation cutout, and ArcFace embedding for user-uploaded photo
  const preparePersona = useCallback(
    async (persona: PersonaProfile, needArcface: boolean) => {
      const renderer = rendererRef.current;
      const anchorEngine = anchorEngineRef.current;
      if (!renderer || !anchorEngine) return;

      setExtractingId(persona.id);
      try {
        const img = await loadImageElement(persona.imageUrl);
        let landmarks = persona.landmarks;
        let warning: string | undefined;

        if (!landmarks || landmarks.length < 468) {
          const detected = await tracker.detectImage(img);
          if (!detected || detected.length < 468) {
            warning = 'No clear front-facing human face detected.';
          } else {
            landmarks = detected;
          }
        }

        let bodyCutoutUrl = persona.bodyCutoutUrl;
        if (!bodyCutoutUrl) {
          const seg = await tracker.segmentBodyCutout(img);
          if (seg) bodyCutoutUrl = seg;
        }

        let cutoutImg: HTMLImageElement | null = null;
        if (bodyCutoutUrl) {
          cutoutImg = await loadImageElement(bodyCutoutUrl).catch(() => null);
        }

        let embedding = persona.arcfaceEmbedding;
        if (
          needArcface &&
          !embedding &&
          landmarks &&
          landmarks.length >= 468 &&
          modelStatuses.w600k_r50?.cached
        ) {
          try {
            embedding = await onnxEngine.extractArcFaceEmbedding(img, landmarks);
          } catch {
            // Will retry when ArcFace model loads
          }
        }

        if (landmarks && landmarks.length >= 468) {
          renderer.setSourcePersona(img, landmarks);
          baseSwapRendererRef.current?.setSourcePersona(img, landmarks);
          anchorEngine.setSourceAnchor(img, landmarks, cutoutImg);
        } else {
          renderer.clearSource();
          baseSwapRendererRef.current?.clearSource();
          anchorEngine.clearSource();
        }

        if (localBridge.isConnected()) {
          localBridge.sendSourcePersona(persona.imageUrl);
        }

        setPersonas((prev) =>
          prev.map((p) =>
            p.id === persona.id
              ? {
                  ...p,
                  landmarks: landmarks ?? p.landmarks,
                  bodyCutoutUrl: bodyCutoutUrl ?? p.bodyCutoutUrl,
                  arcfaceEmbedding: embedding ?? p.arcfaceEmbedding,
                  alignmentWarning: warning,
                }
              : p
          )
        );
      } catch (err) {
        setNoticeBanner(
          err instanceof Error ? err.message : 'Unable to analyze uploaded human portrait.'
        );
      } finally {
        setExtractingId((cur) => (cur === persona.id ? null : cur));
      }
    },
    [modelStatuses.w600k_r50?.cached]
  );

  useEffect(() => {
    if (!engineReady) return;
    if (!selectedPersonaId) {
      rendererRef.current?.clearSource();
      baseSwapRendererRef.current?.clearSource();
      anchorEngineRef.current?.clearSource();
      return;
    }
    const target = personas.find((p) => p.id === selectedPersonaId);
    if (!target) return;

    const needArcface =
      activeBackend !== 'webgpu-mesh' &&
      activeBackend !== 'local-ws' &&
      !target.arcfaceEmbedding;

    if (!target.landmarks || !target.bodyCutoutUrl || needArcface) {
      preparePersona(target, needArcface);
    } else {
      Promise.all([
        loadImageElement(target.imageUrl),
        target.bodyCutoutUrl ? loadImageElement(target.bodyCutoutUrl).catch(() => null) : Promise.resolve(null),
      ])
        .then(([img, cutoutImg]) => {
          if (target.landmarks) {
            rendererRef.current?.setSourcePersona(img, target.landmarks);
            baseSwapRendererRef.current?.setSourcePersona(img, target.landmarks);
            anchorEngineRef.current?.setSourceAnchor(img, target.landmarks, cutoutImg);
          }
          if (localBridge.isConnected()) {
            localBridge.sendSourcePersona(target.imageUrl);
          }
        })
        .catch(() => undefined);
    }

    if (target.traits && baseClips.length > 0) {
      const matched = findBestBaseClip(target.traits, baseClips);
      if (matched && !target.matchedBaseClipId) {
        setActiveBaseClipId(matched.clip.id);
      }
    }
  }, [engineReady, selectedPersonaId, personas, activeBackend, preparePersona, baseClips]);

  // Clean Feed ESC & cursor idle fade
  useEffect(() => {
    if (!isCleanFeed) return;
    let hideTimer: number | undefined;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsCleanFeed(false);
    };
    const onMove = () => {
      setCleanCursorActive(true);
      if (hideTimer) window.clearTimeout(hideTimer);
      hideTimer = window.setTimeout(() => setCleanCursorActive(false), 2000);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('mousemove', onMove);
    onMove();
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('mousemove', onMove);
      if (hideTimer) window.clearTimeout(hideTimer);
    };
  }, [isCleanFeed]);

  // Main real-time render loop (Live Camera Swap & Live Human Anchor)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let cancelled = false;
    let rafId = 0;

    const renderer = new WebGLSwapRenderer(canvas);
    rendererRef.current = renderer;

    const baseSwapCanvas = document.createElement('canvas');
    baseSwapCanvas.width = 1280;
    baseSwapCanvas.height = 720;
    baseSwapCanvasRef.current = baseSwapCanvas;
    const baseSwapRenderer = new WebGLSwapRenderer(baseSwapCanvas);
    baseSwapRendererRef.current = baseSwapRenderer;

    const anchorEngine = new LiveHumanAnchorEngine(1280, 720);
    anchorEngineRef.current = anchorEngine;

    const audioAnalyzer = new AudioLipSyncAnalyzer();
    audioLipSyncRef.current = audioAnalyzer;

    Promise.all([
      tracker.ensureVideoReady(),
      tracker.ensureAvatarFaceReady(),
      tracker.ensurePoseVideoReady(),
      tracker.ensureVideoSegmenterReady(),
    ])
      .then(() => {
        if (!cancelled) setEngineReady(true);
      })
      .catch((err) => {
        if (!cancelled) {
          setNoticeBanner(
            err instanceof Error
              ? `Face tracker initialization failed: ${err.message}`
              : 'Unable to initialize MediaPipe trackers.'
          );
        }
      });

    let lastVideoTime = -1;
    let lastBaseVideoTime = -1;
    let lastDetection: FaceDetectionResult | null = null;
    let lastBaseLandmarks: NormalizedPoint[] | null = null;
    let lastPose: PoseTrackingResult | null = null;
    let lastSegMask: HTMLCanvasElement | null = null;
    let lastLoopMs = performance.now();
    let fpsFrames = 0;
    let fpsClock = performance.now();
    let lastTelemetryClock = 0;
    let neuralBusy = false;
    let latestNeuralCanvas: HTMLCanvasElement | null = null;
    let baseNeuralBusy = false;
    let latestBaseNeuralCanvas: HTMLCanvasElement | null = null;

    const loop = (now: number) => {
      if (cancelled) return;
      const dt = Math.min(0.08, Math.max(0.004, (now - lastLoopMs) / 1000));
      lastLoopMs = now;

      const tStart = performance.now();
      const cal = calibrationRef.current;
      const mode = swapModeRef.current;
      const bgMode = bodyBgModeRef.current;
      const backend = backendRef.current;
      const mir = mirrorRef.current;
      const split = splitRatioRef.current;
      const enabled = swapEnabledRef.current;
      const activePersona = selectedPersonaRef.current;

      const audioLip = audioAnalyzer.sample(cal.micGain, cal.noiseGate, cal.lipResponsiveness);
      const vid = videoRef.current;
      const hasVideoFrame = Boolean(vid && vid.readyState >= 2 && vid.videoWidth > 0);
      const baseVid = baseVideoRef.current;
      const hasLivingBase = Boolean(
        activeBaseClipIdRef.current && baseVid && baseVid.readyState >= 2 && baseVid.videoWidth > 0
      );

      if (hasVideoFrame && vid) {
        const vidTime = vid.currentTime;
        if (vidTime !== lastVideoTime) {
          lastVideoTime = vidTime;
          const det = tracker.detectVideoFrame(vid, now);
          if (det) {
            const smoothLandmarks = faceFilterRef.current.filterLandmarks(
              det.landmarks,
              now,
              cal.headSmoothing
            );
            lastDetection = { ...det, landmarks: smoothLandmarks };
          } else {
            lastDetection = null;
          }

          if (mode === 'live-anchor' && !hasLivingBase) {
            const rawPose = tracker.detectPoseVideoFrame(vid, now);
            if (rawPose) {
              const filteredPose = poseFilterRef.current.filterLandmarks(
                rawPose.landmarks,
                now,
                cal.headSmoothing
              );
              lastPose = {
                landmarks: filteredPose.map((pt, idx) => ({
                  ...pt,
                  visibility: rawPose.landmarks[idx]?.visibility,
                })),
                worldLandmarks: rawPose.worldLandmarks,
              };
            }
          } else if (mode === 'live-swap' && bgMode !== 'original') {
            lastSegMask = tracker.segmentVideoFrame(vid, now);
          }
        }
      }

      const mouthOpen = computeCombinedMouthOpen(lastDetection, audioLip, cal);

      if (mode === 'live-anchor') {
        if (hasLivingBase && baseVid) {
          const outW = 1280;
          const outH = 720;
          if (canvas.width !== outW || canvas.height !== outH) {
            canvas.width = outW;
            canvas.height = outH;
            anchorEngine.resize(outW, outH);
          }
          if (
            baseSwapCanvas.width !== baseVid.videoWidth ||
            baseSwapCanvas.height !== baseVid.videoHeight
          ) {
            baseSwapCanvas.width = baseVid.videoWidth;
            baseSwapCanvas.height = baseVid.videoHeight;
          }

          if (baseVid.currentTime !== lastBaseVideoTime) {
            lastBaseVideoTime = baseVid.currentTime;
            const rawBaseLm = tracker.detectAvatarFaceFrame(baseVid, now);
            if (rawBaseLm) {
              lastBaseLandmarks = baseFaceFilterRef.current.filterLandmarks(
                rawBaseLm,
                now,
                0.76
              );
            }
          }

          // Adapt target identity face onto living streamer/video-call frame
          let swappedLivingFrame: HTMLVideoElement | HTMLCanvasElement = baseVid;
          if (activePersona && activePersona.landmarks && enabled) {
            if (backend === 'local-ws' && localBridge.isConnected()) {
              const remoteImg = localBridge.pushFrameAndGetLatest(baseVid);
              if (remoteImg) {
                baseSwapRenderer.renderExternalSwappedCanvas({
                  rawVideoSource: baseVid,
                  swappedSource: remoteImg,
                  mirror: false,
                  mirrorExternal: false,
                  splitRatio: 0,
                  swapEnabled: true,
                });
                swappedLivingFrame = baseSwapCanvas;
              } else if (lastBaseLandmarks) {
                baseSwapRenderer.renderMeshSwapFrame({
                  videoSource: baseVid,
                  landmarks: lastBaseLandmarks,
                  blendshapes: {},
                  calibration: { ...cal, mouthPassthrough: 0 },
                  mirror: false,
                  splitRatio: 0,
                  swapEnabled: true,
                  mouthOpen: 0,
                });
                swappedLivingFrame = baseSwapCanvas;
              }
            } else if (
              backend !== 'webgpu-mesh' &&
              backend !== 'local-ws' &&
              lastBaseLandmarks &&
              activePersona.arcfaceEmbedding
            ) {
              if (!baseNeuralBusy) {
                baseNeuralBusy = true;
                onnxEngine
                  .runSwapFrame({
                    modelId: backend.replace(/-/g, '_'),
                    videoSource: baseVid,
                    targetWidth: baseSwapCanvas.width,
                    targetHeight: baseSwapCanvas.height,
                    landmarks: lastBaseLandmarks,
                    sourceEmbedding: activePersona.arcfaceEmbedding,
                    calibration: { ...cal, mouthPassthrough: 0 },
                    mirror: false,
                    mouthOpen: 0,
                  })
                  .then((outCanvas) => {
                    latestBaseNeuralCanvas = outCanvas;
                    baseNeuralBusy = false;
                  })
                  .catch(() => {
                    baseNeuralBusy = false;
                  });
              }

              if (latestBaseNeuralCanvas) {
                baseSwapRenderer.renderExternalSwappedCanvas({
                  rawVideoSource: baseVid,
                  swappedSource: latestBaseNeuralCanvas,
                  mirror: false,
                  mirrorExternal: false,
                  splitRatio: 0,
                  swapEnabled: true,
                });
                swappedLivingFrame = baseSwapCanvas;
              } else {
                baseSwapRenderer.renderMeshSwapFrame({
                  videoSource: baseVid,
                  landmarks: lastBaseLandmarks,
                  blendshapes: {},
                  calibration: { ...cal, mouthPassthrough: 0 },
                  mirror: false,
                  splitRatio: 0,
                  swapEnabled: true,
                  mouthOpen: 0,
                });
                swappedLivingFrame = baseSwapCanvas;
              }
            } else if (lastBaseLandmarks) {
              baseSwapRenderer.renderMeshSwapFrame({
                videoSource: baseVid,
                landmarks: lastBaseLandmarks,
                blendshapes: {},
                calibration: { ...cal, mouthPassthrough: 0 },
                mirror: false,
                splitRatio: 0,
                swapEnabled: true,
                mouthOpen: 0,
              });
              swappedLivingFrame = baseSwapCanvas;
            }
          }

          const anchorStats = anchorEngine.renderLivingVideoFrame({
            baseFrame: swappedLivingFrame,
            baseFaceLandmarks: lastBaseLandmarks,
            driverFace: lastDetection,
            audioLip,
            calibration: cal,
            expression: broadcastExprRef.current,
            mirror: mir,
            nowMs: now,
            dt,
          });

          renderer.renderExternalSwappedCanvas({
            rawVideoSource: hasVideoFrame && vid ? vid : baseVid,
            swappedSource: anchorEngine.canvas,
            mirror: mir,
            mirrorExternal: false,
            splitRatio: split,
            swapEnabled: true,
            backgroundMode: 'original',
          });

          if (now - lastTelemetryClock >= 80) {
            lastTelemetryClock = now;
            setTelemetry({
              micActive: audioLip.active,
              voiceLevel: audioLip.volume,
              speaking: audioLip.speaking,
              aa: audioLip.aa,
              oh: audioLip.oh,
              ih: audioLip.ih,
              mouthOpen: anchorStats.mouthOpen,
              blinkL: anchorStats.blinkL,
              blinkR: anchorStats.blinkR,
            });
          }
        } else if (activePersona && activePersona.landmarks) {
          const outW = hasVideoFrame && vid ? vid.videoWidth : 1280;
          const outH = hasVideoFrame && vid ? vid.videoHeight : 720;
          if (canvas.width !== outW || canvas.height !== outH) {
            canvas.width = outW;
            canvas.height = outH;
            anchorEngine.resize(outW, outH);
          }

          const anchorStats = anchorEngine.renderFrame({
            face: hasVideoFrame ? lastDetection : null,
            pose: hasVideoFrame ? lastPose : null,
            audioLip,
            calibration: cal,
            backgroundMode: bgMode,
            expression: broadcastExprRef.current,
            mirror: mir,
            nowMs: now,
            dt,
          });
          renderer.renderExternalSwappedCanvas({
            rawVideoSource: hasVideoFrame && vid ? vid : anchorEngine.canvas,
            swappedSource: anchorEngine.canvas,
            mirror: mir,
            mirrorExternal: false,
            splitRatio: hasVideoFrame ? split : 0,
            swapEnabled: true,
            backgroundMode: 'original',
          });

          if (now - lastTelemetryClock >= 80) {
            lastTelemetryClock = now;
            setTelemetry({
              micActive: audioLip.active,
              voiceLevel: audioLip.volume,
              speaking: audioLip.speaking,
              aa: audioLip.aa,
              oh: audioLip.oh,
              ih: audioLip.ih,
              mouthOpen: anchorStats.mouthOpen,
              blinkL: anchorStats.blinkL,
              blinkR: anchorStats.blinkR,
            });
          }
        } else if (hasVideoFrame && vid) {
          if (canvas.width !== vid.videoWidth || canvas.height !== vid.videoHeight) {
            canvas.width = vid.videoWidth;
            canvas.height = vid.videoHeight;
          }
          renderer.renderPassthroughFrame({
            videoSource: vid,
            mirror: mir,
            backgroundMode: bgMode,
            segMaskSource: lastSegMask,
          });
        }
      } else if (hasVideoFrame && vid) {
        if (canvas.width !== vid.videoWidth || canvas.height !== vid.videoHeight) {
          canvas.width = vid.videoWidth;
          canvas.height = vid.videoHeight;
          anchorEngine.resize(vid.videoWidth, vid.videoHeight);
        }

        // Live Camera Face Swap mode (sit / stand / walk around on camera)
        if (!activePersona || !activePersona.landmarks || !enabled) {
          renderer.renderPassthroughFrame({
            videoSource: vid,
            mirror: mir,
            backgroundMode: bgMode,
            segMaskSource: lastSegMask,
          });
        } else if (backend === 'local-ws' && localBridge.isConnected()) {
          const remoteImg = localBridge.pushFrameAndGetLatest(vid);
          if (remoteImg) {
            renderer.renderExternalSwappedCanvas({
              rawVideoSource: vid,
              swappedSource: remoteImg,
              mirror: mir,
              mirrorExternal: mir,
              splitRatio: split,
              swapEnabled: enabled,
              backgroundMode: bgMode,
              segMaskSource: lastSegMask,
            });
          } else {
            renderer.renderMeshSwapFrame({
              videoSource: vid,
              landmarks: lastDetection?.landmarks ?? null,
              blendshapes: lastDetection?.blendshapes ?? {},
              calibration: cal,
              mirror: mir,
              splitRatio: split,
              swapEnabled: enabled,
              mouthOpen,
              backgroundMode: bgMode,
              segMaskSource: lastSegMask,
            });
          }
        } else if (
          backend !== 'webgpu-mesh' &&
          backend !== 'local-ws' &&
          lastDetection?.landmarks &&
          activePersona.arcfaceEmbedding
        ) {
          if (!neuralBusy) {
            neuralBusy = true;
            onnxEngine
              .runSwapFrame({
                modelId: backend.replace(/-/g, '_'),
                videoSource: vid,
                targetWidth: canvas.width,
                targetHeight: canvas.height,
                landmarks: lastDetection.landmarks,
                sourceEmbedding: activePersona.arcfaceEmbedding,
                calibration: cal,
                mirror: mir,
                mouthOpen,
              })
              .then((outCanvas) => {
                latestNeuralCanvas = outCanvas;
                neuralBusy = false;
              })
              .catch(() => {
                neuralBusy = false;
              });
          }

          if (latestNeuralCanvas) {
            renderer.renderExternalSwappedCanvas({
              rawVideoSource: vid,
              swappedSource: latestNeuralCanvas,
              mirror: mir,
              mirrorExternal: false,
              splitRatio: split,
              swapEnabled: enabled,
              backgroundMode: bgMode,
              segMaskSource: lastSegMask,
            });
          } else {
            renderer.renderMeshSwapFrame({
              videoSource: vid,
              landmarks: lastDetection.landmarks,
              blendshapes: lastDetection.blendshapes,
              calibration: cal,
              mirror: mir,
              splitRatio: split,
              swapEnabled: enabled,
              mouthOpen,
              backgroundMode: bgMode,
              segMaskSource: lastSegMask,
            });
          }
        } else {
          renderer.renderMeshSwapFrame({
            videoSource: vid,
            landmarks: lastDetection?.landmarks ?? null,
            blendshapes: lastDetection?.blendshapes ?? {},
            calibration: cal,
            mirror: mir,
            splitRatio: split,
            swapEnabled: enabled,
            mouthOpen,
            backgroundMode: bgMode,
            segMaskSource: lastSegMask,
          });
        }

        if (now - lastTelemetryClock >= 80) {
          lastTelemetryClock = now;
          setTelemetry({
            micActive: audioLip.active,
            voiceLevel: audioLip.volume,
            speaking: audioLip.speaking,
            aa: audioLip.aa,
            oh: audioLip.oh,
            ih: audioLip.ih,
            mouthOpen,
            blinkL: lastDetection?.blendshapes.eyeBlinkLeft ?? 0,
            blinkR: lastDetection?.blendshapes.eyeBlinkRight ?? 0,
          });
        }
      }

      const elapsed = performance.now() - tStart;
      fpsFrames++;
      if (now - fpsClock >= 500) {
        const fps = Math.round((fpsFrames * 1000) / (now - fpsClock));
        if (!cancelled) {
          setMetrics({
            fps,
            frameTimeMs: Math.round(elapsed * 10) / 10,
            trackingDetected: Boolean(lastDetection),
            poseDetected: Boolean(lastPose || hasLivingBase),
            handsDetected: 0,
            activeBackendLabel:
              mode === 'live-anchor'
                ? hasLivingBase
                  ? backend === 'local-ws'
                    ? 'Living Body + RTX GPU'
                    : backend === 'webgpu-mesh'
                      ? 'Living Streamer Body'
                      : `Living Body + ${backend.split('-')[0].toUpperCase()}`
                  : 'Portrait Anchor'
                : backend === 'webgpu-mesh'
                  ? 'WebGL Studio Blend'
                  : backend === 'local-ws'
                    ? 'Local GPU Bridge'
                    : backend.toUpperCase(),
            resolutionLabel: `${canvas.width}×${canvas.height}`,
            executionDevice:
              backend === 'local-ws'
                ? 'Local GPU'
                : backend === 'webgpu-mesh'
                  ? 'WebGL2'
                  : onnxEngine.getExecutionDevice(),
          });
          fpsFrames = 0;
          fpsClock = now;
        }
      }

      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      audioAnalyzer.stop();
    };
  }, []);

  useEffect(() => {
    if (!isRecording) return;
    const id = window.setInterval(() => {
      setRecordSeconds(Math.floor((Date.now() - recordStartRef.current) / 1000));
    }, 500);
    return () => window.clearInterval(id);
  }, [isRecording]);

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const stopWebcam = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  };

  const startWebcam = async (resOverride?: '720p' | '1080p') => {
    const resChoice = resOverride ?? webcamRes;
    setNoticeBanner(null);
    stopWebcam();
    faceFilterRef.current.reset();
    poseFilterRef.current.reset();

    if (!navigator.mediaDevices?.getUserMedia) {
      setNoticeBanner('Camera API unavailable here. Upload a Video Clip to drive the stream.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: resChoice === '1080p' ? 1920 : 1280 },
          height: { ideal: resChoice === '1080p' ? 1080 : 720 },
          frameRate: { ideal: 60, min: 24 },
          facingMode: 'user',
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.loop = false;
        await videoRef.current.play();
      }
      setInputMode('webcam');
      setCameraActive(true);
    } catch (err) {
      setCameraActive(false);
      setNoticeBanner(
        err instanceof Error
          ? `Camera unavailable (${err.message}). Load a Video Clip or grant webcam permission.`
          : 'Camera permission denied.'
      );
    }
  };

  const handleUploadVideoFile = (file: File) => {
    stopWebcam();
    faceFilterRef.current.reset();
    poseFilterRef.current.reset();
    const url = URL.createObjectURL(file);
    if (videoRef.current) {
      videoRef.current.srcObject = null;
      videoRef.current.src = url;
      videoRef.current.loop = true;
      videoRef.current.muted = true;
      videoRef.current.play().catch(() => undefined);
    }
    setInputMode('video');
    setCameraActive(true);
  };

  const analyzePersonaTraits = useCallback(
    async (persona: PersonaProfile) => {
      if (!hasGeminiKey) return;
      setAnalyzingId(persona.id);
      try {
        const imageDataUrl = await toDataUrl(persona.imageUrl);
        const res = await fetch('/api/personas/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ imageDataUrl }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `Analyze failed (${res.status})`);
        const traits = data.traits as PersonaTraitProfile;
        const bestMatch = findBestBaseClip(traits, baseClipsRef.current);

        setPersonas((prev) =>
          prev.map((p) =>
            p.id === persona.id
              ? {
                  ...p,
                  traits,
                  matchedBaseClipId: bestMatch?.clip.id ?? p.matchedBaseClipId,
                }
              : p
          )
        );

        if (bestMatch) {
          setActiveBaseClipId(bestMatch.clip.id);
        }
        if (traits.recommendedCalibration) {
          setCalibration((prev) => ({ ...prev, ...traits.recommendedCalibration }));
        }
      } catch (err) {
        setNoticeBanner(
          err instanceof Error ? err.message : 'Unable to run AI physique & lighting scan.'
        );
      } finally {
        setAnalyzingId((cur) => (cur === persona.id ? null : cur));
      }
    },
    [hasGeminiKey]
  );

  const handleSaveBaseClip = async (
    clip: BaseHumanClip,
    blob: Blob,
    activate: boolean
  ) => {
    await saveBaseClip(clip, blob);
    const updated = await listBaseClips();
    setBaseClips(updated);
    if (activate) {
      setActiveBaseClipId(clip.id);
      setSwapMode('live-anchor');
    }
  };

  const handleDeleteBaseClip = async (id: string) => {
    await deleteBaseClip(id);
    const updated = await listBaseClips();
    setBaseClips(updated);
    if (activeBaseClipId === id) {
      setActiveBaseClipId(updated[0]?.id ?? null);
    }
  };

  const handleAiAutoTune = async () => {
    const active = personas.find((p) => p.id === selectedPersonaId);
    if (!active) return;
    setAiDirectorLoading(true);
    setNoticeBanner(null);
    try {
      const targetDataUrl = await toDataUrl(active.imageUrl);
      let webcamDataUrl: string | undefined;
      const vid =
        swapMode === 'live-anchor' && activeBaseClipId && baseVideoRef.current?.readyState && baseVideoRef.current.readyState >= 2
          ? baseVideoRef.current
          : videoRef.current;
      if (vid && vid.readyState >= 2 && vid.videoWidth > 0) {
        const c = document.createElement('canvas');
        c.width = 640;
        c.height = 360;
        const ctx = c.getContext('2d')!;
        ctx.drawImage(vid, 0, 0, 640, 360);
        webcamDataUrl = c.toDataURL('image/jpeg', 0.85);
      }

      const res = await fetch('/api/studio/ai-director', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ targetDataUrl, webcamDataUrl }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `AI Auto-Tune failed (${res.status})`);
      if (data.calibration) {
        setCalibration((prev) => ({ ...prev, ...data.calibration }));
      }
      if (data.directorNote) {
        setAiDirectorNote(data.directorNote);
      }
    } catch (err) {
      setNoticeBanner(
        err instanceof Error ? err.message : 'Unable to run AI lighting & fit calibration.'
      );
    } finally {
      setAiDirectorLoading(false);
    }
  };

  const handleUploadPersona = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result !== 'string') return;
      const newPersona: PersonaProfile = {
        id: `upload-${Date.now()}`,
        name: file.name.replace(/\.[^.]+$/, '').slice(0, 28) || 'Target Human',
        tag: 'Uploaded Human',
        imageUrl: reader.result,
        sourceType: 'upload',
        createdAt: Date.now(),
      };
      setPersonas((prev) => [newPersona, ...prev]);
      setSelectedPersonaId(newPersona.id);
      if (hasGeminiKey) {
        analyzePersonaTraits(newPersona);
      }
    };
    reader.readAsDataURL(file);
  };

  const toggleMicLipSync = async () => {
    const analyzer = audioLipSyncRef.current;
    if (!analyzer) return;
    if (micLipSyncOn) {
      analyzer.stop();
      setMicLipSyncOn(false);
      return;
    }
    try {
      await analyzer.start();
      setMicLipSyncOn(true);
    } catch (err) {
      setNoticeBanner(
        err instanceof Error
          ? `Microphone unavailable (${err.message}). Using camera lip tracking.`
          : 'Microphone access denied.'
      );
    }
  };

  const handleGeneratedPersona = (name: string, imageUrl: string, tier: 'fast' | 'pro') => {
    const newPersona: PersonaProfile = {
      id: `gemini-${Date.now()}`,
      name,
      tag: tier === 'pro' ? 'Gemini Pro 2K' : 'Studio Portrait',
      imageUrl,
      sourceType: 'gemini',
      createdAt: Date.now(),
    };
    setPersonas((prev) => [newPersona, ...prev]);
    setSelectedPersonaId(newPersona.id);
    if (hasGeminiKey) {
      analyzePersonaTraits(newPersona);
    }
  };

  const handleDeletePersona = (id: string) => {
    setPersonas((prev) => {
      const next = prev.filter((p) => p.id !== id);
      if (selectedPersonaId === id) {
        setSelectedPersonaId(next.length > 0 ? next[0].id : null);
      }
      return next;
    });
  };

  const handleSelectBackend = (backend: EngineBackend) => {
    if (backend !== 'webgpu-mesh' && backend !== 'local-ws') {
      const modelId = backend.replace(/-/g, '_');
      if (!modelStatuses.w600k_r50?.cached || !modelStatuses[modelId]?.cached) {
        setNoticeBanner(
          `Download ${modelId}.onnx and w600k_r50.onnx in Model Engine to activate neural inference.`
        );
        return;
      }
    }
    if (backend === 'local-ws' && !wsConnected) {
      setNoticeBanner('Connect your GPU worker in Model Engine before switching to GPU Bridge.');
      return;
    }
    setActiveBackend(backend);
    setNoticeBanner(null);
  };

  const handleDownloadModel = async (modelId: string) => {
    const model = MODEL_CATALOG.find((m) => m.id === modelId);
    if (!model) return;
    setModelStatuses((prev) => ({
      ...prev,
      [modelId]: { cached: false, loading: true, progress: 0 },
    }));
    try {
      await onnxEngine.downloadAndCacheModel(model, (progress) => {
        setModelStatuses((prev) => ({
          ...prev,
          [modelId]: { cached: false, loading: true, progress },
        }));
      });
      const updated = await listCachedWeights();
      setModelStatuses(updated);
    } catch (err) {
      setModelStatuses((prev) => ({
        ...prev,
        [modelId]: {
          cached: false,
          loading: false,
          progress: 0,
          error: err instanceof Error ? err.message : 'Download failed',
        },
      }));
    }
  };

  const handleUploadLocalModel = async (modelId: string, file: File) => {
    setModelStatuses((prev) => ({
      ...prev,
      [modelId]: { cached: false, loading: true, progress: 0.5 },
    }));
    try {
      await onnxEngine.saveLocalModelFile(modelId, file);
      const updated = await listCachedWeights();
      setModelStatuses(updated);
    } catch (err) {
      setModelStatuses((prev) => ({
        ...prev,
        [modelId]: {
          cached: false,
          loading: false,
          progress: 0,
          error: err instanceof Error ? err.message : 'Failed to load ONNX file',
        },
      }));
    }
  };

  const handleDeleteModel = async (modelId: string) => {
    await deleteCachedWeight(modelId);
    onnxEngine.invalidateCacheFlag(modelId);
    if (activeBackend.replace(/-/g, '_') === modelId) {
      setActiveBackend('webgpu-mesh');
    }
    const updated = await listCachedWeights();
    setModelStatuses(updated);
  };

  const activePersonaObj = personas.find((p) => p.id === selectedPersonaId);

  const toggleRecording = () => {
    if (isRecording) {
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
      return;
    }

    const canvas = canvasRef.current;
    if (!canvas) return;
    try {
      const stream = canvas.captureStream(60);
      const preferredTypes = [
        'video/webm;codecs=vp9',
        'video/webm;codecs=vp8',
        'video/webm',
        'video/mp4',
      ];
      const mimeType =
        preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) || '';
      const recorder = new MediaRecorder(
        stream,
        mimeType ? { mimeType, videoBitsPerSecond: 6_000_000 } : undefined
      );
      recordChunksRef.current = [];
      recordStartRef.current = Date.now();
      setRecordSeconds(0);

      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) recordChunksRef.current.push(evt.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(recordChunksRef.current, { type: mimeType || 'video/webm' });
        const url = URL.createObjectURL(blob);
        const durationSec = Math.max(1, Math.round((Date.now() - recordStartRef.current) / 1000));
        setRecordedClips((prev) => [
          {
            id: `${Date.now()}`,
            blobUrl: url,
            mimeType: blob.type,
            durationSec,
            sizeBytes: blob.size,
            createdAt: Date.now(),
          },
          ...prev,
        ]);
      };
      recorder.start(250);
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
    } catch {
      setNoticeBanner('Recording unsupported in this browser context.');
    }
  };

  const handleCaptureSnapshot = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dataUrl = canvas.toDataURL('image/png');
    setSnapshots((prev) => [
      {
        id: `${Date.now()}`,
        dataUrl,
        personaName: activePersonaObj?.name ?? 'Live Stream',
        refined: false,
        createdAt: Date.now(),
      },
      ...prev,
    ]);
  };

  const handleRefineSnapshot = async (snap: SnapshotItem) => {
    setRefiningSnapId(snap.id);
    setNoticeBanner(null);
    try {
      const res = await fetch('/api/snapshots/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ imageDataUrl: snap.dataUrl }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Refine failed (${res.status})`);
      setSnapshots((prev) =>
        prev.map((s) => (s.id === snap.id ? { ...s, dataUrl: data.imageUrl, refined: true } : s))
      );
    } catch (err) {
      setNoticeBanner(err instanceof Error ? err.message : 'Unable to polish snapshot.');
    } finally {
      setRefiningSnapId(null);
    }
  };

  const handlePoseTransferSnapshot = async (snap: SnapshotItem) => {
    if (!activePersonaObj) return;
    setRefiningSnapId(snap.id);
    setNoticeBanner(null);
    try {
      const vid = videoRef.current;
      let poseDataUrl = snap.dataUrl;
      if (vid && vid.readyState >= 2 && vid.videoWidth > 0) {
        const c = document.createElement('canvas');
        c.width = vid.videoWidth;
        c.height = vid.videoHeight;
        const ctx = c.getContext('2d')!;
        if (mirror) {
          ctx.translate(c.width, 0);
          ctx.scale(-1, 1);
        }
        ctx.drawImage(vid, 0, 0, c.width, c.height);
        poseDataUrl = c.toDataURL('image/jpeg', 0.9);
      }

      const targetDataUrl = await toDataUrl(activePersonaObj.imageUrl);
      const res = await fetch('/api/personas/pose-transfer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ poseDataUrl, targetDataUrl }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `AI Body Render failed (${res.status})`);
      setSnapshots((prev) =>
        prev.map((s) =>
          s.id === snap.id
            ? { ...s, dataUrl: data.imageUrl, personaName: `${activePersonaObj.name} · Pose`, refined: true }
            : s
        )
      );
    } catch (err) {
      setNoticeBanner(err instanceof Error ? err.message : 'Unable to render AI pose.');
    } finally {
      setRefiningSnapId(null);
    }
  };

  const handleQuickNeuralActivate = () => {
    const hasArcface = Boolean(modelStatuses.w600k_r50?.cached);
    const hasInswapper = Boolean(modelStatuses.inswapper_128_fp16?.cached);
    const hasHyper = Boolean(modelStatuses.hyperswap_1c_256?.cached);

    if (hasArcface && hasHyper) {
      setActiveBackend('hyperswap-1c-256');
      return;
    }
    if (hasArcface && hasInswapper) {
      setActiveBackend('inswapper-128-fp16');
      return;
    }
    setPendingNeuralActivate(true);
    setShowEngineModal(true);
    if (!hasArcface && !modelStatuses.w600k_r50?.loading) {
      handleDownloadModel('w600k_r50');
    }
    if (!hasInswapper && !modelStatuses.inswapper_128_fp16?.loading) {
      handleDownloadModel('inswapper_128_fp16');
    }
  };

  const supportsPip =
    typeof window !== 'undefined' && 'documentPictureInPicture' in window;

  const openPipFeed = async () => {
    const canvas = canvasRef.current;
    if (!canvas || !supportsPip) return;
    try {
      const pipWin = await (
        window as unknown as {
          documentPictureInPicture: { requestWindow: (opts: { width: number; height: number }) => Promise<Window> };
        }
      ).documentPictureInPicture.requestWindow({ width: 960, height: 540 });
      pipWin.document.body.style.margin = '0';
      pipWin.document.body.style.background = '#090A0F';
      pipWin.document.body.style.display = 'flex';
      pipWin.document.body.style.alignItems = 'center';
      pipWin.document.body.style.justifyContent = 'center';
      const vid = pipWin.document.createElement('video');
      vid.autoplay = true;
      vid.muted = true;
      vid.playsInline = true;
      vid.style.width = '100%';
      vid.style.height = '100%';
      vid.style.objectFit = 'contain';
      vid.srcObject = canvas.captureStream(60);
      pipWin.document.body.appendChild(vid);
    } catch {
      setIsCleanFeed(true);
    }
  };

  const updateSplitFromPointer = (clientX: number) => {
    const rect = stageContainerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const ratio = Math.min(0.95, Math.max(0.05, (clientX - rect.left) / rect.width));
    setSplitRatio(ratio);
  };

  const handleNavSection = (section: StudioPanelTarget) => {
    setActiveSection(section);
    if (section === 'engine') setShowEngineModal(true);
    if (section === 'forge') setShowForgeModal(true);
    if (section === 'obs') setShowObsModal(true);
  };

  const activeBaseClipObj = baseClips.find((c) => c.id === activeBaseClipId);

  const showStagePlaceholder =
    !cameraActive &&
    !(
      swapMode === 'live-anchor' &&
      (activePersonaObj?.landmarks || activeBaseClipUrl)
    );

  return (
    <div className="min-h-screen bg-[#090A0F] text-[#F4F6FB] flex flex-col">
      <video ref={videoRef} playsInline muted className="hidden" />
      <video ref={baseVideoRef} playsInline muted loop className="hidden" />
      <input
        ref={videoFileInputRef}
        type="file"
        accept="video/mp4,video/webm,video/quicktime"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUploadVideoFile(f);
          e.target.value = '';
        }}
      />
      <input
        ref={quickUploadInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleUploadPersona(f);
          e.target.value = '';
        }}
      />

      {!isCleanFeed && (
        <TopBar
          activeSection={activeSection}
          onSelectSection={handleNavSection}
          onEnterCleanFeed={() => setIsCleanFeed(true)}
        />
      )}

      <div className="flex-1 flex flex-col lg:flex-row min-h-0">
        {!isCleanFeed && (
          <IdentityDock
            personas={personas}
            selectedId={selectedPersonaId}
            extractingId={extractingId}
            analyzingId={analyzingId}
            hasGeminiKey={hasGeminiKey}
            activeBaseClipName={activeBaseClipObj?.name ?? null}
            onSelectPersona={(id) => setSelectedPersonaId(id)}
            onUploadPersona={handleUploadPersona}
            onDeletePersona={handleDeletePersona}
            onAnalyzePersona={analyzePersonaTraits}
            onOpenBaseModal={() => setShowBaseModal(true)}
            onOpenForge={() => setShowForgeModal(true)}
          />
        )}

        <main
          className={
            isCleanFeed
              ? 'fixed inset-0 z-50 bg-[#090A0F] flex items-center justify-center overflow-hidden'
              : 'flex-1 min-w-0 bg-[#090A0F] p-4 lg:p-5 flex flex-col gap-4 overflow-y-auto'
          }
        >
          {!isCleanFeed && (
            <>
              {/* Clean Broadcast Toolbar */}
              <div className="flex flex-wrap items-center justify-between gap-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  {/* Live Input Source */}
                  <div className="flex items-center gap-1 p-1 rounded-xl bg-[#131622] border border-white/8">
                    <button
                      type="button"
                      onClick={() => startWebcam()}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                        cameraActive && inputMode === 'webcam'
                          ? 'bg-[#00F0FF] text-[#090A0F]'
                          : 'text-slate-300 hover:text-white'
                      }`}
                    >
                      <Camera className="w-3.5 h-3.5" />
                      Live Camera
                    </button>
                    <button
                      type="button"
                      onClick={() => videoFileInputRef.current?.click()}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                        cameraActive && inputMode === 'video'
                          ? 'bg-[#00F0FF] text-[#090A0F]'
                          : 'text-slate-300 hover:text-white'
                      }`}
                    >
                      <Video className="w-3.5 h-3.5" />
                      Video Clip
                    </button>
                  </div>

                  {/* Pure Real-Human Mode Switcher */}
                  <div className="flex items-center gap-1 p-1 rounded-xl bg-[#131622] border border-white/8">
                    <button
                      type="button"
                      onClick={() => setSwapMode('live-swap')}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                        swapMode === 'live-swap'
                          ? 'bg-white text-[#090A0F]'
                          : 'text-slate-300 hover:text-white'
                      }`}
                    >
                      <User className="w-3.5 h-3.5" />
                      Live Camera Swap
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setSwapMode('live-anchor');
                        if (bodyBgMode === 'original') setBodyBgMode('studio');
                      }}
                      className={`px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                        swapMode === 'live-anchor'
                          ? 'bg-[#00F0FF] text-[#090A0F]'
                          : 'text-slate-300 hover:text-white'
                      }`}
                    >
                      <Radio className="w-3.5 h-3.5" />
                      Live Streamer
                    </button>
                  </div>

                  {swapMode === 'live-anchor' && (
                    <button
                      type="button"
                      onClick={() => setShowBaseModal(true)}
                      className={`px-3 py-1.5 rounded-xl border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition-colors cursor-pointer ${
                        activeBaseClipObj
                          ? 'bg-[#00F0FF]/12 border-[#00F0FF]/55 text-[#00F0FF]'
                          : 'bg-[#131622] border-white/12 text-slate-200 hover:border-[#00F0FF]/50'
                      }`}
                    >
                      <Video className="w-3.5 h-3.5" />
                      {activeBaseClipObj ? `Body: ${activeBaseClipObj.name}` : 'Select Live Body'}
                    </button>
                  )}

                  {/* Studio Background Switcher */}
                  <div className="flex items-center gap-1 p-1 rounded-xl bg-[#131622] border border-white/8">
                    {(
                      [
                        { id: 'original', label: 'Original' },
                        { id: 'studio', label: 'News Studio' },
                        { id: 'chroma-green', label: 'Chroma Green' },
                        { id: 'blurred-room', label: 'Blurred' },
                      ] as Array<{ id: BodyBackgroundMode; label: string }>
                    ).map((bg) => (
                      <button
                        key={bg.id}
                        type="button"
                        onClick={() => setBodyBgMode(bg.id)}
                        className={`px-2.5 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                          bodyBgMode === bg.id
                            ? 'bg-white/15 text-[#00F0FF]'
                            : 'text-slate-400 hover:text-white'
                        }`}
                      >
                        {bg.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Stage Quick Controls */}
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={toggleMicLipSync}
                    className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
                      micLipSyncOn
                        ? 'bg-[#00F0FF]/15 border-[#00F0FF] text-[#00F0FF]'
                        : 'bg-[#131622] border-white/10 text-slate-300 hover:border-white/25'
                    }`}
                  >
                    {micLipSyncOn ? <Mic className="w-3.5 h-3.5" /> : <MicOff className="w-3.5 h-3.5" />}
                    Mic Lip Sync
                  </button>

                  {cameraActive && inputMode === 'webcam' && (
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          const next = webcamRes === '720p' ? '1080p' : '720p';
                          setWebcamRes(next);
                          startWebcam(next);
                        }}
                        className="px-2.5 py-1.5 rounded-lg bg-[#131622] border border-white/10 font-mono text-xs text-slate-200 hover:border-white/25 whitespace-nowrap cursor-pointer tabular-nums"
                      >
                        {webcamRes}
                      </button>
                      <button
                        type="button"
                        onClick={() => setMirror((m) => !m)}
                        className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap cursor-pointer ${
                          mirror
                            ? 'bg-[#131622] border-[#00F0FF]/50 text-[#00F0FF]'
                            : 'bg-[#131622] border-white/10 text-slate-400'
                        }`}
                      >
                        <FlipHorizontal2 className="w-3.5 h-3.5" />
                        Mirror
                      </button>
                    </>
                  )}

                  <button
                    type="button"
                    onClick={() => setSplitEnabled((s) => !s)}
                    className={`px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
                      splitEnabled
                        ? 'bg-[#FF2A85]/15 border-[#FF2A85] text-[#FF85B8]'
                        : 'bg-[#131622] border-white/10 text-slate-200 hover:border-white/25'
                    }`}
                  >
                    <Columns2 className="w-3.5 h-3.5" />
                    Split Compare
                  </button>

                  {(swapMode === 'live-swap' || activeBaseClipObj) && (
                    <button
                      type="button"
                      onClick={() => setSwapEnabled((v) => !v)}
                      className={`px-3 py-1.5 rounded-lg border text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors ${
                        swapEnabled
                          ? 'bg-[#00F0FF]/12 border-[#00F0FF]/60 text-[#00F0FF]'
                          : 'bg-[#131622] border-white/10 text-slate-400'
                      }`}
                    >
                      <Power className="w-3.5 h-3.5" />
                      {swapEnabled ? 'Swap On' : 'Swap Off'}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setShowEngineModal(true)}
                    className="px-3 py-1.5 rounded-lg bg-[#131622] border border-white/10 text-xs font-medium text-slate-200 hover:border-[#00F0FF]/50 hover:text-[#00F0FF] flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                  >
                    <Cpu className="w-3.5 h-3.5" />
                    {metrics.activeBackendLabel}
                  </button>
                </div>
              </div>

              {swapMode === 'live-anchor' && !activeBaseClipObj && (
                <div className="px-4 py-2.5 rounded-xl bg-[#131622] border border-[#00F0FF]/30 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="text-xs text-slate-300 min-w-0">
                    <span className="font-semibold text-white">Upgrade from Still Photo to Living Streamer:</span>{' '}
                    Generate or upload a <span className="text-[#00F0FF] font-medium">6s Real-Human Streamer Loop</span> matching your target&apos;s physique so torso, breathing, and room move naturally while your webcam drives speech &amp; expressions.
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => setShowBaseModal(true)}
                      className="px-3 py-1.5 rounded-lg bg-[#00F0FF] text-[#090A0F] text-xs font-semibold hover:bg-[#3CF5FF] whitespace-nowrap cursor-pointer"
                    >
                      Generate / Load Live Body
                    </button>
                  </div>
                </div>
              )}

              {swapMode === 'live-swap' && activeBackend === 'webgpu-mesh' && (
                <div className="px-4 py-2.5 rounded-xl bg-[#131622] border border-[#00F0FF]/30 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="text-xs text-slate-300 min-w-0">
                    <span className="font-semibold text-white">Neural WebGPU Swap Ready:</span>{' '}
                    Activate <span className="text-[#00F0FF] font-medium">InSwapper 128 / HyperSwap 256</span> for seamless real-skin synthesis when you sit, stand, or walk around on camera.
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={handleQuickNeuralActivate}
                      className="px-3 py-1.5 rounded-lg bg-[#00F0FF] text-[#090A0F] text-xs font-semibold hover:bg-[#3CF5FF] whitespace-nowrap cursor-pointer"
                    >
                      {modelStatuses.w600k_r50?.cached &&
                      (modelStatuses.hyperswap_1c_256?.cached || modelStatuses.inswapper_128_fp16?.cached)
                        ? 'Activate Neural AI Swap'
                        : 'Install Neural Swap'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowEngineModal(true)}
                      className="px-3 py-1.5 rounded-lg border border-white/15 text-xs font-medium text-slate-200 hover:border-white/35 whitespace-nowrap cursor-pointer"
                    >
                      GPU Bridge
                    </button>
                  </div>
                </div>
              )}

              {noticeBanner && (
                <div className="px-4 py-2.5 rounded-xl bg-amber-500/10 border border-amber-500/30 flex items-center justify-between gap-3 text-xs text-amber-200">
                  <div className="flex items-center gap-2 min-w-0">
                    <AlertCircle className="w-4 h-4 shrink-0 text-amber-400" />
                    <span className="truncate">{noticeBanner}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setNoticeBanner(null)}
                    className="text-amber-300 hover:text-white cursor-pointer shrink-0"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            </>
          )}

          {/* 16:9 Real-Time Broadcast Stage */}
          <div
            ref={stageContainerRef}
            onPointerMove={(e) => {
              if (isDraggingSplit) updateSplitFromPointer(e.clientX);
            }}
            onPointerUp={() => setIsDraggingSplit(false)}
            onPointerLeave={() => setIsDraggingSplit(false)}
            className={
              isCleanFeed
                ? 'relative w-full h-full flex items-center justify-center overflow-hidden'
                : 'relative w-full aspect-video max-h-[64vh] rounded-2xl bg-[#0D0F17] border border-white/10 overflow-hidden select-none flex items-center justify-center'
            }
          >
            <canvas ref={canvasRef} className="w-full h-full object-contain block" />

            {!engineReady && (
              <div className="absolute inset-0 bg-[#0D0F17]/90 flex flex-col items-center justify-center gap-3 z-20">
                <div className="w-7 h-7 border-2 border-[#00F0FF] border-t-transparent rounded-full animate-spin" />
                <p className="text-xs text-slate-300">
                  Initializing Face, Pose & Segmentation trackers...
                </p>
              </div>
            )}

            {engineReady && showStagePlaceholder && (
              <div className="absolute inset-0 bg-[#0D0F17]/92 flex flex-col items-center justify-center gap-4 p-6 text-center z-10">
                <div className="max-w-md space-y-2">
                  <h3 className="font-display text-base font-semibold text-white">
                    Real-Human Live Streaming Studio
                  </h3>
                  <p className="text-xs text-slate-400 leading-relaxed">
                    Upload a photo of a real human target identity on the left, then start your Live Camera or load a Video Clip to drive expressions, lip sync, and full movement.
                  </p>
                </div>
                <div className="flex flex-wrap items-center justify-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => quickUploadInputRef.current?.click()}
                    className="px-4 py-2 rounded-lg bg-[#00F0FF] text-[#090A0F] text-xs font-semibold hover:bg-[#3CF5FF] flex items-center gap-1.5 cursor-pointer"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    Upload Target Photo
                  </button>
                  <button
                    type="button"
                    onClick={() => startWebcam()}
                    className="px-4 py-2 rounded-lg bg-[#131622] border border-white/15 text-xs font-medium text-white hover:border-[#00F0FF]/60 flex items-center gap-1.5 cursor-pointer"
                  >
                    <Camera className="w-3.5 h-3.5" />
                    Start Live Camera
                  </button>
                  <button
                    type="button"
                    onClick={() => videoFileInputRef.current?.click()}
                    className="px-4 py-2 rounded-lg bg-[#131622] border border-white/15 text-xs font-medium text-white hover:border-white/35 flex items-center gap-1.5 cursor-pointer"
                  >
                    <Video className="w-3.5 h-3.5" />
                    Load Video Clip
                  </button>
                </div>
              </div>
            )}

            {engineReady && !showStagePlaceholder && !activePersonaObj && !isCleanFeed && (
              <div className="absolute bottom-4 left-1/2 -translate-x-1/2 px-4 py-2 rounded-xl bg-black/80 border border-[#00F0FF]/40 flex items-center gap-3 z-10">
                <span className="text-xs text-slate-200">
                  Camera active — upload a target human photo to begin
                </span>
                <button
                  type="button"
                  onClick={() => quickUploadInputRef.current?.click()}
                  className="px-2.5 py-1 rounded-md bg-[#00F0FF] text-[#090A0F] text-[11px] font-semibold cursor-pointer whitespace-nowrap"
                >
                  Upload Photo
                </button>
              </div>
            )}

            {isCleanFeed && cleanCursorActive && (
              <button
                type="button"
                onClick={() => setIsCleanFeed(false)}
                className="fixed top-4 right-4 z-50 px-3.5 py-2 rounded-lg bg-black/75 border border-white/15 text-xs font-medium text-white hover:border-[#00F0FF] transition-opacity flex items-center gap-2 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
                Exit Clean Feed (Esc)
              </button>
            )}

            {splitEnabled && !isCleanFeed && (
              <>
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-[#FF2A85] pointer-events-none z-10"
                  style={{ left: `${splitRatio * 100}%` }}
                />
                <button
                  type="button"
                  aria-label="Drag split comparison slider"
                  onPointerDown={(e) => {
                    e.currentTarget.setPointerCapture(e.pointerId);
                    setIsDraggingSplit(true);
                    updateSplitFromPointer(e.clientX);
                  }}
                  className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-12 rounded-lg bg-[#090A0F]/90 border border-[#FF2A85] text-[#FF2A85] flex items-center justify-center cursor-ew-resize shadow-lg z-10"
                  style={{ left: `${splitRatio * 100}%` }}
                >
                  <Columns2 className="w-4 h-4" />
                </button>
                <span className="absolute top-3 left-3 text-[11px] font-medium text-white/90 bg-black/60 px-2 py-0.5 rounded pointer-events-none z-10">
                  Original Camera
                </span>
                <span className="absolute top-3 right-3 text-[11px] font-medium text-[#00F0FF] bg-black/60 px-2 py-0.5 rounded pointer-events-none z-10">
                  {swapMode === 'live-anchor' ? 'Live Human Anchor' : 'Target Swapped'}
                </span>
              </>
            )}

            {isRecording && !isCleanFeed && (
              <div className="absolute top-3 left-1/2 -translate-x-1/2 px-3 py-1 rounded-md bg-black/75 border border-[#FF2A85]/60 flex items-center gap-2 pointer-events-none z-10">
                <span className="w-2 h-2 rounded-full bg-[#FF2A85]" />
                <span className="font-mono text-xs text-white tabular-nums">
                  REC {formatDuration(recordSeconds)}
                </span>
              </div>
            )}
          </div>

          {!isCleanFeed && (
            <div className="flex flex-wrap items-center justify-between gap-4 px-4 py-3 rounded-xl bg-[#0D0F17] border border-white/8">
              <div className="flex flex-wrap items-center gap-3 text-xs text-slate-400 font-mono tabular-nums">
                <span className="text-[#00F0FF] font-semibold">{metrics.fps} FPS</span>
                <span aria-hidden="true">·</span>
                <span>{metrics.frameTimeMs} ms</span>
                <span aria-hidden="true">·</span>
                <span>{metrics.executionDevice}</span>
                <span aria-hidden="true">·</span>
                <span>{metrics.resolutionLabel}</span>
                <span aria-hidden="true">·</span>
                <span className={metrics.trackingDetected ? 'text-emerald-400' : 'text-amber-400'}>
                  {metrics.trackingDetected ? 'Face locked' : 'Waiting for face'}
                </span>
                {swapMode === 'live-anchor' && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className={metrics.poseDetected ? 'text-emerald-400' : 'text-slate-400'}>
                      {metrics.poseDetected ? 'Body follow active' : 'Head follow'}
                    </span>
                  </>
                )}
              </div>

              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  onClick={handleCaptureSnapshot}
                  className="px-3.5 py-2 rounded-lg bg-[#131622] border border-white/12 text-xs font-medium text-white hover:border-[#00F0FF]/60 hover:text-[#00F0FF] flex items-center gap-1.5 whitespace-nowrap cursor-pointer transition-colors"
                >
                  <Aperture className="w-3.5 h-3.5" />
                  Snapshot
                </button>
                <button
                  type="button"
                  onClick={toggleRecording}
                  className={`px-4 py-2 rounded-lg text-xs font-semibold flex items-center gap-2 whitespace-nowrap cursor-pointer transition-colors ${
                    isRecording
                      ? 'bg-[#FF2A85] text-white hover:bg-[#FF4997]'
                      : 'bg-[#131622] border border-[#FF2A85]/50 text-[#FF85B8] hover:bg-[#FF2A85]/15'
                  }`}
                >
                  {isRecording ? (
                    <>
                      <Square className="w-3.5 h-3.5 fill-current" />
                      Stop Recording
                    </>
                  ) : (
                    <>
                      <Circle className="w-3.5 h-3.5 fill-[#FF2A85] text-[#FF2A85]" />
                      Record Stream
                    </>
                  )}
                </button>
              </div>
            </div>
          )}

          {!isCleanFeed && (snapshots.length > 0 || recordedClips.length > 0) && (
            <section className="space-y-3">
              <h3 className="text-xs font-semibold text-slate-300">
                Session Captures & Recordings
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3">
                {recordedClips.map((clip) => (
                  <div
                    key={clip.id}
                    className="p-3 rounded-xl bg-[#0D0F17] border border-white/8 flex items-center justify-between gap-3"
                  >
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-white truncate">
                        Stream Recording
                      </div>
                      <div className="text-[11px] font-mono text-slate-400 tabular-nums mt-0.5">
                        {formatDuration(clip.durationSec)} · {(clip.sizeBytes / (1024 * 1024)).toFixed(1)} MB
                      </div>
                    </div>
                    <a
                      href={clip.blobUrl}
                      download={`personalab-stream-${clip.id}.webm`}
                      className="px-3 py-1.5 rounded-lg bg-[#00F0FF] text-[#090A0F] text-xs font-semibold hover:bg-[#3CF5FF] flex items-center gap-1.5 whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Save
                    </a>
                  </div>
                ))}

                {snapshots.map((snap) => (
                  <div
                    key={snap.id}
                    className="p-2.5 rounded-xl bg-[#0D0F17] border border-white/8 flex items-center gap-3"
                  >
                    <img
                      src={snap.dataUrl}
                      alt={snap.personaName}
                      referrerPolicy="no-referrer"
                      className="w-16 h-10 rounded-lg object-cover bg-black shrink-0"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium text-white truncate">
                        {snap.personaName}
                      </div>
                      <div className="text-[11px] text-slate-400">
                        {snap.refined ? 'AI Polished' : 'Raw Capture'}
                      </div>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {!snap.refined && activePersonaObj && (
                        <button
                          type="button"
                          disabled={refiningSnapId === snap.id}
                          onClick={() => handlePoseTransferSnapshot(snap)}
                          title="Render a photorealistic photo of the target human matching your exact posture & gesture"
                          className="px-2.5 py-1.5 rounded-lg border border-[#FF2A85]/45 text-[#FF85B8] text-[11px] font-medium hover:bg-[#FF2A85]/12 disabled:opacity-50 flex items-center gap-1 cursor-pointer whitespace-nowrap"
                        >
                          <User className="w-3 h-3" />
                          {refiningSnapId === snap.id ? 'Rendering...' : 'AI Body Render'}
                        </button>
                      )}
                      {!snap.refined && (
                        <button
                          type="button"
                          disabled={refiningSnapId === snap.id}
                          onClick={() => handleRefineSnapshot(snap)}
                          title="Polish lighting & skin blend via Gemini AI"
                          className="px-2.5 py-1.5 rounded-lg border border-[#00F0FF]/40 text-[#00F0FF] text-[11px] font-medium hover:bg-[#00F0FF]/10 disabled:opacity-50 flex items-center gap-1 cursor-pointer whitespace-nowrap"
                        >
                          <Sparkles className="w-3 h-3" />
                          {refiningSnapId === snap.id ? 'Polishing...' : 'AI Polish'}
                        </button>
                      )}
                      <a
                        href={snap.dataUrl}
                        download={`personalab-snap-${snap.id}.png`}
                        className="p-1.5 rounded-lg bg-[#131622] border border-white/10 text-slate-200 hover:text-[#00F0FF]"
                        title="Download PNG"
                      >
                        <Download className="w-3.5 h-3.5" />
                      </a>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </main>

        {!isCleanFeed && (
          <RealismInspector
            calibration={calibration}
            swapMode={swapMode}
            expression={broadcastExpr}
            telemetry={telemetry}
            micLipSyncOn={micLipSyncOn}
            hasTargetPersona={Boolean(activePersonaObj)}
            hasGeminiKey={hasGeminiKey}
            aiDirectorLoading={aiDirectorLoading}
            aiDirectorNote={aiDirectorNote}
            onToggleMic={toggleMicLipSync}
            onChangeExpression={setBroadcastExpr}
            onAiAutoTune={handleAiAutoTune}
            onChange={setCalibration}
            onReset={() => setCalibration({ ...DEFAULT_CALIBRATION })}
          />
        )}
      </div>

      <ModelEngineModal
        isOpen={showEngineModal}
        activeBackend={activeBackend}
        webgpuSupported={webgpuSupported}
        modelStatuses={modelStatuses}
        wsUrl={wsUrl}
        wsConnected={wsConnected}
        wsConnecting={wsConnecting}
        wsError={wsError}
        onClose={() => {
          setShowEngineModal(false);
          setActiveSection('studio');
        }}
        onSelectBackend={handleSelectBackend}
        onDownloadModel={handleDownloadModel}
        onUploadLocalModel={handleUploadLocalModel}
        onDeleteModel={handleDeleteModel}
        onConnectBridge={(url) => {
          setWsUrl(url);
          setWsError(null);
          setWsConnecting(true);
          localBridge.connect(url, (connected, error, connecting) => {
            setWsConnecting(Boolean(connecting));
            setWsConnected(connected);
            if (error !== undefined) {
              setWsError(error);
            } else if (connected) {
              setWsError(null);
            }
            if (connected) {
              const active = personas.find((p) => p.id === selectedPersonaId);
              if (active) localBridge.sendSourcePersona(active.imageUrl);
              localBridge.sendOptions({
                restoreFace: calibration.neuralRestore,
                parseOcclusion: calibration.neuralOcclusion,
                colorMatch: calibration.labColorMatch,
                enhance: calibration.sharpness > 0.45,
              });
              setActiveBackend('local-ws');
            }
          });
        }}
        onDisconnectBridge={() => {
          localBridge.disconnect();
          setWsConnecting(false);
          setWsConnected(false);
          setWsError(null);
          if (activeBackend === 'local-ws') setActiveBackend('webgpu-mesh');
        }}
      />

      <BaseHumanModal
        isOpen={showBaseModal}
        hasGeminiKey={hasGeminiKey}
        activePersona={activePersonaObj}
        clips={baseClips}
        activeClipId={activeBaseClipId}
        onClose={() => setShowBaseModal(false)}
        onSelectClip={(id) => {
          setActiveBaseClipId(id);
          if (id) setSwapMode('live-anchor');
        }}
        onSaveClip={handleSaveBaseClip}
        onDeleteClip={handleDeleteBaseClip}
      />

      <PersonaForgeModal
        isOpen={showForgeModal}
        hasGeminiKey={hasGeminiKey}
        onClose={() => {
          setShowForgeModal(false);
          setActiveSection('studio');
        }}
        onGenerated={handleGeneratedPersona}
      />

      <ObsOutputModal
        isOpen={showObsModal}
        onClose={() => {
          setShowObsModal(false);
          setActiveSection('studio');
        }}
        onEnterCleanFeed={() => setIsCleanFeed(true)}
        onOpenPipWindow={openPipFeed}
        supportsPip={supportsPip}
      />
    </div>
  );
}
