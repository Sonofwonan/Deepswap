import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  ImageSegmenter,
  PoseLandmarker,
} from '@mediapipe/tasks-vision';
import type {
  FaceDetectionResult,
  HandTrackingResult,
  NormalizedPoint,
  PoseTrackingResult,
} from '../types/studio';

const WASM_PATH = '/mediapipe-wasm';
const FACE_MODEL_CDN =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const POSE_MODEL_CDN =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const HAND_MODEL_CDN =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const SEGMENTER_MODEL_CDN =
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite';

let tfliteLogPatchApplied = false;
function patchBenignTfliteInfoLogs(): void {
  if (tfliteLogPatchApplied || typeof console === 'undefined') return;
  tfliteLogPatchApplied = true;
  const origError = console.error.bind(console);
  console.error = (...args: unknown[]) => {
    const first = args[0];
    if (
      typeof first === 'string' &&
      (first.startsWith('INFO: Created TensorFlow Lite') ||
        first.includes('TensorFlow Lite XNNPACK delegate'))
    ) {
      console.info(...args);
      return;
    }
    origError(...args);
  };
}

class MediaPipeTracker {
  private videoLandmarker: FaceLandmarker | null = null;
  private avatarFaceLandmarker: FaceLandmarker | null = null;
  private imageLandmarker: FaceLandmarker | null = null;
  private videoPoseLandmarker: PoseLandmarker | null = null;
  private imagePoseLandmarker: PoseLandmarker | null = null;
  private videoHandLandmarker: HandLandmarker | null = null;
  private imageSegmenter: ImageSegmenter | null = null;
  private videoSegmenter: ImageSegmenter | null = null;
  private segMaskCanvas: HTMLCanvasElement | null = null;
  private segMaskCtx: CanvasRenderingContext2D | null = null;
  private segImgData: ImageData | null = null;

  private initPromise: Promise<void> | null = null;
  private avatarFaceInitPromise: Promise<void> | null = null;
  private imageInitPromise: Promise<void> | null = null;
  private poseVideoInitPromise: Promise<void> | null = null;
  private poseImageInitPromise: Promise<void> | null = null;
  private handVideoInitPromise: Promise<void> | null = null;
  private segmenterInitPromise: Promise<void> | null = null;
  private videoSegmenterInitPromise: Promise<void> | null = null;

  async ensureVideoReady(): Promise<FaceLandmarker> {
    patchBenignTfliteInfoLogs();
    if (this.videoLandmarker) return this.videoLandmarker;
    if (!this.initPromise) {
      this.initPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.videoLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: FACE_MODEL_CDN, delegate: 'GPU' },
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: false,
            runningMode: 'VIDEO',
            numFaces: 1,
            minFaceDetectionConfidence: 0.45,
            minFacePresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          });
        } catch {
          this.videoLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: FACE_MODEL_CDN, delegate: 'CPU' },
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: false,
            runningMode: 'VIDEO',
            numFaces: 1,
          });
        }
      })();
    }
    await this.initPromise;
    return this.videoLandmarker!;
  }

  async ensureAvatarFaceReady(): Promise<FaceLandmarker> {
    patchBenignTfliteInfoLogs();
    if (this.avatarFaceLandmarker) return this.avatarFaceLandmarker;
    if (!this.avatarFaceInitPromise) {
      this.avatarFaceInitPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.avatarFaceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: FACE_MODEL_CDN, delegate: 'GPU' },
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
            runningMode: 'VIDEO',
            numFaces: 1,
            minFaceDetectionConfidence: 0.4,
            minFacePresenceConfidence: 0.4,
            minTrackingConfidence: 0.4,
          });
        } catch {
          this.avatarFaceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: FACE_MODEL_CDN, delegate: 'CPU' },
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
            runningMode: 'VIDEO',
            numFaces: 1,
          });
        }
      })();
    }
    await this.avatarFaceInitPromise;
    return this.avatarFaceLandmarker!;
  }

  async ensureImageReady(): Promise<FaceLandmarker> {
    patchBenignTfliteInfoLogs();
    if (this.imageLandmarker) return this.imageLandmarker;
    if (!this.imageInitPromise) {
      this.imageInitPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.imageLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: FACE_MODEL_CDN, delegate: 'GPU' },
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
            runningMode: 'IMAGE',
            numFaces: 1,
          });
        } catch {
          this.imageLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: FACE_MODEL_CDN, delegate: 'CPU' },
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
            runningMode: 'IMAGE',
            numFaces: 1,
          });
        }
      })();
    }
    await this.imageInitPromise;
    return this.imageLandmarker!;
  }

  async ensurePoseVideoReady(): Promise<PoseLandmarker> {
    patchBenignTfliteInfoLogs();
    if (this.videoPoseLandmarker) return this.videoPoseLandmarker;
    if (!this.poseVideoInitPromise) {
      this.poseVideoInitPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.videoPoseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: POSE_MODEL_CDN, delegate: 'GPU' },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.45,
            minPosePresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          });
        } catch {
          this.videoPoseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: POSE_MODEL_CDN, delegate: 'CPU' },
            runningMode: 'VIDEO',
            numPoses: 1,
          });
        }
      })();
    }
    await this.poseVideoInitPromise;
    return this.videoPoseLandmarker!;
  }

  async ensureHandVideoReady(): Promise<HandLandmarker> {
    patchBenignTfliteInfoLogs();
    if (this.videoHandLandmarker) return this.videoHandLandmarker;
    if (!this.handVideoInitPromise) {
      this.handVideoInitPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.videoHandLandmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: HAND_MODEL_CDN, delegate: 'GPU' },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.45,
            minHandPresenceConfidence: 0.45,
            minTrackingConfidence: 0.45,
          });
        } catch {
          this.videoHandLandmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: HAND_MODEL_CDN, delegate: 'CPU' },
            runningMode: 'VIDEO',
            numHands: 2,
          });
        }
      })();
    }
    await this.handVideoInitPromise;
    return this.videoHandLandmarker!;
  }

  async ensurePoseImageReady(): Promise<PoseLandmarker> {
    patchBenignTfliteInfoLogs();
    if (this.imagePoseLandmarker) return this.imagePoseLandmarker;
    if (!this.poseImageInitPromise) {
      this.poseImageInitPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.imagePoseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: POSE_MODEL_CDN, delegate: 'GPU' },
            runningMode: 'IMAGE',
            numPoses: 1,
          });
        } catch {
          this.imagePoseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: POSE_MODEL_CDN, delegate: 'CPU' },
            runningMode: 'IMAGE',
            numPoses: 1,
          });
        }
      })();
    }
    await this.poseImageInitPromise;
    return this.imagePoseLandmarker!;
  }

  async ensureSegmenterReady(): Promise<ImageSegmenter> {
    patchBenignTfliteInfoLogs();
    if (this.imageSegmenter) return this.imageSegmenter;
    if (!this.segmenterInitPromise) {
      this.segmenterInitPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.imageSegmenter = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: { modelAssetPath: SEGMENTER_MODEL_CDN, delegate: 'GPU' },
            runningMode: 'IMAGE',
            outputConfidenceMasks: true,
            outputCategoryMask: false,
          });
        } catch {
          this.imageSegmenter = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: { modelAssetPath: SEGMENTER_MODEL_CDN, delegate: 'CPU' },
            runningMode: 'IMAGE',
            outputConfidenceMasks: true,
            outputCategoryMask: false,
          });
        }
      })();
    }
    await this.segmenterInitPromise;
    return this.imageSegmenter!;
  }

  async ensureVideoSegmenterReady(): Promise<ImageSegmenter> {
    patchBenignTfliteInfoLogs();
    if (this.videoSegmenter) return this.videoSegmenter;
    if (!this.videoSegmenterInitPromise) {
      this.videoSegmenterInitPromise = (async () => {
        const vision = await FilesetResolver.forVisionTasks(WASM_PATH);
        try {
          this.videoSegmenter = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: { modelAssetPath: SEGMENTER_MODEL_CDN, delegate: 'GPU' },
            runningMode: 'VIDEO',
            outputConfidenceMasks: true,
            outputCategoryMask: false,
          });
        } catch {
          this.videoSegmenter = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: { modelAssetPath: SEGMENTER_MODEL_CDN, delegate: 'CPU' },
            runningMode: 'VIDEO',
            outputConfidenceMasks: true,
            outputCategoryMask: false,
          });
        }
      })();
    }
    await this.videoSegmenterInitPromise;
    return this.videoSegmenter!;
  }

  detectVideoFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    timestampMs: number
  ): FaceDetectionResult | null {
    if (!this.videoLandmarker) return null;
    const result = this.videoLandmarker.detectForVideo(source, timestampMs);
    if (!result.faceLandmarks || result.faceLandmarks.length === 0) {
      return null;
    }

    const landmarks: NormalizedPoint[] = result.faceLandmarks[0].map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
    }));

    const blendshapes: Record<string, number> = {};
    const cats = result.faceBlendshapes?.[0]?.categories;
    if (cats) {
      for (const c of cats) {
        blendshapes[c.categoryName] = c.score;
      }
    }

    return { landmarks, blendshapes, timestampMs };
  }

  detectAvatarFaceFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    timestampMs: number
  ): NormalizedPoint[] | null {
    if (!this.avatarFaceLandmarker) return null;
    const result = this.avatarFaceLandmarker.detectForVideo(source, timestampMs);
    if (!result.faceLandmarks || result.faceLandmarks.length === 0) {
      return null;
    }
    return result.faceLandmarks[0].map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
    }));
  }

  detectPoseVideoFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    timestampMs: number
  ): PoseTrackingResult | null {
    if (!this.videoPoseLandmarker) return null;
    const result = this.videoPoseLandmarker.detectForVideo(source, timestampMs);
    if (!result.landmarks || result.landmarks.length === 0) {
      return null;
    }
    const landmarks: NormalizedPoint[] = result.landmarks[0].map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
      visibility: p.visibility,
    }));
    const worldLandmarks: NormalizedPoint[] = (
      result.worldLandmarks?.[0] ?? result.landmarks[0]
    ).map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
      visibility: p.visibility,
    }));
    return { landmarks, worldLandmarks };
  }

  detectHandsVideoFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    timestampMs: number
  ): HandTrackingResult[] {
    if (!this.videoHandLandmarker) return [];
    const result = this.videoHandLandmarker.detectForVideo(source, timestampMs);
    if (!result.landmarks || result.landmarks.length === 0) {
      return [];
    }

    const hands: HandTrackingResult[] = [];
    for (let i = 0; i < result.landmarks.length; i++) {
      const cat = result.handednesses?.[i]?.[0]?.categoryName;
      const handedness: 'Left' | 'Right' = cat === 'Left' ? 'Left' : 'Right';
      const landmarks = result.landmarks[i].map((p) => ({
        x: p.x,
        y: p.y,
        z: p.z,
      }));
      const worldLandmarks = (result.worldLandmarks?.[i] ?? result.landmarks[i]).map((p) => ({
        x: p.x,
        y: p.y,
        z: p.z,
      }));
      hands.push({ handedness, landmarks, worldLandmarks });
    }
    return hands;
  }

  segmentVideoFrame(
    source: HTMLVideoElement | HTMLCanvasElement,
    timestampMs: number
  ): HTMLCanvasElement | null {
    if (!this.videoSegmenter) return null;
    const result = this.videoSegmenter.segmentForVideo(source, timestampMs);
    const mask = result.confidenceMasks?.[0];
    if (!mask) {
      result.close();
      return null;
    }

    const mw = mask.width;
    const mh = mask.height;
    const probs = mask.getAsFloat32Array();

    if (!this.segMaskCanvas || this.segMaskCanvas.width !== mw || this.segMaskCanvas.height !== mh) {
      this.segMaskCanvas = document.createElement('canvas');
      this.segMaskCanvas.width = mw;
      this.segMaskCanvas.height = mh;
      this.segMaskCtx = this.segMaskCanvas.getContext('2d')!;
      this.segImgData = this.segMaskCtx.createImageData(mw, mh);
    }

    const imgData = this.segImgData!;
    const out = imgData.data;
    const total = mw * mh;
    for (let i = 0; i < total; i++) {
      const p = probs[i];
      const t = Math.min(1, Math.max(0, (p - 0.25) / 0.45));
      const smooth = t * t * (3 - 2 * t);
      const val = Math.round(smooth * 255);
      const idx = i * 4;
      out[idx] = val;
      out[idx + 1] = val;
      out[idx + 2] = val;
      out[idx + 3] = 255;
    }
    this.segMaskCtx!.putImageData(imgData, 0, 0);
    result.close();
    return this.segMaskCanvas;
  }

  async detectImage(
    img: HTMLImageElement | HTMLCanvasElement
  ): Promise<NormalizedPoint[] | null> {
    const landmarker = await this.ensureImageReady();
    const result = landmarker.detect(img);
    if (!result.faceLandmarks || result.faceLandmarks.length === 0) {
      return null;
    }
    return result.faceLandmarks[0].map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
    }));
  }

  async detectPoseImage(
    img: HTMLImageElement | HTMLCanvasElement
  ): Promise<NormalizedPoint[] | null> {
    const pose = await this.ensurePoseImageReady();
    const result = pose.detect(img);
    if (!result.landmarks || result.landmarks.length === 0) {
      return null;
    }
    return result.landmarks[0].map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
      visibility: p.visibility,
    }));
  }

  async segmentBodyCutout(img: HTMLImageElement): Promise<string | null> {
    try {
      const segmenter = await this.ensureSegmenterReady();
      const result = segmenter.segment(img);
      const mask = result.confidenceMasks?.[0];
      if (!mask) return null;

      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      const mw = mask.width;
      const mh = mask.height;
      const probs = mask.getAsFloat32Array();

      const maskCanvas = document.createElement('canvas');
      maskCanvas.width = mw;
      maskCanvas.height = mh;
      const mCtx = maskCanvas.getContext('2d')!;
      const mImg = mCtx.createImageData(mw, mh);
      for (let i = 0; i < mw * mh; i++) {
        const p = probs[i];
        const t = Math.min(1, Math.max(0, (p - 0.22) / 0.5));
        const smooth = t * t * (3 - 2 * t);
        const alpha = Math.round(smooth * 255);
        mImg.data[i * 4] = 255;
        mImg.data[i * 4 + 1] = 255;
        mImg.data[i * 4 + 2] = 255;
        mImg.data[i * 4 + 3] = alpha;
      }
      mCtx.putImageData(mImg, 0, 0);

      const outCanvas = document.createElement('canvas');
      outCanvas.width = w;
      outCanvas.height = h;
      const oCtx = outCanvas.getContext('2d')!;
      oCtx.drawImage(img, 0, 0, w, h);
      oCtx.globalCompositeOperation = 'destination-in';
      oCtx.drawImage(maskCanvas, 0, 0, w, h);
      oCtx.globalCompositeOperation = 'source-over';

      result.close();
      return outCanvas.toDataURL('image/png');
    } catch {
      return null;
    }
  }
}

export const tracker = new MediaPipeTracker();
