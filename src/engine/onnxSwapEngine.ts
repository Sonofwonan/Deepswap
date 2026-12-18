import * as ort from 'onnxruntime-web/webgpu';
import {
  estimateSimilarityMatrix,
  extractFivePointsPixels,
  FACE_OVAL_INDICES,
  INNER_MOUTH_RING,
  invertAffine2x3,
} from './faceMeshTopology';
import type { ModelCacheStatus, ModelWeightInfo, NormalizedPoint, SwapCalibration } from '../types/studio';

ort.env.wasm.wasmPaths = '/ort-wasm/';

export const MODEL_CATALOG: ModelWeightInfo[] = [
  {
    id: 'w600k_r50',
    label: 'ArcFace R50 (Identity Encoder)',
    fileName: 'arcface_w600k_r50.onnx',
    sizeLabel: '166 MB',
    description: 'Extracts 512-dim identity vector from target portrait (required once for all neural swappers).',
    downloadUrl:
      'https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx',
    requiredFor: ['inswapper-128-fp16', 'hyperswap-1a-256', 'hyperswap-1b-256', 'hyperswap-1c-256'],
  },
  {
    id: 'inswapper_128_fp16',
    label: 'InSwapper 128 FP16',
    fileName: 'inswapper_128_fp16.onnx',
    sizeLabel: '277 MB',
    description: 'Fastest neural face-swap workhorse for steady 25–45 FPS WebGPU streaming.',
    downloadUrl:
      'https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128_fp16.onnx',
    requiredFor: ['inswapper-128-fp16'],
  },
  {
    id: 'hyperswap_1a_256',
    label: 'HyperSwap 1A (256px)',
    fileName: 'hyperswap_1a_256.onnx',
    sizeLabel: '286 MB',
    description: '256×256 resolution with superior glasses, hair, and hand occlusion stability.',
    downloadUrl:
      'https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx',
    requiredFor: ['hyperswap-1a-256'],
  },
  {
    id: 'hyperswap_1b_256',
    label: 'HyperSwap 1B (256px)',
    fileName: 'hyperswap_1b_256.onnx',
    sizeLabel: '286 MB',
    description: '256×256 balanced profile model tuned for side-angle rotations.',
    downloadUrl:
      'https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx',
    requiredFor: ['hyperswap-1b-256'],
  },
  {
    id: 'hyperswap_1c_256',
    label: 'HyperSwap 1C (256px)',
    fileName: 'hyperswap_1c_256.onnx',
    sizeLabel: '286 MB',
    description: 'Highest native likeness and crisp skin texture fidelity at 256×256.',
    downloadUrl:
      'https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx',
    requiredFor: ['hyperswap-1c-256'],
  },
  {
    id: 'faceparser',
    label: 'BiSeNet 19-Class Occlusion Parser',
    fileName: 'faceparser.onnx',
    sizeLabel: '53 MB',
    description: 'Optional neural mask preserving real hair bangs, glasses frames, hats, and hands over swapped skin.',
    downloadUrl:
      'https://huggingface.co/bluefoxcreation/Face_parsing_onnx/resolve/main/faceparser.onnx',
    requiredFor: [],
  },
  {
    id: 'gfpgan_1_4',
    label: 'GFPGAN v1.4 Neural Face Restorer (512px)',
    fileName: 'gfpgan_1.4.onnx',
    sizeLabel: '340 MB',
    description: 'Optional 512×512 super-resolution restoration for crisp skin pores, eyelashes, and teeth.',
    downloadUrl:
      'https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx',
    requiredFor: [],
  },
];

const DB_NAME = 'personalab_onnx_weights';
const STORE_NAME = 'models';

function openWeightDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(STORE_NAME)) {
        req.result.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function getCachedWeight(id: string): Promise<ArrayBuffer | null> {
  const db = await openWeightDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readonly');
    const req = tx.objectStore(STORE_NAME).get(id);
    req.onsuccess = () => resolve((req.result as ArrayBuffer | undefined) ?? null);
    req.onerror = () => reject(req.error);
  });
}

async function putCachedWeight(id: string, buffer: ArrayBuffer): Promise<void> {
  const db = await openWeightDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).put(buffer, id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function deleteCachedWeight(id: string): Promise<void> {
  const db = await openWeightDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).delete(id);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function listCachedWeights(): Promise<Record<string, ModelCacheStatus>> {
  const out: Record<string, ModelCacheStatus> = {};
  for (const m of MODEL_CATALOG) {
    try {
      const buf = await getCachedWeight(m.id);
      out[m.id] = {
        cached: Boolean(buf),
        loading: false,
        progress: buf ? 1 : 0,
        byteLength: buf?.byteLength,
      };
    } catch {
      out[m.id] = { cached: false, loading: false, progress: 0 };
    }
  }
  return out;
}

// Extracts 512x512 emap projection matrix from inswapper_128 ONNX protobuf if present
function extractInswapperEmap(buffer: ArrayBuffer): Float32Array | null {
  try {
    const bytes = new Uint8Array(buffer);
    const targetByteLen = 512 * 512 * 4;
    const searchStart = Math.max(0, bytes.length - 8 * 1024 * 1024);
    for (let i = bytes.length - 10; i >= searchStart; i--) {
      if (
        bytes[i] === 0x4a &&
        bytes[i + 1] === 0x80 &&
        bytes[i + 2] === 0x80 &&
        bytes[i + 3] === 0x40
      ) {
        const dataStart = i + 4;
        if (dataStart + targetByteLen <= bytes.length) {
          const slice = buffer.slice(dataStart, dataStart + targetByteLen);
          return new Float32Array(slice);
        }
      }
    }
  } catch {
    return null;
  }
  return null;
}

function projectEmap(embedding: number[], emap: Float32Array): Float32Array {
  const out = new Float32Array(512);
  for (let col = 0; col < 512; col++) {
    let sum = 0;
    for (let row = 0; row < 512; row++) {
      sum += embedding[row] * emap[row * 512 + col];
    }
    out[col] = sum;
  }
  let norm = 0;
  for (let i = 0; i < 512; i++) norm += out[i] * out[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < 512; i++) out[i] /= norm;
  return out;
}

// Matches RGB mean & stddev in center skin region between swapped face and target crop
function applySkinColorMatch(
  swappedRgba: Uint8ClampedArray,
  targetRgba: Uint8ClampedArray,
  size: number,
  strength: number
): void {
  if (strength <= 0.02) return;
  const x0 = Math.floor(size * 0.22);
  const x1 = Math.ceil(size * 0.78);
  const y0 = Math.floor(size * 0.22);
  const y1 = Math.ceil(size * 0.78);

  let count = 0;
  let sR = 0;
  let sG = 0;
  let sB = 0;
  let tR = 0;
  let tG = 0;
  let tB = 0;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * size + x) * 4;
      sR += swappedRgba[idx];
      sG += swappedRgba[idx + 1];
      sB += swappedRgba[idx + 2];
      tR += targetRgba[idx];
      tG += targetRgba[idx + 1];
      tB += targetRgba[idx + 2];
      count++;
    }
  }
  if (count === 0) return;

  const msR = sR / count;
  const msG = sG / count;
  const msB = sB / count;
  const mtR = tR / count;
  const mtG = tG / count;
  const mtB = tB / count;

  let vsR = 0;
  let vsG = 0;
  let vsB = 0;
  let vtR = 0;
  let vtG = 0;
  let vtB = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * size + x) * 4;
      vsR += (swappedRgba[idx] - msR) ** 2;
      vsG += (swappedRgba[idx + 1] - msG) ** 2;
      vsB += (swappedRgba[idx + 2] - msB) ** 2;
      vtR += (targetRgba[idx] - mtR) ** 2;
      vtG += (targetRgba[idx + 1] - mtG) ** 2;
      vtB += (targetRgba[idx + 2] - mtB) ** 2;
    }
  }

  const gR = Math.min(1.45, Math.max(0.68, Math.sqrt(vtR / Math.max(1, vsR))));
  const gG = Math.min(1.45, Math.max(0.68, Math.sqrt(vtG / Math.max(1, vsG))));
  const gB = Math.min(1.45, Math.max(0.68, Math.sqrt(vtB / Math.max(1, vsB))));
  const blend = Math.min(0.85, strength * 0.72);

  for (let i = 0; i < swappedRgba.length; i += 4) {
    const nr = (swappedRgba[i] - msR) * gR + mtR;
    const ng = (swappedRgba[i + 1] - msG) * gG + mtG;
    const nb = (swappedRgba[i + 2] - msB) * gB + mtB;
    swappedRgba[i] = Math.min(255, Math.max(0, swappedRgba[i] * (1 - blend) + nr * blend));
    swappedRgba[i + 1] = Math.min(255, Math.max(0, swappedRgba[i + 1] * (1 - blend) + ng * blend));
    swappedRgba[i + 2] = Math.min(255, Math.max(0, swappedRgba[i + 2] * (1 - blend) + nb * blend));
  }
}

// CelebAMask-HQ facial skin/features kept during BiSeNet face parsing (excludes hair=17, glasses=6, hat=18, clothes=16)
const KEEP_PARSE_CLASSES = new Set([1, 2, 3, 4, 5, 10, 11, 12, 13]);

class OnnxSwapEngine {
  private sessions = new Map<string, ort.InferenceSession>();
  private emapMatrices = new Map<string, Float32Array>();
  private cachedPresence = new Map<string, boolean>();
  private executionProvider: 'webgpu' | 'wasm' = 'webgpu';
  private cropCanvas = document.createElement('canvas');
  private cropCtx = this.cropCanvas.getContext('2d', { willReadFrequently: true })!;
  private patchCanvas = document.createElement('canvas');
  private patchCtx = this.patchCanvas.getContext('2d', { willReadFrequently: true })!;
  private maskCanvas = document.createElement('canvas');
  private maskCtx = this.maskCanvas.getContext('2d', { willReadFrequently: true })!;
  private aux512Canvas = document.createElement('canvas');
  private aux512Ctx = this.aux512Canvas.getContext('2d', { willReadFrequently: true })!;
  private outputCanvas = document.createElement('canvas');
  private outputCtx = this.outputCanvas.getContext('2d')!;

  async isWebGPUAvailable(): Promise<boolean> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator)) return false;
    try {
      const adapter = await (navigator as Navigator & { gpu: GPU }).gpu.requestAdapter();
      return Boolean(adapter);
    } catch {
      return false;
    }
  }

  getExecutionDevice(): 'WebGPU' | 'WASM' {
    return this.executionProvider === 'webgpu' ? 'WebGPU' : 'WASM';
  }

  invalidateCacheFlag(modelId?: string): void {
    if (modelId) this.cachedPresence.delete(modelId);
    else this.cachedPresence.clear();
  }

  private async hasOptionalModel(modelId: string): Promise<boolean> {
    if (this.sessions.has(modelId)) return true;
    const known = this.cachedPresence.get(modelId);
    if (known !== undefined) return known;
    const buf = await getCachedWeight(modelId);
    const ok = Boolean(buf);
    this.cachedPresence.set(modelId, ok);
    return ok;
  }

  private async fetchDirectStream(
    url: string,
    onProgress: (p: number) => void
  ): Promise<ArrayBuffer> {
    const res = await fetch(url, { mode: 'cors', credentials: 'omit' });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const contentLength = Number(res.headers.get('content-length') || 0);
    const reader = res.body?.getReader();
    if (!reader) {
      const buf = await res.arrayBuffer();
      onProgress(1);
      return buf;
    }

    const chunks: Uint8Array[] = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        received += value.length;
        if (contentLength > 0) {
          onProgress(Math.min(0.99, received / contentLength));
        }
      }
    }

    const combined = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      combined.set(c, offset);
      offset += c.length;
    }
    return combined.buffer;
  }

  private async fetchChunkedViaProxy(
    modelUrl: string,
    onProgress: (p: number) => void
  ): Promise<ArrayBuffer> {
    const metaRes = await fetch(
      `/api/models/proxy?url=${encodeURIComponent(modelUrl)}&meta=1`
    );
    if (!metaRes.ok) {
      throw new Error(`Metadata lookup failed (HTTP ${metaRes.status})`);
    }
    const { totalBytes } = (await metaRes.json()) as { totalBytes: number };
    if (!totalBytes || totalBytes <= 0) {
      throw new Error('Invalid model byte size from upstream.');
    }

    const chunkSize = 8 * 1024 * 1024;
    const combined = new Uint8Array(totalBytes);
    let offset = 0;

    while (offset < totalBytes) {
      const end = Math.min(totalBytes - 1, offset + chunkSize - 1);
      const chunkRes = await fetch(
        `/api/models/proxy?url=${encodeURIComponent(modelUrl)}&start=${offset}&end=${end}`
      );
      if (!chunkRes.ok) {
        throw new Error(`Chunk fetch failed (HTTP ${chunkRes.status})`);
      }
      const chunkBuf = new Uint8Array(await chunkRes.arrayBuffer());
      combined.set(chunkBuf, offset);
      offset += chunkBuf.byteLength;
      onProgress(Math.min(0.99, offset / totalBytes));
      if (chunkBuf.byteLength === 0) break;
    }

    return combined.buffer;
  }

  async downloadAndCacheModel(
    model: ModelWeightInfo,
    onProgress: (p: number) => void
  ): Promise<void> {
    let buffer: ArrayBuffer;
    try {
      buffer = await this.fetchDirectStream(model.downloadUrl, onProgress);
    } catch {
      buffer = await this.fetchChunkedViaProxy(model.downloadUrl, onProgress);
    }
    await putCachedWeight(model.id, buffer);
    this.cachedPresence.set(model.id, true);
    this.sessions.delete(model.id);
    onProgress(1);
  }

  async saveLocalModelFile(modelId: string, file: File): Promise<number> {
    const buffer = await file.arrayBuffer();
    await putCachedWeight(modelId, buffer);
    this.cachedPresence.set(modelId, true);
    this.sessions.delete(modelId);
    this.emapMatrices.delete(modelId);
    return buffer.byteLength;
  }

  async ensureSession(modelId: string): Promise<ort.InferenceSession> {
    const existing = this.sessions.get(modelId);
    if (existing) return existing;

    const buffer = await getCachedWeight(modelId);
    if (!buffer) {
      this.cachedPresence.set(modelId, false);
      throw new Error(`Model "${modelId}" is not cached yet. Download or load its .onnx file first.`);
    }
    this.cachedPresence.set(modelId, true);

    if (modelId.includes('inswapper')) {
      const emap = extractInswapperEmap(buffer);
      if (emap) this.emapMatrices.set(modelId, emap);
    }

    const hasGpu = await this.isWebGPUAvailable();
    const providers: Array<'webgpu' | 'wasm'> = hasGpu ? ['webgpu', 'wasm'] : ['wasm'];
    try {
      const session = await ort.InferenceSession.create(buffer, {
        executionProviders: providers,
        graphOptimizationLevel: 'all',
      });
      this.executionProvider = hasGpu ? 'webgpu' : 'wasm';
      this.sessions.set(modelId, session);
      return session;
    } catch {
      const session = await ort.InferenceSession.create(buffer, {
        executionProviders: ['wasm'],
      });
      this.executionProvider = 'wasm';
      this.sessions.set(modelId, session);
      return session;
    }
  }

  // Computes normalized 512-dim ArcFace embedding from source portrait
  async extractArcFaceEmbedding(
    img: HTMLImageElement,
    landmarks: NormalizedPoint[]
  ): Promise<number[]> {
    const session = await this.ensureSession('w600k_r50');
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const fivePts = extractFivePointsPixels(landmarks, w, h);
    const mat = estimateSimilarityMatrix(fivePts, 112);

    this.cropCanvas.width = 112;
    this.cropCanvas.height = 112;
    this.cropCtx.setTransform(mat[0], mat[3], mat[1], mat[4], mat[2], mat[5]);
    this.cropCtx.drawImage(img, 0, 0);
    this.cropCtx.setTransform(1, 0, 0, 1, 0, 0);

    const imgData = this.cropCtx.getImageData(0, 0, 112, 112).data;
    const tensorData = new Float32Array(1 * 3 * 112 * 112);
    const plane = 112 * 112;

    for (let i = 0; i < plane; i++) {
      const r = imgData[i * 4] / 127.5 - 1.0;
      const g = imgData[i * 4 + 1] / 127.5 - 1.0;
      const b = imgData[i * 4 + 2] / 127.5 - 1.0;
      tensorData[i] = r;
      tensorData[plane + i] = g;
      tensorData[plane * 2 + i] = b;
    }

    const inputName = session.inputNames[0];
    const inputTensor = new ort.Tensor('float32', tensorData, [1, 3, 112, 112]);
    const results = await session.run({ [inputName]: inputTensor });
    const output = results[session.outputNames[0]].data as Float32Array;

    let norm = 0;
    for (let i = 0; i < output.length; i++) norm += output[i] * output[i];
    norm = Math.sqrt(norm) || 1;

    return Array.from(output, (v) => v / norm);
  }

  private async runGfpgan512(sourceCanvas: HTMLCanvasElement): Promise<HTMLCanvasElement> {
    const session = await this.ensureSession('gfpgan_1_4');
    const S = 512;
    this.aux512Canvas.width = S;
    this.aux512Canvas.height = S;
    this.aux512Ctx.drawImage(sourceCanvas, 0, 0, S, S);
    const px = this.aux512Ctx.getImageData(0, 0, S, S).data;
    const plane = S * S;
    const input = new Float32Array(1 * 3 * plane);
    for (let i = 0; i < plane; i++) {
      input[i] = px[i * 4] / 127.5 - 1.0;
      input[plane + i] = px[i * 4 + 1] / 127.5 - 1.0;
      input[plane * 2 + i] = px[i * 4 + 2] / 127.5 - 1.0;
    }
    const res = await session.run({
      [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, S, S]),
    });
    const out = res[session.outputNames[0]].data as Float32Array;
    const outImg = this.aux512Ctx.createImageData(S, S);
    for (let i = 0; i < plane; i++) {
      outImg.data[i * 4] = Math.min(255, Math.max(0, (out[i] * 0.5 + 0.5) * 255));
      outImg.data[i * 4 + 1] = Math.min(255, Math.max(0, (out[plane + i] * 0.5 + 0.5) * 255));
      outImg.data[i * 4 + 2] = Math.min(255, Math.max(0, (out[plane * 2 + i] * 0.5 + 0.5) * 255));
      outImg.data[i * 4 + 3] = 255;
    }
    this.aux512Ctx.putImageData(outImg, 0, 0);
    return this.aux512Canvas;
  }

  private async applyBiSeNetOcclusionMask(
    targetCrop: HTMLCanvasElement,
    maskCtx: CanvasRenderingContext2D,
    size: number
  ): Promise<void> {
    const session = await this.ensureSession('faceparser');
    const S = 512;
    this.aux512Canvas.width = S;
    this.aux512Canvas.height = S;
    this.aux512Ctx.drawImage(targetCrop, 0, 0, S, S);
    const px = this.aux512Ctx.getImageData(0, 0, S, S).data;
    const plane = S * S;
    const input = new Float32Array(1 * 3 * plane);
    const mean = [0.485, 0.456, 0.406];
    const std = [0.229, 0.224, 0.225];
    for (let i = 0; i < plane; i++) {
      input[i] = (px[i * 4] / 255 - mean[0]) / std[0];
      input[plane + i] = (px[i * 4 + 1] / 255 - mean[1]) / std[1];
      input[plane * 2 + i] = (px[i * 4 + 2] / 255 - mean[2]) / std[2];
    }

    const res = await session.run({
      [session.inputNames[0]]: new ort.Tensor('float32', input, [1, 3, S, S]),
    });
    const logits = res[session.outputNames[0]].data as Float32Array;
    const parseImg = this.aux512Ctx.createImageData(S, S);
    for (let i = 0; i < plane; i++) {
      let bestC = 0;
      let bestV = -1e9;
      for (let c = 0; c < 19; c++) {
        const v = logits[c * plane + i];
        if (v > bestV) {
          bestV = v;
          bestC = c;
        }
      }
      const keep = KEEP_PARSE_CLASSES.has(bestC) ? 255 : 0;
      parseImg.data[i * 4] = 255;
      parseImg.data[i * 4 + 1] = 255;
      parseImg.data[i * 4 + 2] = 255;
      parseImg.data[i * 4 + 3] = keep;
    }
    this.aux512Ctx.putImageData(parseImg, 0, 0);

    maskCtx.save();
    maskCtx.globalCompositeOperation = 'destination-in';
    maskCtx.filter = `blur(${Math.max(2, Math.round(size * 0.015))}px)`;
    maskCtx.drawImage(this.aux512Canvas, 0, 0, size, size);
    maskCtx.restore();
  }

  async runSwapFrame(params: {
    modelId: string;
    videoSource: HTMLVideoElement | HTMLCanvasElement;
    targetWidth: number;
    targetHeight: number;
    landmarks: NormalizedPoint[];
    sourceEmbedding: number[];
    calibration: SwapCalibration;
    mirror: boolean;
    mouthOpen?: number;
  }): Promise<HTMLCanvasElement> {
    const session = await this.ensureSession(params.modelId);
    const isHyperswap = params.modelId.includes('hyperswap');
    const baseSize = isHyperswap ? 256 : 128;

    const srcW =
      params.videoSource instanceof HTMLVideoElement
        ? params.videoSource.videoWidth
        : params.videoSource.width;
    const srcH =
      params.videoSource instanceof HTMLVideoElement
        ? params.videoSource.videoHeight
        : params.videoSource.height;

    const fivePts = extractFivePointsPixels(params.landmarks, srcW, srcH);
    const mat = estimateSimilarityMatrix(fivePts, baseSize);
    const invMat = invertAffine2x3(mat);

    this.cropCanvas.width = baseSize;
    this.cropCanvas.height = baseSize;
    this.cropCtx.setTransform(mat[0], mat[3], mat[1], mat[4], mat[2], mat[5]);
    this.cropCtx.drawImage(params.videoSource, 0, 0);
    this.cropCtx.setTransform(1, 0, 0, 1, 0, 0);

    const cropPixels = this.cropCtx.getImageData(0, 0, baseSize, baseSize).data;
    const plane = baseSize * baseSize;
    const targetData = new Float32Array(1 * 3 * plane);
    for (let i = 0; i < plane; i++) {
      if (isHyperswap) {
        targetData[i] = cropPixels[i * 4] / 127.5 - 1.0;
        targetData[plane + i] = cropPixels[i * 4 + 1] / 127.5 - 1.0;
        targetData[plane * 2 + i] = cropPixels[i * 4 + 2] / 127.5 - 1.0;
      } else {
        targetData[i] = cropPixels[i * 4] / 255.0;
        targetData[plane + i] = cropPixels[i * 4 + 1] / 255.0;
        targetData[plane * 2 + i] = cropPixels[i * 4 + 2] / 255.0;
      }
    }

    const emap = this.emapMatrices.get(params.modelId);
    const embData = emap
      ? projectEmap(params.sourceEmbedding, emap)
      : new Float32Array(params.sourceEmbedding);

    const feeds: Record<string, ort.Tensor> = {};
    for (const name of session.inputNames) {
      const lower = name.toLowerCase();
      if (lower.includes('source') || lower.includes('emb')) {
        feeds[name] = new ort.Tensor('float32', embData, [1, embData.length]);
      } else {
        feeds[name] = new ort.Tensor('float32', targetData, [1, 3, baseSize, baseSize]);
      }
    }

    const results = await session.run(feeds);
    const outData = results[session.outputNames[0]].data as Float32Array;

    let minVal = 0;
    for (let i = 0; i < Math.min(512, outData.length); i++) {
      if (outData[i] < minVal) minVal = outData[i];
    }
    const isMinusOneToOne = minVal < -0.05 || isHyperswap;

    this.patchCanvas.width = baseSize;
    this.patchCanvas.height = baseSize;
    const outImg = this.patchCtx.createImageData(baseSize, baseSize);
    const dst = outImg.data;
    for (let i = 0; i < plane; i++) {
      const rawR = outData[i];
      const rawG = outData[plane + i];
      const rawB = outData[plane * 2 + i];
      const r = isMinusOneToOne ? (rawR * 0.5 + 0.5) * 255 : rawR * 255;
      const g = isMinusOneToOne ? (rawG * 0.5 + 0.5) * 255 : rawG * 255;
      const b = isMinusOneToOne ? (rawB * 0.5 + 0.5) * 255 : rawB * 255;
      dst[i * 4] = Math.min(255, Math.max(0, r));
      dst[i * 4 + 1] = Math.min(255, Math.max(0, g));
      dst[i * 4 + 2] = Math.min(255, Math.max(0, b));
      dst[i * 4 + 3] = 255;
    }

    if (params.calibration.labColorMatch) {
      applySkinColorMatch(dst, cropPixels, baseSize, params.calibration.skinMatch);
    }
    this.patchCtx.putImageData(outImg, 0, 0);

    // Optional GFPGAN 512x512 face detail restoration if cached
    if (params.calibration.neuralRestore && (await this.hasOptionalModel('gfpgan_1_4'))) {
      try {
        const restored512 = await this.runGfpgan512(this.patchCanvas);
        this.patchCanvas.width = 512;
        this.patchCanvas.height = 512;
        this.patchCtx.drawImage(restored512, 0, 0);
      } catch {
        // Keep base swapped patch if restoration fails
      }
    }

    const workSize = this.patchCanvas.width;
    const coordScale = workSize / baseSize;

    // Feathered landmark face-oval mask
    this.maskCanvas.width = workSize;
    this.maskCanvas.height = workSize;
    this.maskCtx.clearRect(0, 0, workSize, workSize);

    const ovalPts: Array<[number, number]> = [];
    let meanX = 0;
    let meanY = 0;
    for (const idx of FACE_OVAL_INDICES) {
      const lm = params.landmarks[idx];
      if (!lm) continue;
      const px = lm.x * srcW;
      const py = lm.y * srcH;
      const mx = (mat[0] * px + mat[1] * py + mat[2]) * coordScale;
      const my = (mat[3] * px + mat[4] * py + mat[5]) * coordScale;
      ovalPts.push([mx, my]);
      meanX += mx;
      meanY += my;
    }

    if (ovalPts.length >= 12) {
      meanX /= ovalPts.length;
      meanY /= ovalPts.length;
      const inset = (0.94 - params.calibration.featherRadius * 0.08) * params.calibration.maskScale;
      const offsetY = params.calibration.maskOffsetY * workSize * 0.85;
      const blurPx = Math.max(4, Math.round(workSize * (0.035 + params.calibration.featherRadius * 0.055)));
      this.maskCtx.save();
      this.maskCtx.filter = `blur(${blurPx}px)`;
      this.maskCtx.fillStyle = `rgba(255,255,255,${params.calibration.swapOpacity})`;
      this.maskCtx.beginPath();
      for (let i = 0; i < ovalPts.length; i++) {
        const vx = meanX + (ovalPts[i][0] - meanX) * inset;
        const vy = meanY + offsetY + (ovalPts[i][1] - meanY) * inset;
        if (i === 0) this.maskCtx.moveTo(vx, vy);
        else this.maskCtx.lineTo(vx, vy);
      }
      this.maskCtx.closePath();
      this.maskCtx.fill();
      this.maskCtx.restore();
    } else {
      const grad = this.maskCtx.createRadialGradient(
        workSize * 0.5,
        workSize * 0.52,
        workSize * 0.24,
        workSize * 0.5,
        workSize * 0.5,
        workSize * 0.46
      );
      grad.addColorStop(0, `rgba(255,255,255,${params.calibration.swapOpacity})`);
      grad.addColorStop(0.75, `rgba(255,255,255,${params.calibration.swapOpacity * 0.7})`);
      grad.addColorStop(1, 'rgba(255,255,255,0)');
      this.maskCtx.fillStyle = grad;
      this.maskCtx.fillRect(0, 0, workSize, workSize);
    }

    // Optional BiSeNet 19-class hair / glasses / hands occlusion mask
    if (params.calibration.neuralOcclusion && (await this.hasOptionalModel('faceparser'))) {
      try {
        await this.applyBiSeNetOcclusionMask(this.cropCanvas, this.maskCtx, workSize);
      } catch {
        // Ignore parser error and keep oval mask
      }
    }

    // Inner-mouth / teeth clarity passthrough during speech
    const speechOpen = params.mouthOpen ?? 0;
    if (params.calibration.mouthPassthrough > 0.08 && speechOpen > 0.1) {
      const punchAlpha = Math.min(
        0.92,
        params.calibration.mouthPassthrough * Math.min(1, (speechOpen - 0.1) * 3.0)
      );
      const mouthPts: Array<[number, number]> = [];
      for (const idx of INNER_MOUTH_RING) {
        const lm = params.landmarks[idx];
        if (!lm) continue;
        const px = lm.x * srcW;
        const py = lm.y * srcH;
        mouthPts.push([
          (mat[0] * px + mat[1] * py + mat[2]) * coordScale,
          (mat[3] * px + mat[4] * py + mat[5]) * coordScale,
        ]);
      }
      if (mouthPts.length >= 6) {
        this.maskCtx.save();
        this.maskCtx.globalCompositeOperation = 'destination-out';
        this.maskCtx.filter = `blur(${Math.max(2, Math.round(workSize * 0.015))}px)`;
        this.maskCtx.fillStyle = `rgba(255,255,255,${punchAlpha})`;
        this.maskCtx.beginPath();
        for (let i = 0; i < mouthPts.length; i++) {
          if (i === 0) this.maskCtx.moveTo(mouthPts[i][0], mouthPts[i][1]);
          else this.maskCtx.lineTo(mouthPts[i][0], mouthPts[i][1]);
        }
        this.maskCtx.closePath();
        this.maskCtx.fill();
        this.maskCtx.restore();
      }
    }

    this.patchCtx.globalCompositeOperation = 'destination-in';
    this.patchCtx.drawImage(this.maskCanvas, 0, 0);
    this.patchCtx.globalCompositeOperation = 'source-over';

    this.outputCanvas.width = params.targetWidth;
    this.outputCanvas.height = params.targetHeight;
    this.outputCtx.clearRect(0, 0, params.targetWidth, params.targetHeight);
    this.outputCtx.save();
    if (params.mirror) {
      this.outputCtx.translate(params.targetWidth, 0);
      this.outputCtx.scale(-1, 1);
    }
    const scaleX = params.targetWidth / srcW;
    const scaleY = params.targetHeight / srcH;
    this.outputCtx.scale(scaleX, scaleY);
    this.outputCtx.transform(invMat[0], invMat[3], invMat[1], invMat[4], invMat[2], invMat[5]);
    this.outputCtx.drawImage(this.patchCanvas, 0, 0, baseSize, baseSize);
    this.outputCtx.restore();

    return this.outputCanvas;
  }
}

export const onnxEngine = new OnnxSwapEngine();
