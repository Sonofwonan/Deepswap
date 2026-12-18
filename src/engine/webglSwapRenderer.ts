import {
  buildFaceTopology,
  INNER_MOUTH_RING,
  LEFT_EYE_RING,
  RIGHT_EYE_RING,
  SKIN_SAMPLE_LANDMARKS,
  type MeshTopology,
} from './faceMeshTopology';
import type {
  BodyBackgroundMode,
  NormalizedPoint,
  SwapCalibration,
} from '../types/studio';

export interface ColorStats {
  meanY: number;
  meanCb: number;
  meanCr: number;
  stdY: number;
  stdCb: number;
  stdCr: number;
  gradX: number;
  gradY: number;
}

const DEFAULT_STATS: ColorStats = {
  meanY: 0.52,
  meanCb: 0.0,
  meanCr: 0.0,
  stdY: 0.12,
  stdCb: 0.035,
  stdCr: 0.045,
  gradX: 0.0,
  gradY: 0.0,
};

function rgbToYCbCr(r: number, g: number, b: number): [number, number, number] {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 0.5 * r - 0.418688 * g - 0.081312 * b;
  return [y, cb, cr];
}

export function sampleFaceColorStats(
  source: CanvasImageSource,
  landmarks: NormalizedPoint[],
  probeCanvas: HTMLCanvasElement,
  probeCtx: CanvasRenderingContext2D
): ColorStats {
  if (landmarks.length < 400) return DEFAULT_STATS;
  const w = 64;
  const h = 64;
  if (probeCanvas.width !== w || probeCanvas.height !== h) {
    probeCanvas.width = w;
    probeCanvas.height = h;
  }

  probeCtx.drawImage(source, 0, 0, w, h);
  const data = probeCtx.getImageData(0, 0, w, h).data;

  let sumY = 0;
  let sumCb = 0;
  let sumCr = 0;
  let sumY2 = 0;
  let sumCb2 = 0;
  let sumCr2 = 0;
  let leftY = 0;
  let rightY = 0;
  let leftCount = 0;
  let rightCount = 0;
  let count = 0;

  for (const idxLm of SKIN_SAMPLE_LANDMARKS) {
    const pt = landmarks[idxLm];
    if (!pt) continue;
    const px = Math.min(w - 1, Math.max(0, Math.round(pt.x * (w - 1))));
    const py = Math.min(h - 1, Math.max(0, Math.round(pt.y * (h - 1))));
    const pIdx = (py * w + px) * 4;
    const r = data[pIdx] / 255;
    const g = data[pIdx + 1] / 255;
    const b = data[pIdx + 2] / 255;
    const [y, cb, cr] = rgbToYCbCr(r, g, b);
    sumY += y;
    sumCb += cb;
    sumCr += cr;
    sumY2 += y * y;
    sumCb2 += cb * cb;
    sumCr2 += cr * cr;
    if (pt.x < 0.5) {
      leftY += y;
      leftCount++;
    } else {
      rightY += y;
      rightCount++;
    }
    count++;
  }

  if (count < 4) return DEFAULT_STATS;

  const meanY = sumY / count;
  const meanCb = sumCb / count;
  const meanCr = sumCr / count;
  const stdY = Math.sqrt(Math.max(1e-4, sumY2 / count - meanY * meanY));
  const stdCb = Math.sqrt(Math.max(1e-5, sumCb2 / count - meanCb * meanCb));
  const stdCr = Math.sqrt(Math.max(1e-5, sumCr2 / count - meanCr * meanCr));

  const gradX =
    leftCount > 0 && rightCount > 0
      ? (rightY / rightCount - leftY / leftCount) * 0.9
      : 0;

  return { meanY, meanCb, meanCr, stdY, stdCb, stdCr, gradX, gradY: 0 };
}

const FULLSCREEN_VS = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
out float v_screenX;
uniform float u_mirror;
void main() {
  v_uv = vec2(u_mirror > 0.5 ? 1.0 - (a_pos.x * 0.5 + 0.5) : (a_pos.x * 0.5 + 0.5), 1.0 - (a_pos.y * 0.5 + 0.5));
  v_screenX = a_pos.x * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const FULLSCREEN_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in float v_screenX;
uniform sampler2D u_tex;
uniform float u_splitMin;
out vec4 outColor;
void main() {
  if (v_screenX < u_splitMin) {
    discard;
  }
  outColor = texture(u_tex, v_uv);
}`;

const PERSON_MATTE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in float v_screenX;
uniform sampler2D u_tex;
uniform sampler2D u_segMask;
uniform vec2 u_maskTexel;
uniform float u_splitMin;
out vec4 outColor;
void main() {
  if (v_screenX < u_splitMin) {
    discard;
  }
  float m = (
    texture(u_segMask, v_uv).r * 0.4 +
    texture(u_segMask, v_uv + vec2(u_maskTexel.x, 0.0)).r * 0.15 +
    texture(u_segMask, v_uv - vec2(u_maskTexel.x, 0.0)).r * 0.15 +
    texture(u_segMask, v_uv + vec2(0.0, u_maskTexel.y)).r * 0.15 +
    texture(u_segMask, v_uv - vec2(0.0, u_maskTexel.y)).r * 0.15
  );
  float alpha = smoothstep(0.18, 0.82, m);
  vec3 col = texture(u_tex, v_uv).rgb;
  outColor = vec4(col, alpha);
}`;

const BACKDROP_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_videoTex;
uniform vec2 u_texel;
uniform int u_bgMode; // 0 = studio, 1 = chroma-green, 2 = blurred-room
out vec4 outColor;
void main() {
  if (u_bgMode == 1) {
    outColor = vec4(0.0, 1.0, 0.0, 1.0);
    return;
  }
  if (u_bgMode == 2) {
    vec2 r = u_texel * 11.0;
    vec3 col = (
      texture(u_videoTex, v_uv).rgb * 0.20 +
      texture(u_videoTex, v_uv + vec2(r.x, 0.0)).rgb * 0.12 +
      texture(u_videoTex, v_uv - vec2(r.x, 0.0)).rgb * 0.12 +
      texture(u_videoTex, v_uv + vec2(0.0, r.y)).rgb * 0.12 +
      texture(u_videoTex, v_uv - vec2(0.0, r.y)).rgb * 0.12 +
      texture(u_videoTex, v_uv + vec2(r.x, r.y)).rgb * 0.08 +
      texture(u_videoTex, v_uv + vec2(-r.x, r.y)).rgb * 0.08 +
      texture(u_videoTex, v_uv + vec2(r.x, -r.y)).rgb * 0.08 +
      texture(u_videoTex, v_uv + vec2(-r.x, -r.y)).rgb * 0.08
    );
    outColor = vec4(col * 0.78, 1.0);
    return;
  }
  // News / broadcast studio backdrop: deep slate with soft key-light vignette
  vec2 centered = v_uv - vec2(0.5, 0.45);
  float radial = 1.0 - smoothstep(0.08, 0.85, length(centered));
  vec3 base = vec3(0.042, 0.052, 0.084);
  vec3 keyGlow = vec3(0.02, 0.16, 0.22) * smoothstep(0.75, 0.0, length(v_uv - vec2(0.28, 0.42)));
  vec3 warmFill = vec3(0.12, 0.05, 0.10) * smoothstep(0.72, 0.0, length(v_uv - vec2(0.78, 0.48)));
  outColor = vec4(base + radial * vec3(0.06, 0.07, 0.11) + keyGlow * 0.42 + warmFill * 0.3, 1.0);
}`;

const MESH_VS = `#version 300 es
in vec2 a_pos;
in vec2 a_srcUv;
in float a_feather;
in float a_zone;
uniform float u_mirror;
out vec2 v_srcUv;
out vec2 v_liveUv;
out float v_feather;
out float v_zone;
void main() {
  float x = u_mirror > 0.5 ? (1.0 - a_pos.x) : a_pos.x;
  float clipX = x * 2.0 - 1.0;
  float clipY = 1.0 - a_pos.y * 2.0;
  v_srcUv = a_srcUv;
  v_liveUv = vec2(a_pos.x, a_pos.y);
  v_feather = a_feather;
  v_zone = a_zone;
  gl_Position = vec4(clipX, clipY, 0.0, 1.0);
}`;

const MESH_FS = `#version 300 es
precision highp float;
in vec2 v_srcUv;
in vec2 v_liveUv;
in float v_feather;
in float v_zone;

uniform sampler2D u_srcTex;
uniform sampler2D u_videoTex;
uniform vec2 u_srcTexel;
uniform vec2 u_liveTexel;
uniform vec3 u_srcMean;
uniform vec3 u_srcStd;
uniform vec3 u_dstMean;
uniform vec3 u_dstStd;

uniform float u_swapOpacity;
uniform float u_skinMatch;
uniform float u_colorTemp;
uniform float u_relight;
uniform float u_featherRadius;
uniform float u_jawBlend;
uniform float u_foreheadBlend;
uniform float u_sharpness;

out vec4 outColor;

vec3 rgb2ycbcr(vec3 c) {
  float y  =  0.299000 * c.r + 0.587000 * c.g + 0.114000 * c.b;
  float cb = -0.168736 * c.r - 0.331264 * c.g + 0.500000 * c.b;
  float cr =  0.500000 * c.r - 0.418688 * c.g - 0.081312 * c.b;
  return vec3(y, cb, cr);
}

vec3 ycbcr2rgb(vec3 ycc) {
  float r = ycc.x + 1.402000 * ycc.z;
  float g = ycc.x - 0.344136 * ycc.y - 0.714136 * ycc.z;
  float b = ycc.x + 1.772000 * ycc.y;
  return clamp(vec3(r, g, b), 0.0, 1.0);
}

float luma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
  vec3 center = texture(u_srcTex, v_srcUv).rgb;
  vec3 liveRgb = texture(u_videoTex, v_liveUv).rgb;

  if (u_sharpness > 0.01) {
    vec3 blur = (
      texture(u_srcTex, v_srcUv + vec2(u_srcTexel.x * 1.5, 0.0)).rgb +
      texture(u_srcTex, v_srcUv - vec2(u_srcTexel.x * 1.5, 0.0)).rgb +
      texture(u_srcTex, v_srcUv + vec2(0.0, u_srcTexel.y * 1.5)).rgb +
      texture(u_srcTex, v_srcUv - vec2(0.0, u_srcTexel.y * 1.5)).rgb
    ) * 0.25;
    center = clamp(center + (center - blur) * (u_sharpness * 1.25), 0.0, 1.0);
  }

  vec2 srcStep = u_srcTexel * 12.0;
  float srcLowY = (
    luma(center) +
    luma(texture(u_srcTex, v_srcUv + vec2(srcStep.x, 0.0)).rgb) +
    luma(texture(u_srcTex, v_srcUv - vec2(srcStep.x, 0.0)).rgb) +
    luma(texture(u_srcTex, v_srcUv + vec2(0.0, srcStep.y)).rgb) +
    luma(texture(u_srcTex, v_srcUv - vec2(0.0, srcStep.y)).rgb)
  ) * 0.2;

  vec2 liveStep = u_liveTexel * 14.0;
  float liveLowY = (
    luma(liveRgb) +
    luma(texture(u_videoTex, v_liveUv + vec2(liveStep.x, 0.0)).rgb) +
    luma(texture(u_videoTex, v_liveUv - vec2(liveStep.x, 0.0)).rgb) +
    luma(texture(u_videoTex, v_liveUv + vec2(0.0, liveStep.y)).rgb) +
    luma(texture(u_videoTex, v_liveUv - vec2(0.0, liveStep.y)).rgb)
  ) * 0.2;

  vec3 srcYcc = rgb2ycbcr(center);
  vec3 liveYcc = rgb2ycbcr(liveRgb);

  vec3 normSrc = (srcYcc - u_srcMean) / max(u_srcStd, vec3(0.02));
  float targetCb = normSrc.y * mix(u_srcStd.y, u_dstStd.y, 0.65) + u_dstMean.y;
  float targetCr = normSrc.z * mix(u_srcStd.z, u_dstStd.z, 0.65) + u_dstMean.z;

  float edgeRoomBlend = mix(0.35, 0.0, smoothstep(0.0, 0.65, v_feather));
  float finalCb = mix(mix(srcYcc.y, targetCb, u_skinMatch), liveYcc.y, edgeRoomBlend);
  float finalCr = mix(mix(srcYcc.z, targetCr, u_skinMatch), liveYcc.z, edgeRoomBlend);

  float relitY = clamp(liveLowY + (srcYcc.x - srcLowY) * 0.92, 0.04, 0.94);
  float globalMatchedY = clamp(normSrc.x * mix(u_srcStd.x, u_dstStd.x, 0.6) + u_dstMean.x, 0.04, 0.94);
  float finalY = mix(mix(srcYcc.x, globalMatchedY, u_skinMatch * 0.7), relitY, u_relight * 0.88);

  finalCb -= u_colorTemp * 0.04;
  finalCr += u_colorTemp * 0.05;

  vec3 finalRgb = ycbcr2rgb(vec3(finalY, finalCb, finalCr));

  float shaped = smoothstep(0.0, 1.0, clamp(v_feather, 0.0, 1.0));
  float power = mix(0.65, 1.85, u_featherRadius);
  float alpha = pow(shaped, power);

  if (v_zone > 0.5 && v_zone < 1.5) {
    alpha *= u_foreheadBlend;
  } else if (v_zone >= 1.5) {
    alpha *= u_jawBlend;
  }

  alpha *= u_swapOpacity;
  outColor = vec4(finalRgb, clamp(alpha, 0.0, 1.0));
}`;

const HOLE_VS = `#version 300 es
in vec2 a_pos;
in float a_punch;
uniform float u_mirror;
out float v_punch;
void main() {
  float x = u_mirror > 0.5 ? (1.0 - a_pos.x) : a_pos.x;
  float clipX = x * 2.0 - 1.0;
  float clipY = 1.0 - a_pos.y * 2.0;
  v_punch = a_punch;
  gl_Position = vec4(clipX, clipY, 0.0, 1.0);
}`;

const HOLE_FS = `#version 300 es
precision highp float;
in float v_punch;
out vec4 outColor;
void main() {
  outColor = vec4(0.0, 0.0, 0.0, smoothstep(0.0, 1.0, clamp(v_punch, 0.0, 1.0)));
}`;

const COMPOSITE_VS = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_fboTex;
uniform float u_splitRatio;
out vec4 outColor;
void main() {
  if (v_uv.x < u_splitRatio) {
    discard;
  }
  outColor = texture(u_fboTex, v_uv);
}`;

const EXT_COMPOSITE_VS = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
out float v_screenX;
uniform float u_mirror;
void main() {
  float sx = a_pos.x * 0.5 + 0.5;
  float sy = 1.0 - (a_pos.y * 0.5 + 0.5);
  v_uv = vec2(u_mirror > 0.5 ? 1.0 - sx : sx, sy);
  v_screenX = sx;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const EXT_COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in float v_screenX;
uniform sampler2D u_extTex;
uniform float u_splitRatio;
out vec4 outColor;
void main() {
  if (v_screenX < u_splitRatio) {
    discard;
  }
  outColor = texture(u_extTex, v_uv);
}`;

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type)!;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader compile error: ${info}`);
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const prog = gl.createProgram()!;
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
  }
  return prog;
}

export class WebGLSwapRenderer {
  private gl: WebGL2RenderingContext;
  private quadProgram: WebGLProgram;
  private personMatteProgram: WebGLProgram;
  private backdropProgram: WebGLProgram;
  private meshProgram: WebGLProgram;
  private holeProgram: WebGLProgram;
  private compositeProgram: WebGLProgram;
  private extCompositeProgram: WebGLProgram;

  private quadVbo: WebGLBuffer;
  private meshPosVbo: WebGLBuffer;
  private meshUvVbo: WebGLBuffer;
  private meshFeatherVbo: WebGLBuffer;
  private meshZoneVbo: WebGLBuffer;
  private meshIbo: WebGLBuffer;

  private holePosVbo: WebGLBuffer;
  private holePunchVbo: WebGLBuffer;

  private videoTex: WebGLTexture;
  private segMaskTex: WebGLTexture;
  private sourceFaceTex: WebGLTexture;
  private neuralSwapTex: WebGLTexture;
  private fbo: WebGLFramebuffer;
  private fboTex: WebGLTexture;

  private fboWidth = 0;
  private fboHeight = 0;
  private topology: MeshTopology | null = null;
  private sourceStats: ColorStats = DEFAULT_STATS;
  private sourceWidth = 512;
  private sourceHeight = 512;

  private probeCanvas = document.createElement('canvas');
  private probeCtx = this.probeCanvas.getContext('2d', { willReadFrequently: true })!;
  private liveStats: ColorStats = DEFAULT_STATS;
  private frameCounter = 0;

  constructor(canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 is required for real-time GPU rendering.');
    }
    this.gl = gl;

    this.quadProgram = createProgram(gl, FULLSCREEN_VS, FULLSCREEN_FS);
    this.personMatteProgram = createProgram(gl, FULLSCREEN_VS, PERSON_MATTE_FS);
    this.backdropProgram = createProgram(gl, FULLSCREEN_VS, BACKDROP_FS);
    this.meshProgram = createProgram(gl, MESH_VS, MESH_FS);
    this.holeProgram = createProgram(gl, HOLE_VS, HOLE_FS);
    this.compositeProgram = createProgram(gl, COMPOSITE_VS, COMPOSITE_FS);
    this.extCompositeProgram = createProgram(gl, EXT_COMPOSITE_VS, EXT_COMPOSITE_FS);

    this.quadVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );

    this.meshPosVbo = gl.createBuffer()!;
    this.meshUvVbo = gl.createBuffer()!;
    this.meshFeatherVbo = gl.createBuffer()!;
    this.meshZoneVbo = gl.createBuffer()!;
    this.meshIbo = gl.createBuffer()!;

    this.holePosVbo = gl.createBuffer()!;
    this.holePunchVbo = gl.createBuffer()!;

    this.videoTex = this.createLinearTexture();
    this.segMaskTex = this.createLinearTexture();
    this.sourceFaceTex = this.createLinearTexture();
    this.neuralSwapTex = this.createLinearTexture();
    this.fbo = gl.createFramebuffer()!;
    this.fboTex = this.createLinearTexture();
  }

  private createLinearTexture(): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return tex;
  }

  private ensureFboSize(w: number, h: number): void {
    if (this.fboWidth === w && this.fboHeight === h) return;
    const gl = this.gl;
    this.fboWidth = w;
    this.fboHeight = h;

    gl.bindTexture(gl.TEXTURE_2D, this.fboTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.fboTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  setSourcePersona(img: HTMLImageElement, landmarks: NormalizedPoint[]): void {
    const gl = this.gl;
    this.sourceWidth = img.naturalWidth || img.width || 512;
    this.sourceHeight = img.naturalHeight || img.height || 512;

    gl.bindTexture(gl.TEXTURE_2D, this.sourceFaceTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);

    this.topology = buildFaceTopology(landmarks);
    const count = Math.min(468, landmarks.length);
    const uvs = new Float32Array(count * 2);
    for (let i = 0; i < count; i++) {
      uvs[i * 2] = landmarks[i].x;
      uvs[i * 2 + 1] = landmarks[i].y;
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshUvVbo);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshFeatherVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.topology.vertexFeather, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshZoneVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.topology.vertexZone, gl.STATIC_DRAW);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.topology.triangles, gl.STATIC_DRAW);

    this.sourceStats = sampleFaceColorStats(img, landmarks, this.probeCanvas, this.probeCtx);
  }

  clearSource(): void {
    this.topology = null;
  }

  renderPassthroughFrame(params: {
    videoSource: HTMLVideoElement | HTMLCanvasElement;
    mirror: boolean;
    backgroundMode?: BodyBackgroundMode;
    segMaskSource?: HTMLCanvasElement | null;
  }): void {
    const gl = this.gl;
    const canvas = gl.canvas as HTMLCanvasElement;
    const width = canvas.width;
    const height = canvas.height;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    this.drawLiveBaseFrame({
      videoSource: params.videoSource,
      mirror: params.mirror,
      splitRatio: 0,
      backgroundMode: params.backgroundMode,
      segMaskSource: params.segMaskSource,
      width,
      height,
    });
  }

  private drawLiveBaseFrame(params: {
    videoSource: HTMLVideoElement | HTMLCanvasElement;
    mirror: boolean;
    splitRatio: number;
    backgroundMode?: BodyBackgroundMode;
    segMaskSource?: HTMLCanvasElement | null;
    width: number;
    height: number;
  }): void {
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, params.videoSource);

    gl.disable(gl.BLEND);
    gl.useProgram(this.quadProgram);
    const posLoc = gl.getAttribLocation(this.quadProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
    gl.uniform1i(gl.getUniformLocation(this.quadProgram, 'u_tex'), 0);
    gl.uniform1f(gl.getUniformLocation(this.quadProgram, 'u_mirror'), params.mirror ? 1.0 : 0.0);
    gl.uniform1f(gl.getUniformLocation(this.quadProgram, 'u_splitMin'), 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    const bgMode = params.backgroundMode ?? 'original';
    if (bgMode === 'original' || !params.segMaskSource) return;

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(this.backdropProgram);
    const bPos = gl.getAttribLocation(this.backdropProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(bPos);
    gl.vertexAttribPointer(bPos, 2, gl.FLOAT, false, 0, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
    gl.uniform1i(gl.getUniformLocation(this.backdropProgram, 'u_videoTex'), 0);
    gl.uniform2f(
      gl.getUniformLocation(this.backdropProgram, 'u_texel'),
      1 / params.width,
      1 / params.height
    );
    gl.uniform1f(gl.getUniformLocation(this.backdropProgram, 'u_mirror'), params.mirror ? 1.0 : 0.0);
    gl.uniform1i(
      gl.getUniformLocation(this.backdropProgram, 'u_bgMode'),
      bgMode === 'chroma-green' ? 1 : bgMode === 'blurred-room' ? 2 : 0
    );

    const splitPx = Math.round(params.splitRatio * params.width);
    if (splitPx > 0) {
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(splitPx, 0, Math.max(0, params.width - splitPx), params.height);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    if (splitPx > 0) {
      gl.disable(gl.SCISSOR_TEST);
    }

    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this.segMaskTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, params.segMaskSource);

    gl.useProgram(this.personMatteProgram);
    const pmPos = gl.getAttribLocation(this.personMatteProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(pmPos);
    gl.vertexAttribPointer(pmPos, 2, gl.FLOAT, false, 0, 0);
    gl.uniform1i(gl.getUniformLocation(this.personMatteProgram, 'u_tex'), 0);
    gl.uniform1i(gl.getUniformLocation(this.personMatteProgram, 'u_segMask'), 4);
    gl.uniform2f(
      gl.getUniformLocation(this.personMatteProgram, 'u_maskTexel'),
      1 / Math.max(1, params.segMaskSource.width),
      1 / Math.max(1, params.segMaskSource.height)
    );
    gl.uniform1f(
      gl.getUniformLocation(this.personMatteProgram, 'u_mirror'),
      params.mirror ? 1.0 : 0.0
    );
    gl.uniform1f(
      gl.getUniformLocation(this.personMatteProgram, 'u_splitMin'),
      params.splitRatio
    );
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  renderMeshSwapFrame(params: {
    videoSource: HTMLVideoElement | HTMLCanvasElement;
    landmarks: NormalizedPoint[] | null;
    blendshapes: Record<string, number>;
    calibration: SwapCalibration;
    mirror: boolean;
    splitRatio: number;
    swapEnabled: boolean;
    mouthOpen?: number;
    backgroundMode?: BodyBackgroundMode;
    segMaskSource?: HTMLCanvasElement | null;
  }): void {
    const gl = this.gl;
    const canvas = gl.canvas as HTMLCanvasElement;
    const width = canvas.width;
    const height = canvas.height;
    this.ensureFboSize(width, height);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.BLEND);

    this.drawLiveBaseFrame({
      videoSource: params.videoSource,
      mirror: params.mirror,
      splitRatio: params.splitRatio,
      backgroundMode: params.backgroundMode,
      segMaskSource: params.segMaskSource,
      width,
      height,
    });

    if (!params.swapEnabled || !params.landmarks || !this.topology) {
      return;
    }

    if (this.frameCounter % 3 === 0) {
      this.liveStats = sampleFaceColorStats(
        params.videoSource,
        params.landmarks,
        this.probeCanvas,
        this.probeCtx
      );
    }
    this.frameCounter++;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.disable(gl.BLEND);

    const cal = params.calibration;
    const count = Math.min(468, params.landmarks.length);
    const centerPt = params.landmarks[1] ?? { x: 0.5, y: 0.5 };
    const posArr = new Float32Array(count * 2);
    const adjustedLandmarks: NormalizedPoint[] = new Array(count);

    for (let i = 0; i < count; i++) {
      const lx = centerPt.x + (params.landmarks[i].x - centerPt.x) * cal.maskScale;
      const ly =
        centerPt.y + (params.landmarks[i].y - centerPt.y) * cal.maskScale + cal.maskOffsetY;
      posArr[i * 2] = lx;
      posArr[i * 2 + 1] = ly;
      adjustedLandmarks[i] = { x: lx, y: ly, z: params.landmarks[i].z };
    }

    gl.useProgram(this.meshProgram);

    const mPos = gl.getAttribLocation(this.meshProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshPosVbo);
    gl.bufferData(gl.ARRAY_BUFFER, posArr, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(mPos);
    gl.vertexAttribPointer(mPos, 2, gl.FLOAT, false, 0, 0);

    const mUv = gl.getAttribLocation(this.meshProgram, 'a_srcUv');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshUvVbo);
    gl.enableVertexAttribArray(mUv);
    gl.vertexAttribPointer(mUv, 2, gl.FLOAT, false, 0, 0);

    const mFeather = gl.getAttribLocation(this.meshProgram, 'a_feather');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshFeatherVbo);
    gl.enableVertexAttribArray(mFeather);
    gl.vertexAttribPointer(mFeather, 1, gl.FLOAT, false, 0, 0);

    const mZone = gl.getAttribLocation(this.meshProgram, 'a_zone');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshZoneVbo);
    gl.enableVertexAttribArray(mZone);
    gl.vertexAttribPointer(mZone, 1, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.sourceFaceTex);
    gl.uniform1i(gl.getUniformLocation(this.meshProgram, 'u_srcTex'), 1);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.videoTex);
    gl.uniform1i(gl.getUniformLocation(this.meshProgram, 'u_videoTex'), 0);

    gl.uniform2f(
      gl.getUniformLocation(this.meshProgram, 'u_srcTexel'),
      1 / this.sourceWidth,
      1 / this.sourceHeight
    );
    gl.uniform2f(
      gl.getUniformLocation(this.meshProgram, 'u_liveTexel'),
      1 / width,
      1 / height
    );

    const s = this.sourceStats;
    const d = this.liveStats;

    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_mirror'), params.mirror ? 1.0 : 0.0);
    gl.uniform3f(gl.getUniformLocation(this.meshProgram, 'u_srcMean'), s.meanY, s.meanCb, s.meanCr);
    gl.uniform3f(gl.getUniformLocation(this.meshProgram, 'u_srcStd'), s.stdY, s.stdCb, s.stdCr);
    gl.uniform3f(gl.getUniformLocation(this.meshProgram, 'u_dstMean'), d.meanY, d.meanCb, d.meanCr);
    gl.uniform3f(gl.getUniformLocation(this.meshProgram, 'u_dstStd'), d.stdY, d.stdCb, d.stdCr);

    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_swapOpacity'), cal.swapOpacity);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_skinMatch'), cal.skinMatch);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_colorTemp'), cal.colorTemp);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_relight'), cal.relightStrength);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_featherRadius'), cal.featherRadius);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_jawBlend'), cal.jawBlend);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_foreheadBlend'), cal.foreheadBlend);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_sharpness'), cal.sharpness);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIbo);
    gl.drawElements(gl.TRIANGLES, this.topology.triangles.length, gl.UNSIGNED_SHORT, 0);

    this.punchEyeAndMouthHoles(
      adjustedLandmarks,
      params.blendshapes,
      cal,
      params.mirror,
      params.mouthOpen
    );

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(this.compositeProgram);
    const cPos = gl.getAttribLocation(this.compositeProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(cPos);
    gl.vertexAttribPointer(cPos, 2, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.fboTex);
    gl.uniform1i(gl.getUniformLocation(this.compositeProgram, 'u_fboTex'), 2);
    gl.uniform1f(gl.getUniformLocation(this.compositeProgram, 'u_splitRatio'), params.splitRatio);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  renderExternalSwappedCanvas(params: {
    rawVideoSource: HTMLVideoElement | HTMLCanvasElement;
    swappedSource: HTMLCanvasElement | HTMLImageElement | ImageBitmap;
    mirror: boolean;
    mirrorExternal?: boolean;
    splitRatio: number;
    swapEnabled: boolean;
    backgroundMode?: BodyBackgroundMode;
    segMaskSource?: HTMLCanvasElement | null;
  }): void {
    const gl = this.gl;
    const canvas = gl.canvas as HTMLCanvasElement;
    const width = canvas.width;
    const height = canvas.height;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);

    this.drawLiveBaseFrame({
      videoSource: params.rawVideoSource,
      mirror: params.mirror,
      splitRatio: params.splitRatio,
      backgroundMode: params.backgroundMode,
      segMaskSource: params.segMaskSource,
      width,
      height,
    });

    if (!params.swapEnabled) return;

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.neuralSwapTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, params.swappedSource);

    gl.useProgram(this.extCompositeProgram);
    const cPos = gl.getAttribLocation(this.extCompositeProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(cPos);
    gl.vertexAttribPointer(cPos, 2, gl.FLOAT, false, 0, 0);
    gl.uniform1i(gl.getUniformLocation(this.extCompositeProgram, 'u_extTex'), 2);
    gl.uniform1f(gl.getUniformLocation(this.extCompositeProgram, 'u_splitRatio'), params.splitRatio);
    gl.uniform1f(
      gl.getUniformLocation(this.extCompositeProgram, 'u_mirror'),
      params.mirrorExternal ? 1.0 : 0.0
    );
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  private punchEyeAndMouthHoles(
    landmarks: NormalizedPoint[],
    blendshapes: Record<string, number>,
    cal: SwapCalibration,
    mirror: boolean,
    mouthOpenOverride?: number
  ): void {
    const gl = this.gl;
    const positions: number[] = [];
    const punches: number[] = [];

    const addRingFan = (ring: number[], strength: number) => {
      if (strength <= 0.03) return;
      let cx = 0;
      let cy = 0;
      for (const idx of ring) {
        cx += landmarks[idx].x;
        cy += landmarks[idx].y;
      }
      cx /= ring.length;
      cy /= ring.length;

      for (let i = 0; i < ring.length; i++) {
        const a = landmarks[ring[i]];
        const b = landmarks[ring[(i + 1) % ring.length]];
        positions.push(cx, cy, a.x, a.y, b.x, b.y);
        punches.push(strength, 0.0, 0.0);
      }
    };

    const jawOpen = mouthOpenOverride ?? blendshapes.jawOpen ?? 0;

    if (cal.eyePassthrough > 0.05) {
      addRingFan(LEFT_EYE_RING, cal.eyePassthrough);
      addRingFan(RIGHT_EYE_RING, cal.eyePassthrough);
    }

    if (cal.mouthPassthrough > 0.05 && jawOpen > 0.06) {
      const speechBlend = Math.min(1, cal.mouthPassthrough * Math.min(1, (jawOpen - 0.06) * 3.4));
      addRingFan(INNER_MOUTH_RING, speechBlend);
    }

    if (positions.length === 0) return;

    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ZERO, gl.ONE, gl.ZERO, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.holeProgram);

    const hPos = gl.getAttribLocation(this.holeProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.holePosVbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(hPos);
    gl.vertexAttribPointer(hPos, 2, gl.FLOAT, false, 0, 0);

    const hPunch = gl.getAttribLocation(this.holeProgram, 'a_punch');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.holePunchVbo);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(punches), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(hPunch);
    gl.vertexAttribPointer(hPunch, 1, gl.FLOAT, false, 0, 0);

    gl.uniform1f(gl.getUniformLocation(this.holeProgram, 'u_mirror'), mirror ? 1.0 : 0.0);
    gl.drawArrays(gl.TRIANGLES, 0, positions.length / 2);
  }
}
