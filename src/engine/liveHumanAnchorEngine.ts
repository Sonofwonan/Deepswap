import { INNER_MOUTH_RING } from './faceMeshTopology';
import type { AudioLipValues } from './audioLipSync';
import type {
  BodyBackgroundMode,
  BroadcastExpression,
  FaceDetectionResult,
  NormalizedPoint,
  PoseTrackingResult,
  SwapCalibration,
} from '../types/studio';

const GRID_COLS = 84;
const GRID_ROWS = 84;

const ANCHOR_BG_VS = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
out vec2 v_coverUv;
uniform float u_srcAspect;
uniform float u_dstAspect;
void main() {
  vec2 uv = vec2(a_pos.x * 0.5 + 0.5, 1.0 - (a_pos.y * 0.5 + 0.5));
  v_uv = uv;
  vec2 centered = uv - 0.5;
  if (u_dstAspect > u_srcAspect) {
    centered.y *= u_srcAspect / max(0.01, u_dstAspect);
  } else {
    centered.x *= u_dstAspect / max(0.01, u_srcAspect);
  }
  v_coverUv = clamp(centered + 0.5, 0.0, 1.0);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const ANCHOR_BG_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec2 v_coverUv;
uniform sampler2D u_origTex;
uniform vec2 u_texel;
uniform int u_bgMode; // 0 = studio, 1 = chroma-green, 2 = blurred-room, 3 = original
out vec4 outColor;
void main() {
  if (u_bgMode == 1) {
    outColor = vec4(0.0, 1.0, 0.0, 1.0);
    return;
  }
  if (u_bgMode == 2 || u_bgMode == 3) {
    float blurPx = u_bgMode == 2 ? 14.0 : 6.0;
    vec2 r = u_texel * blurPx;
    vec3 col = (
      texture(u_origTex, v_coverUv).rgb * 0.20 +
      texture(u_origTex, v_coverUv + vec2(r.x, 0.0)).rgb * 0.12 +
      texture(u_origTex, v_coverUv - vec2(r.x, 0.0)).rgb * 0.12 +
      texture(u_origTex, v_coverUv + vec2(0.0, r.y)).rgb * 0.12 +
      texture(u_origTex, v_coverUv - vec2(0.0, r.y)).rgb * 0.12 +
      texture(u_origTex, v_coverUv + vec2(r.x, r.y)).rgb * 0.08 +
      texture(u_origTex, v_coverUv + vec2(-r.x, r.y)).rgb * 0.08 +
      texture(u_origTex, v_coverUv + vec2(r.x, -r.y)).rgb * 0.08 +
      texture(u_origTex, v_coverUv + vec2(-r.x, -r.y)).rgb * 0.08
    );
    float dim = u_bgMode == 2 ? 0.78 : 0.90;
    outColor = vec4(col * dim, 1.0);
    return;
  }
  vec2 centered = v_uv - vec2(0.5, 0.44);
  float radial = 1.0 - smoothstep(0.08, 0.85, length(centered));
  vec3 base = vec3(0.042, 0.052, 0.085);
  vec3 keyGlow = vec3(0.02, 0.15, 0.21) * smoothstep(0.75, 0.0, length(v_uv - vec2(0.28, 0.42)));
  vec3 fillGlow = vec3(0.11, 0.05, 0.09) * smoothstep(0.72, 0.0, length(v_uv - vec2(0.78, 0.48)));
  outColor = vec4(base + radial * vec3(0.06, 0.07, 0.11) + keyGlow * 0.42 + fillGlow * 0.30, 1.0);
}`;

const ANCHOR_MESH_VS = `#version 300 es
in vec2 a_pos;
in vec2 a_uv;
out vec2 v_uv;
void main() {
  v_uv = a_uv;
  gl_Position = vec4(a_pos.x * 2.0 - 1.0, 1.0 - a_pos.y * 2.0, 0.0, 1.0);
}`;

const ANCHOR_MESH_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_texel;
uniform float u_sharpness;
uniform float u_colorTemp;
uniform float u_relight;
uniform float u_isLivingVideo;
out vec4 outColor;
void main() {
  vec4 sampleCol = texture(u_tex, v_uv);
  float edgeX = u_isLivingVideo > 0.5 ? 1.0 : smoothstep(0.0, 0.045, v_uv.x) * smoothstep(0.0, 0.045, 1.0 - v_uv.x);
  float edgeTop = u_isLivingVideo > 0.5 ? 1.0 : smoothstep(0.0, 0.035, v_uv.y);
  float alpha = sampleCol.a * edgeX * edgeTop;
  if (alpha < 0.02) discard;
  vec3 rgb = sampleCol.rgb;
  if (u_sharpness > 0.01) {
    vec3 blur = (
      texture(u_tex, v_uv + vec2(u_texel.x * 1.4, 0.0)).rgb +
      texture(u_tex, v_uv - vec2(u_texel.x * 1.4, 0.0)).rgb +
      texture(u_tex, v_uv + vec2(0.0, u_texel.y * 1.4)).rgb +
      texture(u_tex, v_uv - vec2(0.0, u_texel.y * 1.4)).rgb
    ) * 0.25;
    rgb = clamp(rgb + (rgb - blur) * (u_sharpness * 1.1), 0.0, 1.0);
  }
  float studioShade = mix(1.0, 0.94 + 0.12 * smoothstep(0.85, 0.15, v_uv.y), u_relight * (u_isLivingVideo > 0.5 ? 0.35 : 1.0));
  rgb *= studioShade;
  rgb.r = clamp(rgb.r + u_colorTemp * 0.045, 0.0, 1.0);
  rgb.b = clamp(rgb.b - u_colorTemp * 0.045, 0.0, 1.0);
  outColor = vec4(rgb, alpha);
}`;

const MOUTH_CAVITY_VS = `#version 300 es
in vec2 a_pos;
in vec2 a_local;
out vec2 v_local;
void main() {
  v_local = a_local;
  gl_Position = vec4(a_pos.x * 2.0 - 1.0, 1.0 - a_pos.y * 2.0, 0.0, 1.0);
}`;

const MOUTH_CAVITY_FS = `#version 300 es
precision highp float;
in vec2 v_local;
uniform float u_open;
out vec4 outColor;
void main() {
  float dist = length(v_local);
  float edge = pow(1.0 - smoothstep(0.30, 0.98, dist), 1.35);
  vec3 deepCavity = vec3(0.075, 0.025, 0.030);
  vec3 lowerWarm = vec3(0.21, 0.075, 0.082);
  vec3 col = mix(deepCavity, lowerWarm, smoothstep(-0.1, 0.85, v_local.y) * 0.55);
  float opacity = edge * smoothstep(0.08, 0.34, u_open) * 0.84;
  outColor = vec4(col, opacity);
}`;

const EYELID_SHADE_VS = `#version 300 es
in vec2 a_pos;
in float a_strength;
out float v_strength;
void main() {
  v_strength = a_strength;
  gl_Position = vec4(a_pos.x * 2.0 - 1.0, 1.0 - a_pos.y * 2.0, 0.0, 1.0);
}`;

const EYELID_SHADE_FS = `#version 300 es
precision highp float;
in float v_strength;
out vec4 outColor;
void main() {
  outColor = vec4(0.08, 0.05, 0.04, clamp(v_strength, 0.0, 0.42));
}`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const s = gl.createShader(type)!;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(s);
    gl.deleteShader(s);
    throw new Error(`Anchor shader compile error: ${info}`);
  }
  return s;
}

function createProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const p = gl.createProgram()!;
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(`Anchor program link error: ${gl.getProgramInfoLog(p)}`);
  }
  return p;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

interface AnchorFeatureMetrics {
  noseX: number;
  noseY: number;
  faceCx: number;
  faceCy: number;
  faceRx: number;
  faceRy: number;
  neckX: number;
  neckY: number;
  eyeLX: number;
  eyeLY: number;
  eyeRX: number;
  eyeRY: number;
  eyeRadX: number;
  eyeRadY: number;
  browLX: number;
  browLY: number;
  browRX: number;
  browRY: number;
  mouthCx: number;
  mouthCy: number;
  mouthRx: number;
  mouthRy: number;
  chinX: number;
  chinY: number;
}

function computeFeatureMetrics(landmarks: NormalizedPoint[]): AnchorFeatureMetrics | null {
  if (landmarks.length < 400) return null;
  const nose = landmarks[1];
  const chin = landmarks[152];
  const top = landmarks[10];
  const leftC = landmarks[234];
  const rightC = landmarks[454];
  const eyeL = landmarks[159];
  const eyeR = landmarks[386];
  const browL = landmarks[105];
  const browR = landmarks[334];
  const upLip = landmarks[13];
  const loLip = landmarks[14];
  const mL = landmarks[61];
  const mR = landmarks[291];

  const faceCx = (leftC.x + rightC.x) * 0.5;
  const faceCy = (top.y + chin.y) * 0.5;
  const faceRx = Math.max(0.05, Math.abs(rightC.x - leftC.x) * 0.52);
  const faceRy = Math.max(0.06, Math.abs(chin.y - top.y) * 0.55);

  return {
    noseX: nose.x,
    noseY: nose.y,
    faceCx,
    faceCy,
    faceRx,
    faceRy,
    neckX: faceCx,
    neckY: clamp(chin.y + faceRy * 0.25, 0.05, 0.98),
    eyeLX: (landmarks[33].x + landmarks[133].x) * 0.5,
    eyeLY: (eyeL.y + landmarks[145].y) * 0.5,
    eyeRX: (landmarks[362].x + landmarks[263].x) * 0.5,
    eyeRY: (eyeR.y + landmarks[374].y) * 0.5,
    eyeRadX: Math.max(0.014, Math.abs(landmarks[133].x - landmarks[33].x) * 0.72),
    eyeRadY: Math.max(0.012, Math.abs(landmarks[145].y - eyeL.y) * 1.65),
    browLX: browL.x,
    browLY: browL.y,
    browRX: browR.x,
    browRY: browR.y,
    mouthCx: (mL.x + mR.x) * 0.5,
    mouthCy: (upLip.y + loLip.y) * 0.5,
    mouthRx: Math.max(0.025, Math.abs(mR.x - mL.x) * 0.58),
    mouthRy: Math.max(0.014, Math.abs(chin.y - upLip.y) * 0.36),
    chinX: chin.x,
    chinY: chin.y,
  };
}

export class LiveHumanAnchorEngine {
  readonly canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;

  private bgProgram: WebGLProgram;
  private meshProgram: WebGLProgram;
  private mouthProgram: WebGLProgram;
  private eyelidProgram: WebGLProgram;

  private quadVbo: WebGLBuffer;
  private meshPosVbo: WebGLBuffer;
  private meshUvVbo: WebGLBuffer;
  private meshIbo: WebGLBuffer;
  private mouthPosVbo: WebGLBuffer;
  private mouthLocalVbo: WebGLBuffer;
  private eyelidPosVbo: WebGLBuffer;
  private eyelidStrengthVbo: WebGLBuffer;

  private origTex: WebGLTexture;
  private cutoutTex: WebGLTexture;
  private liveFrameTex: WebGLTexture;

  private restUvs: Float32Array;
  private deformedPos: Float32Array;
  private triIndices: Uint16Array;

  private srcWidth = 512;
  private srcHeight = 512;
  private srcLandmarks: NormalizedPoint[] | null = null;
  private srcMetrics: AnchorFeatureMetrics | null = null;
  private hasSource = false;

  // Smoothed state across frames
  private sYaw = 0;
  private sPitch = 0;
  private sRoll = 0;
  private sBodyX = 0;
  private sBodyY = 0;
  private sBodyZoom = 1;
  private sMouthOpen = 0;
  private sMouthWidth = 0;
  private sMouthPucker = 0;
  private sSmile = 0;
  private sBrow = 0;
  private sBlinkL = 0;
  private sBlinkR = 0;
  private sGazeX = 0;
  private sGazeY = 0;
  private lastAutoBlinkMs = 0;

  constructor(width = 1280, height = 720) {
    this.canvas = document.createElement('canvas');
    this.canvas.width = width;
    this.canvas.height = height;
    const gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) throw new Error('WebGL2 unavailable for Live Human Anchor engine.');
    this.gl = gl;

    this.bgProgram = createProgram(gl, ANCHOR_BG_VS, ANCHOR_BG_FS);
    this.meshProgram = createProgram(gl, ANCHOR_MESH_VS, ANCHOR_MESH_FS);
    this.mouthProgram = createProgram(gl, MOUTH_CAVITY_VS, MOUTH_CAVITY_FS);
    this.eyelidProgram = createProgram(gl, EYELID_SHADE_VS, EYELID_SHADE_FS);

    this.quadVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );

    const vCount = (GRID_COLS + 1) * (GRID_ROWS + 1);
    this.restUvs = new Float32Array(vCount * 2);
    this.deformedPos = new Float32Array(vCount * 2);
    let ptr = 0;
    for (let r = 0; r <= GRID_ROWS; r++) {
      const v = r / GRID_ROWS;
      for (let c = 0; c <= GRID_COLS; c++) {
        const u = c / GRID_COLS;
        this.restUvs[ptr] = u;
        this.restUvs[ptr + 1] = v;
        ptr += 2;
      }
    }

    const tris: number[] = [];
    const stride = GRID_COLS + 1;
    for (let r = 0; r < GRID_ROWS; r++) {
      for (let c = 0; c < GRID_COLS; c++) {
        const a = r * stride + c;
        const b = a + 1;
        const d = a + stride;
        const e = d + 1;
        tris.push(a, b, d, b, e, d);
      }
    }
    this.triIndices = new Uint16Array(tris);

    this.meshPosVbo = gl.createBuffer()!;
    this.meshUvVbo = gl.createBuffer()!;
    this.meshIbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshUvVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.restUvs, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.triIndices, gl.STATIC_DRAW);

    this.mouthPosVbo = gl.createBuffer()!;
    this.mouthLocalVbo = gl.createBuffer()!;
    this.eyelidPosVbo = gl.createBuffer()!;
    this.eyelidStrengthVbo = gl.createBuffer()!;

    this.origTex = this.createTex();
    this.cutoutTex = this.createTex();
    this.liveFrameTex = this.createTex();
  }

  private createTex(): WebGLTexture {
    const gl = this.gl;
    const t = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return t;
  }

  resize(width: number, height: number): void {
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
  }

  clearSource(): void {
    this.hasSource = false;
    this.srcLandmarks = null;
    this.srcMetrics = null;
  }

  setSourceAnchor(
    origImg: HTMLImageElement,
    landmarks: NormalizedPoint[],
    cutoutImg?: HTMLImageElement | null
  ): void {
    const gl = this.gl;
    this.srcWidth = origImg.naturalWidth || origImg.width || 512;
    this.srcHeight = origImg.naturalHeight || origImg.height || 512;
    this.srcLandmarks = landmarks;

    gl.bindTexture(gl.TEXTURE_2D, this.origTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, origImg);

    gl.bindTexture(gl.TEXTURE_2D, this.cutoutTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, cutoutImg ?? origImg);

    this.srcMetrics = computeFeatureMetrics(landmarks);
    this.hasSource = true;
  }

  private solveDrivingSignals(params: {
    face: FaceDetectionResult | null;
    pose: PoseTrackingResult | null;
    audioLip: AudioLipValues;
    calibration: SwapCalibration;
    expression: BroadcastExpression;
    mirror: boolean;
    nowMs: number;
    dt: number;
    livingVideoScale?: number;
  }): void {
    const cal = params.calibration;
    const dt = Math.min(0.08, Math.max(0.005, params.dt));
    const headAlpha = 1 - Math.exp(-(4 + (1 - cal.headSmoothing) * 20) * dt);
    const mouthAlpha = 1 - Math.exp(-(8 + cal.lipResponsiveness * 28) * dt);
    const motionDamp = params.livingVideoScale ?? 1.0;

    const f = params.face;
    const b = f?.blendshapes ?? {};
    const sx = params.mirror ? -1 : 1;

    let targetYaw = 0;
    let targetPitch = 0;
    let targetRoll = 0;
    let targetBodyX = 0;
    let targetBodyY = 0;
    let targetBodyZoom = params.livingVideoScale ? 1.02 : 1.04;

    if (f && f.landmarks.length >= 400) {
      const lm = f.landmarks;
      const nose = lm[1];
      const lCheek = lm[234];
      const rCheek = lm[454];
      const top = lm[10];
      const chin = lm[152];
      const lEye = lm[33];
      const rEye = lm[263];

      const cheekMidX = (lCheek.x + rCheek.x) * 0.5;
      const faceW = Math.max(0.06, Math.abs(rCheek.x - lCheek.x));
      const faceH = Math.max(0.08, Math.abs(chin.y - top.y));

      targetYaw = clamp(((nose.x - cheekMidX) / faceW) * sx * 1.9 * motionDamp, -0.52, 0.52);
      const eyeMidY = (lEye.y + rEye.y) * 0.5;
      const noseVertRatio = (nose.y - eyeMidY) / faceH;
      targetPitch = clamp((noseVertRatio - 0.25) * 2.1 * motionDamp, -0.38, 0.38);
      targetRoll = clamp(
        Math.atan2(rEye.y - lEye.y, rEye.x - lEye.x) * sx * 1.15 * motionDamp,
        -0.42,
        0.42
      );

      if (!params.livingVideoScale) {
        const poseLm = params.pose?.landmarks;
        if (poseLm && poseLm.length > 12 && (poseLm[11].visibility ?? 0) > 0.4 && (poseLm[12].visibility ?? 0) > 0.4) {
          const shMidX = (poseLm[11].x + poseLm[12].x) * 0.5;
          const shMidY = (poseLm[11].y + poseLm[12].y) * 0.5;
          const shWidth = Math.abs(poseLm[12].x - poseLm[11].x);
          targetBodyX = clamp((shMidX - 0.5) * sx * 0.65 * cal.bodyMotionGain, -0.28, 0.28);
          targetBodyY = clamp((shMidY - 0.68) * 0.48 * cal.bodyMotionGain, -0.18, 0.18);
          targetBodyZoom = clamp(1.04 + (shWidth - 0.36) * 0.52 * cal.bodyMotionGain, 0.86, 1.24);
        } else {
          targetBodyX = clamp((nose.x - 0.5) * sx * 0.55 * cal.bodyMotionGain, -0.24, 0.24);
          targetBodyY = clamp((nose.y - 0.46) * 0.42 * cal.bodyMotionGain, -0.16, 0.16);
          targetBodyZoom = clamp(1.04 + (faceH - 0.36) * 0.45 * cal.bodyMotionGain, 0.88, 1.22);
        }
      } else {
        targetBodyX = clamp((nose.x - 0.5) * sx * 0.04 * cal.bodyMotionGain, -0.025, 0.025);
        targetBodyY = clamp((nose.y - 0.46) * 0.03 * cal.bodyMotionGain, -0.018, 0.018);
        targetBodyZoom = 1.035;
      }
    } else {
      const t = params.nowMs * 0.001;
      targetBodyY = params.livingVideoScale ? 0 : Math.sin(t * 1.4) * 0.008;
      targetYaw = params.livingVideoScale ? 0 : Math.sin(t * 0.65) * 0.04;
      targetBodyZoom = params.livingVideoScale ? 1.01 : 1.04;
    }

    this.sYaw = lerp(this.sYaw, targetYaw, headAlpha);
    this.sPitch = lerp(this.sPitch, targetPitch, headAlpha);
    this.sRoll = lerp(this.sRoll, targetRoll, headAlpha);
    this.sBodyX = lerp(this.sBodyX, targetBodyX, headAlpha * 0.85);
    this.sBodyY = lerp(this.sBodyY, targetBodyY, headAlpha * 0.85);
    this.sBodyZoom = lerp(this.sBodyZoom, targetBodyZoom, headAlpha * 0.75);

    const camJaw = clamp((b.jawOpen ?? 0) * 1.95, 0, 1);
    const camFunnel = clamp((b.mouthFunnel ?? 0) * 1.2 + (b.mouthPucker ?? 0) * 0.8, 0, 1);
    const camSmile = clamp(((b.mouthSmileLeft ?? 0) + (b.mouthSmileRight ?? 0)) * 0.65, 0, 1);

    const micActive = params.audioLip.active;
    const micOpen = micActive
      ? clamp(params.audioLip.aa * 1.3 + params.audioLip.oh * 0.95 + params.audioLip.volume * 0.55, 0, 1)
      : 0;
    const micPucker = micActive ? clamp(params.audioLip.oh * 1.1, 0, 1) : 0;
    const micWide = micActive ? clamp(params.audioLip.ih * 1.15, 0, 1) : 0;

    let rawOpen = camJaw;
    let rawPucker = camFunnel;
    let rawWide = camSmile;

    if (cal.lipSyncSource === 'mic' && micActive) {
      rawOpen = micOpen;
      rawPucker = micPucker;
      rawWide = Math.max(camSmile * 0.4, micWide);
    } else if (cal.lipSyncSource === 'hybrid') {
      rawOpen = micActive ? Math.max(camJaw, micOpen) : camJaw;
      rawPucker = micActive ? Math.max(camFunnel, micPucker) : camFunnel;
      rawWide = micActive ? Math.max(camSmile, micWide * 0.8) : camSmile;
    }

    let exprSmile = 0;
    let exprBrow = 0;
    let exprWide = 0;
    if (params.expression === 'smile') {
      exprSmile = 0.55;
      exprBrow = 0.18;
    } else if (params.expression === 'serious') {
      exprSmile = -0.22;
      exprBrow = -0.28;
    } else if (params.expression === 'surprised') {
      exprBrow = 0.72;
      exprWide = 0.4;
      rawOpen = Math.max(rawOpen, 0.35);
    }

    const camBrow =
      ((b.browInnerUp ?? 0) + (b.browOuterUpLeft ?? 0) + (b.browOuterUpRight ?? 0)) * 0.45 -
      ((b.browDownLeft ?? 0) + (b.browDownRight ?? 0)) * 0.45;

    const targetOpen = clamp(rawOpen * cal.mouthOpenScale * cal.expressionIntensity, 0, 0.78);
    const targetSmile = clamp(
      (rawWide + exprSmile) * cal.expressionIntensity,
      -0.35,
      1.05
    );
    const targetPucker = clamp(rawPucker * cal.expressionIntensity, 0, 1.0);
    const targetBrow = clamp((camBrow + exprBrow) * cal.expressionIntensity, -0.5, 1.0);

    this.sMouthOpen = lerp(this.sMouthOpen, targetOpen, mouthAlpha);
    this.sSmile = lerp(this.sSmile, targetSmile, mouthAlpha);
    this.sMouthPucker = lerp(this.sMouthPucker, targetPucker, mouthAlpha);
    this.sBrow = lerp(this.sBrow, targetBrow, mouthAlpha * 0.85);
    this.sMouthWidth = lerp(this.sMouthWidth, rawWide * 0.5 + exprWide * 0.25, mouthAlpha);

    const rawBlinkL = clamp(((b.eyeBlinkLeft ?? 0) - 0.14) * 1.4 * cal.blinkSensitivity, 0, 1);
    const rawBlinkR = clamp(((b.eyeBlinkRight ?? 0) - 0.14) * 1.4 * cal.blinkSensitivity, 0, 1);
    let targetBL = params.mirror ? rawBlinkR : rawBlinkL;
    let targetBR = params.mirror ? rawBlinkL : rawBlinkR;

    if (cal.symmetricalBlink) {
      const avg = (targetBL + targetBR) * 0.5;
      targetBL = avg;
      targetBR = avg;
    }

    if (cal.autoBlink && !f) {
      if (params.nowMs - this.lastAutoBlinkMs > 3400) {
        this.lastAutoBlinkMs = params.nowMs;
      }
      const sinceBlink = params.nowMs - this.lastAutoBlinkMs;
      if (sinceBlink < 190) {
        const pulse = Math.sin((sinceBlink / 190) * Math.PI);
        targetBL = Math.max(targetBL, pulse);
        targetBR = Math.max(targetBR, pulse);
      }
    }

    this.sBlinkL = lerp(this.sBlinkL, targetBL, 0.48);
    this.sBlinkR = lerp(this.sBlinkR, targetBR, 0.48);

    const rawGazeX =
      ((b.eyeLookOutLeft ?? 0) - (b.eyeLookInLeft ?? 0) + (b.eyeLookInRight ?? 0) - (b.eyeLookOutRight ?? 0)) *
      0.5 *
      sx;
    const rawGazeY =
      ((b.eyeLookDownLeft ?? 0) - (b.eyeLookUpLeft ?? 0) + (b.eyeLookDownRight ?? 0) - (b.eyeLookUpRight ?? 0)) *
      0.5;
    const gazeFollow = 1 - cal.eyeContactLock;
    this.sGazeX = lerp(this.sGazeX, rawGazeX * gazeFollow, 0.25);
    this.sGazeY = lerp(this.sGazeY, rawGazeY * gazeFollow, 0.25);
  }

  private drawDeformedHumanMesh(params: {
    tex: WebGLTexture;
    texW: number;
    texH: number;
    metrics: AnchorFeatureMetrics | null;
    landmarks: NormalizedPoint[] | null;
    calibration: SwapCalibration;
    isLivingVideo: boolean;
    stageOffsetY: number;
    scaleXFit: number;
    scaleYFit: number;
  }): void {
    const gl = this.gl;
    const cal = params.calibration;
    const m = params.metrics;
    const vCount = (GRID_COLS + 1) * (GRID_ROWS + 1);
    const cosR = Math.cos(this.sRoll * 0.75);
    const sinR = Math.sin(this.sRoll * 0.75);
    const edgeLock = params.isLivingVideo;

    const mapPoint = (u: number, v: number): [number, number] => {
      let px = u;
      let py = v;

      if (m) {
        const dxFace = (u - m.faceCx) / m.faceRx;
        const dyFace = (v - m.faceCy) / m.faceRy;
        const faceDist2 = dxFace * dxFace + dyFace * dyFace;
        const headWeight = Math.exp(-faceDist2 * (edgeLock ? 0.52 : 0.34));
        const innerFaceWeight = Math.exp(-faceDist2 * 0.95);
        const edgeFade = edgeLock
          ? clamp(Math.min(u, 1 - u, v, 1 - v) * 8.0, 0, 1)
          : 1;

        if (headWeight * edgeFade > 0.01) {
          const rx = px - m.neckX;
          const ry = py - m.neckY;
          const rotX = rx * cosR - ry * sinR;
          const rotY = rx * sinR + ry * cosR;
          px = lerp(px, m.neckX + rotX, headWeight * edgeFade * (edgeLock ? 0.72 : 0.92));
          py = lerp(py, m.neckY + rotY, headWeight * edgeFade * (edgeLock ? 0.72 : 0.92));
        }

        px += this.sYaw * m.faceRx * (0.28 * headWeight + 0.34 * innerFaceWeight) * edgeFade;
        py += this.sPitch * m.faceRy * (0.25 * headWeight + 0.30 * innerFaceWeight) * edgeFade;

        if (!edgeLock) {
          const bodyTiltShift = (0.85 - v) * this.sYaw * 0.032 * cal.bodyMotionGain;
          px += bodyTiltShift;
        }

        const chinCutoff = edgeLock
          ? clamp((m.chinY + m.faceRy * 0.08 - v) / (m.faceRy * 0.16), 0, 1)
          : 1;

        const mouthDx = (u - m.mouthCx) / (m.mouthRx * 1.18);
        const mouthDy = (v - m.mouthCy) / (m.mouthRy * 1.25);
        const mouthDist2 = mouthDx * mouthDx + mouthDy * mouthDy;

        if (v <= m.mouthCy + m.mouthRy * 0.15) {
          const upW = Math.exp(-mouthDist2 * 2.2) * chinCutoff;
          py -= this.sMouthOpen * m.faceRy * 0.02 * upW;
        }

        if (v >= m.mouthCy - m.mouthRy * 0.08 && v <= m.chinY + m.faceRy * 0.12) {
          const jawDx = (u - m.mouthCx) / (m.faceRx * 0.56);
          const jawDy = (v - m.mouthCy) / (m.faceRy * 0.62);
          const jawW = Math.exp(-(jawDx * jawDx + jawDy * jawDy) * 1.65) * chinCutoff;
          const lowerLipW = Math.exp(-mouthDist2 * 2.0) * chinCutoff;
          const lipAmp = edgeLock ? 0.068 : 0.11;
          const jawAmp = edgeLock ? 0.038 : 0.07;
          py += this.sMouthOpen * m.faceRy * (lipAmp * lowerLipW + jawAmp * jawW);
        }

        const cornerW = Math.exp(-mouthDist2 * 1.75) * chinCutoff;
        const xFromMouth = u - m.mouthCx;
        px += xFromMouth * (this.sSmile * 0.12 + this.sMouthWidth * 0.07 - this.sMouthPucker * 0.18) * cornerW;
        py -= this.sSmile * m.faceRy * 0.032 * cornerW * Math.min(1, Math.abs(mouthDx) * 1.3);

        const blDx = (u - m.browLX) / (m.eyeRadX * 1.4);
        const blDy = (v - m.browLY) / (m.eyeRadY * 2.2);
        const blW = Math.exp(-(blDx * blDx + blDy * blDy) * 1.4);
        const brDx = (u - m.browRX) / (m.eyeRadX * 1.4);
        const brDy = (v - m.browRY) / (m.eyeRadY * 2.2);
        const brW = Math.exp(-(brDx * brDx + brDy * brDy) * 1.4);
        py -= this.sBrow * m.faceRy * 0.05 * (blW + brW);

        const elDx = (u - m.eyeLX) / m.eyeRadX;
        const elDy = (v - m.eyeLY) / m.eyeRadY;
        const elW = Math.exp(-(elDx * elDx + elDy * elDy) * 1.55);
        if (v <= m.eyeLY + m.eyeRadY * 0.25) {
          py += this.sBlinkL * m.eyeRadY * 0.55 * elW;
        }

        const erDx = (u - m.eyeRX) / m.eyeRadX;
        const erDy = (v - m.eyeRY) / m.eyeRadY;
        const erW = Math.exp(-(erDx * erDx + erDy * erDy) * 1.55);
        if (v <= m.eyeRY + m.eyeRadY * 0.25) {
          py += this.sBlinkR * m.eyeRadY * 0.55 * erW;
        }

        const irisL = Math.exp(-(elDx * elDx + elDy * elDy) * 2.8) * (1 - this.sBlinkL);
        const irisR = Math.exp(-(erDx * erDx + erDy * erDy) * 2.8) * (1 - this.sBlinkR);
        px += this.sGazeX * m.eyeRadX * 0.28 * (irisL + irisR);
        py += this.sGazeY * m.eyeRadY * 0.24 * (irisL + irisR);
      }

      const stageX = 0.5 + this.sBodyX + (px - 0.5) * params.scaleXFit;
      const stageY = params.stageOffsetY + this.sBodyY + (py - 0.5) * params.scaleYFit;
      return [stageX, stageY];
    };

    for (let i = 0; i < vCount; i++) {
      const u = this.restUvs[i * 2];
      const v = this.restUvs[i * 2 + 1];
      const [sxPt, syPt] = mapPoint(u, v);
      this.deformedPos[i * 2] = sxPt;
      this.deformedPos[i * 2 + 1] = syPt;
    }

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.meshProgram);

    const aPos = gl.getAttribLocation(this.meshProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshPosVbo);
    gl.bufferData(gl.ARRAY_BUFFER, this.deformedPos, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const aUv = gl.getAttribLocation(this.meshProgram, 'a_uv');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.meshUvVbo);
    gl.enableVertexAttribArray(aUv);
    gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 0, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, params.tex);
    gl.uniform1i(gl.getUniformLocation(this.meshProgram, 'u_tex'), 1);
    gl.uniform2f(
      gl.getUniformLocation(this.meshProgram, 'u_texel'),
      1 / Math.max(1, params.texW),
      1 / Math.max(1, params.texH)
    );
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_sharpness'), cal.sharpness);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_colorTemp'), cal.colorTemp);
    gl.uniform1f(gl.getUniformLocation(this.meshProgram, 'u_relight'), cal.relightStrength);
    gl.uniform1f(
      gl.getUniformLocation(this.meshProgram, 'u_isLivingVideo'),
      params.isLivingVideo ? 1.0 : 0.0
    );

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.meshIbo);
    gl.drawElements(gl.TRIANGLES, this.triIndices.length, gl.UNSIGNED_SHORT, 0);

    if (m && params.landmarks && this.sMouthOpen > 0.1) {
      const mouthTris: number[] = [];
      const mouthLocals: number[] = [];
      const rawRing: Array<[number, number]> = [];

      let mCx = 0;
      let mCy = 0;
      for (const idx of INNER_MOUTH_RING) {
        const lm = params.landmarks[idx];
        if (!lm) continue;
        const [px, py] = mapPoint(lm.x, lm.y);
        rawRing.push([px, py]);
        mCx += px;
        mCy += py;
      }
      if (rawRing.length >= 6) {
        mCx /= rawRing.length;
        mCy /= rawRing.length;

        const ringPts = rawRing.map(([px, py]) => [
          mCx + (px - mCx) * 0.78,
          mCy + (py - mCy) * 0.78,
        ] as [number, number]);

        let maxDx = 0.004;
        let maxDy = 0.004;
        for (const pt of ringPts) {
          maxDx = Math.max(maxDx, Math.abs(pt[0] - mCx));
          maxDy = Math.max(maxDy, Math.abs(pt[1] - mCy));
        }

        for (let i = 0; i < ringPts.length; i++) {
          const a = ringPts[i];
          const bPt = ringPts[(i + 1) % ringPts.length];
          mouthTris.push(mCx, mCy, a[0], a[1], bPt[0], bPt[1]);
          mouthLocals.push(
            0,
            0,
            (a[0] - mCx) / maxDx,
            (a[1] - mCy) / maxDy,
            (bPt[0] - mCx) / maxDx,
            (bPt[1] - mCy) / maxDy
          );
        }

        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.useProgram(this.mouthProgram);
        const mp = gl.getAttribLocation(this.mouthProgram, 'a_pos');
        gl.bindBuffer(gl.ARRAY_BUFFER, this.mouthPosVbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mouthTris), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(mp);
        gl.vertexAttribPointer(mp, 2, gl.FLOAT, false, 0, 0);

        const ml = gl.getAttribLocation(this.mouthProgram, 'a_local');
        gl.bindBuffer(gl.ARRAY_BUFFER, this.mouthLocalVbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(mouthLocals), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(ml);
        gl.vertexAttribPointer(ml, 2, gl.FLOAT, false, 0, 0);

        gl.uniform1f(gl.getUniformLocation(this.mouthProgram, 'u_open'), this.sMouthOpen);
        gl.drawArrays(gl.TRIANGLES, 0, mouthTris.length / 2);
      }
    }

    if (m && (this.sBlinkL > 0.12 || this.sBlinkR > 0.12)) {
      const lidPos: number[] = [];
      const lidStr: number[] = [];
      const addEyeCrease = (cx: number, cy: number, rx: number, ry: number, blink: number) => {
        if (blink <= 0.12) return;
        const [sxC, syC] = mapPoint(cx, cy + ry * 0.08);
        const segs = 10;
        const rStageX = rx * params.scaleXFit * 0.92;
        const rStageY = ry * params.scaleYFit * 0.55;
        for (let i = 0; i < segs; i++) {
          const a0 = (i / segs) * Math.PI * 2;
          const a1 = ((i + 1) / segs) * Math.PI * 2;
          lidPos.push(
            sxC,
            syC,
            sxC + Math.cos(a0) * rStageX,
            syC + Math.sin(a0) * rStageY,
            sxC + Math.cos(a1) * rStageX,
            syC + Math.sin(a1) * rStageY
          );
          lidStr.push(blink * 0.34, 0, 0);
        }
      };
      addEyeCrease(m.eyeLX, m.eyeLY, m.eyeRadX, m.eyeRadY, this.sBlinkL);
      addEyeCrease(m.eyeRX, m.eyeRY, m.eyeRadX, m.eyeRadY, this.sBlinkR);

      if (lidPos.length > 0) {
        gl.useProgram(this.eyelidProgram);
        const ep = gl.getAttribLocation(this.eyelidProgram, 'a_pos');
        gl.bindBuffer(gl.ARRAY_BUFFER, this.eyelidPosVbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lidPos), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(ep);
        gl.vertexAttribPointer(ep, 2, gl.FLOAT, false, 0, 0);

        const es = gl.getAttribLocation(this.eyelidProgram, 'a_strength');
        gl.bindBuffer(gl.ARRAY_BUFFER, this.eyelidStrengthVbo);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lidStr), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(es);
        gl.vertexAttribPointer(es, 1, gl.FLOAT, false, 0, 0);

        gl.drawArrays(gl.TRIANGLES, 0, lidPos.length / 2);
      }
    }
  }

  renderLivingVideoFrame(params: {
    baseFrame: HTMLVideoElement | HTMLCanvasElement;
    baseFaceLandmarks: NormalizedPoint[] | null;
    driverFace: FaceDetectionResult | null;
    audioLip: AudioLipValues;
    calibration: SwapCalibration;
    expression: BroadcastExpression;
    mirror: boolean;
    nowMs: number;
    dt: number;
  }): { mouthOpen: number; blinkL: number; blinkR: number } {
    const gl = this.gl;
    const width = this.canvas.width;
    const height = this.canvas.height;

    const frameW =
      params.baseFrame instanceof HTMLVideoElement
        ? params.baseFrame.videoWidth || 1280
        : params.baseFrame.width || 1280;
    const frameH =
      params.baseFrame instanceof HTMLVideoElement
        ? params.baseFrame.videoHeight || 720
        : params.baseFrame.height || 720;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.BLEND);
    gl.clearColor(0.04, 0.05, 0.08, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.bindTexture(gl.TEXTURE_2D, this.liveFrameTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, params.baseFrame);

    this.solveDrivingSignals({
      face: params.driverFace,
      pose: null,
      audioLip: params.audioLip,
      calibration: params.calibration,
      expression: params.expression,
      mirror: params.mirror,
      nowMs: params.nowMs,
      dt: params.dt,
      livingVideoScale: 0.55,
    });

    const srcAspect = frameW / Math.max(1, frameH);
    const dstAspect = width / Math.max(1, height);
    const baseMetrics = params.baseFaceLandmarks
      ? computeFeatureMetrics(params.baseFaceLandmarks)
      : null;

    // Render soft blurred ambient fill behind portrait/square clips so full head & eyes are never zoomed off-screen
    if (srcAspect < dstAspect * 0.92) {
      gl.useProgram(this.bgProgram);
      const bPos = gl.getAttribLocation(this.bgProgram, 'a_pos');
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
      gl.enableVertexAttribArray(bPos);
      gl.vertexAttribPointer(bPos, 2, gl.FLOAT, false, 0, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.liveFrameTex);
      gl.uniform1i(gl.getUniformLocation(this.bgProgram, 'u_origTex'), 0);
      gl.uniform2f(gl.getUniformLocation(this.bgProgram, 'u_texel'), 1 / width, 1 / height);
      gl.uniform1f(gl.getUniformLocation(this.bgProgram, 'u_srcAspect'), srcAspect);
      gl.uniform1f(gl.getUniformLocation(this.bgProgram, 'u_dstAspect'), dstAspect);
      gl.uniform1i(gl.getUniformLocation(this.bgProgram, 'u_bgMode'), 2);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }

    const coverScale =
      srcAspect < dstAspect * 0.92
        ? this.sBodyZoom
        : this.sBodyZoom;
    const scaleXFit = (srcAspect / Math.max(0.1, dstAspect)) * coverScale;
    const scaleYFit = coverScale;

    let stageOffsetY = 0.5;
    if (baseMetrics) {
      const headTop = baseMetrics.faceCy - baseMetrics.faceRy * 1.15;
      const topOnStage = 0.5 + (headTop - 0.5) * scaleYFit;
      if (topOnStage < 0.04) {
        stageOffsetY = clamp(0.5 + (0.04 - topOnStage), 0.5, 0.72);
      }
    }

    this.drawDeformedHumanMesh({
      tex: this.liveFrameTex,
      texW: frameW,
      texH: frameH,
      metrics: baseMetrics,
      landmarks: params.baseFaceLandmarks,
      calibration: params.calibration,
      isLivingVideo: true,
      stageOffsetY,
      scaleXFit,
      scaleYFit,
    });

    return {
      mouthOpen: this.sMouthOpen,
      blinkL: this.sBlinkL,
      blinkR: this.sBlinkR,
    };
  }

  renderFrame(params: {
    face: FaceDetectionResult | null;
    pose: PoseTrackingResult | null;
    audioLip: AudioLipValues;
    calibration: SwapCalibration;
    backgroundMode: BodyBackgroundMode;
    expression: BroadcastExpression;
    mirror: boolean;
    nowMs: number;
    dt: number;
  }): { mouthOpen: number; blinkL: number; blinkR: number } {
    const gl = this.gl;
    const width = this.canvas.width;
    const height = this.canvas.height;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.BLEND);
    gl.clearColor(0.04, 0.05, 0.08, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (!this.hasSource || !this.srcMetrics || !this.srcLandmarks) {
      return { mouthOpen: 0, blinkL: 0, blinkR: 0 };
    }

    const bgInt =
      params.backgroundMode === 'chroma-green'
        ? 1
        : params.backgroundMode === 'blurred-room'
          ? 2
          : params.backgroundMode === 'original'
            ? 3
            : 0;

    const srcAspect = this.srcWidth / Math.max(1, this.srcHeight);
    const dstAspect = width / Math.max(1, height);

    gl.useProgram(this.bgProgram);
    const bPos = gl.getAttribLocation(this.bgProgram, 'a_pos');
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadVbo);
    gl.enableVertexAttribArray(bPos);
    gl.vertexAttribPointer(bPos, 2, gl.FLOAT, false, 0, 0);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.origTex);
    gl.uniform1i(gl.getUniformLocation(this.bgProgram, 'u_origTex'), 0);
    gl.uniform2f(gl.getUniformLocation(this.bgProgram, 'u_texel'), 1 / width, 1 / height);
    gl.uniform1f(gl.getUniformLocation(this.bgProgram, 'u_srcAspect'), srcAspect);
    gl.uniform1f(gl.getUniformLocation(this.bgProgram, 'u_dstAspect'), dstAspect);
    gl.uniform1i(gl.getUniformLocation(this.bgProgram, 'u_bgMode'), bgInt);
    gl.drawArrays(gl.TRIANGLES, 0, 6);

    this.solveDrivingSignals({
      face: params.face,
      pose: params.pose,
      audioLip: params.audioLip,
      calibration: params.calibration,
      expression: params.expression,
      mirror: params.mirror,
      nowMs: params.nowMs,
      dt: params.dt,
    });

    const scaleXFit = (srcAspect / dstAspect) * this.sBodyZoom;
    const scaleYFit = this.sBodyZoom;

    this.drawDeformedHumanMesh({
      tex: this.cutoutTex,
      texW: this.srcWidth,
      texH: this.srcHeight,
      metrics: this.srcMetrics,
      landmarks: this.srcLandmarks,
      calibration: params.calibration,
      isLivingVideo: false,
      stageOffsetY: 0.52,
      scaleXFit,
      scaleYFit,
    });

    return {
      mouthOpen: this.sMouthOpen,
      blinkL: this.sBlinkL,
      blinkR: this.sBlinkR,
    };
  }
}
