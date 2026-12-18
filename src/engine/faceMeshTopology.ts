import type { NormalizedPoint } from '../types/studio';

// MediaPipe FaceMesh outer face oval perimeter (ordered clockwise)
export const FACE_OVAL_INDICES = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
  400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
  54, 103, 67, 109,
];

// Topmost forehead/hairline row trimmed to 0 alpha so source hair bangs never paste onto target forehead
export const HAIRLINE_TRIM_INDICES = new Set([
  10, 338, 297, 332, 284, 251, 21, 54, 103, 67, 109, 162, 389,
]);

// Inner eye socket & inner mouth rings for optional natural eye/teeth passthrough
export const LEFT_EYE_RING = [
  33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
export const RIGHT_EYE_RING = [
  362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
];
export const INNER_MOUTH_RING = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
];

export const FOREHEAD_INDICES = new Set([
  10, 338, 297, 332, 284, 251, 109, 67, 103, 54, 21, 151, 9, 8, 107, 66, 105, 63,
  70, 336, 296, 334, 293, 300, 337, 299, 333, 298, 301, 108, 69, 104, 68, 71,
]);

export const JAW_INDICES = new Set([
  152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 377, 400, 378, 379, 365,
  397, 288, 361, 323, 454, 175, 199, 200, 18, 83, 182, 194, 32, 140, 170, 169,
  210, 214, 192, 213, 147, 187, 207, 430, 434, 416, 433, 376, 411, 427, 208, 428,
]);

// Explicit pure-skin cheek & nose-bridge sample landmarks (avoids beard, eyes, hair, and background)
export const SKIN_SAMPLE_LANDMARKS = [
  50, 101, 118, 119, 100, 47, 126, 205, 36, // Left cheek
  280, 330, 347, 348, 329, 277, 355, 425, 266, // Right cheek
  6, 197, 195, 5, 4, 168, // Nose bridge
];

export interface MeshTopology {
  triangles: Uint16Array;
  vertexFeather: Float32Array;
  vertexZone: Float32Array;
  eyeTriangles: Uint16Array;
  mouthTriangles: Uint16Array;
}

function pointInPolygon(x: number, y: number, poly: Array<{ x: number; y: number }>): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function computeDelaunay(points: Array<{ x: number; y: number }>): number[] {
  const n = points.length;
  const pts = [
    ...points,
    { x: -10, y: -10 },
    { x: 10, y: -10 },
    { x: 0, y: 10 },
  ];

  interface Tri {
    a: number;
    b: number;
    c: number;
    cx: number;
    cy: number;
    r2: number;
  }

  function makeTri(a: number, b: number, c: number): Tri | null {
    const pa = pts[a];
    const pb = pts[b];
    const pc = pts[c];
    const d = 2 * (pa.x * (pb.y - pc.y) + pb.x * (pc.y - pa.y) + pc.x * (pa.y - pb.y));
    if (Math.abs(d) < 1e-12) return null;
    const pa2 = pa.x * pa.x + pa.y * pa.y;
    const pb2 = pb.x * pb.x + pb.y * pb.y;
    const pc2 = pc.x * pc.x + pc.y * pc.y;
    const cx = (pa2 * (pb.y - pc.y) + pb2 * (pc.y - pa.y) + pc2 * (pa.y - pb.y)) / d;
    const cy = (pa2 * (pc.x - pb.x) + pb2 * (pa.x - pc.x) + pc2 * (pb.x - pa.x)) / d;
    const dx = pa.x - cx;
    const dy = pa.y - cy;
    return { a, b, c, cx, cy, r2: dx * dx + dy * dy };
  }

  const superTri = makeTri(n, n + 1, n + 2);
  let triangles: Tri[] = superTri ? [superTri] : [];

  for (let i = 0; i < n; i++) {
    const p = pts[i];
    const bad: Tri[] = [];
    const good: Tri[] = [];

    for (const t of triangles) {
      const dist2 = (p.x - t.cx) * (p.x - t.cx) + (p.y - t.cy) * (p.y - t.cy);
      if (dist2 <= t.r2 + 1e-10) {
        bad.push(t);
      } else {
        good.push(t);
      }
    }

    const edgeCount = new Map<string, [number, number]>();
    const toggleEdge = (u: number, v: number) => {
      const key = u < v ? `${u}_${v}` : `${v}_${u}`;
      if (edgeCount.has(key)) {
        edgeCount.delete(key);
      } else {
        edgeCount.set(key, [u, v]);
      }
    };

    for (const t of bad) {
      toggleEdge(t.a, t.b);
      toggleEdge(t.b, t.c);
      toggleEdge(t.c, t.a);
    }

    triangles = good;
    for (const [u, v] of edgeCount.values()) {
      const nt = makeTri(u, v, i);
      if (nt) triangles.push(nt);
    }
  }

  const out: number[] = [];
  for (const t of triangles) {
    if (t.a < n && t.b < n && t.c < n) {
      out.push(t.a, t.b, t.c);
    }
  }
  return out;
}

function fanTriangulate(ring: number[]): number[] {
  const out: number[] = [];
  for (let i = 1; i < ring.length - 1; i++) {
    out.push(ring[0], ring[i], ring[i + 1]);
  }
  return out;
}

export function buildFaceTopology(landmarks: NormalizedPoint[]): MeshTopology {
  const count = Math.min(468, landmarks.length);
  const pts2d = landmarks.slice(0, count).map((p) => ({ x: p.x, y: p.y }));
  const rawTris = computeDelaunay(pts2d);
  const ovalPoly = FACE_OVAL_INDICES.map((idx) => pts2d[idx]);

  const filteredTris: number[] = [];
  const adj: number[][] = Array.from({ length: count }, () => []);

  for (let i = 0; i < rawTris.length; i += 3) {
    const a = rawTris[i];
    const b = rawTris[i + 1];
    const c = rawTris[i + 2];
    const cx = (pts2d[a].x + pts2d[b].x + pts2d[c].x) / 3;
    const cy = (pts2d[a].y + pts2d[b].y + pts2d[c].y) / 3;
    if (pointInPolygon(cx, cy, ovalPoly)) {
      filteredTris.push(a, b, c);
      adj[a].push(b, c);
      adj[b].push(a, c);
      adj[c].push(a, b);
    }
  }

  // Topological BFS hop distance from outer oval & hairline trim vertices -> eliminates saw-tooth edge triangles
  const hopDist = new Int32Array(count).fill(-1);
  const queue: number[] = [];
  for (const idx of FACE_OVAL_INDICES) {
    if (idx < count && hopDist[idx] === -1) {
      hopDist[idx] = 0;
      queue.push(idx);
    }
  }
  for (const idx of HAIRLINE_TRIM_INDICES) {
    if (idx < count && hopDist[idx] === -1) {
      hopDist[idx] = 0;
      queue.push(idx);
    }
  }

  let head = 0;
  while (head < queue.length) {
    const curr = queue[head++];
    const nextDist = hopDist[curr] + 1;
    for (const nb of adj[curr]) {
      if (hopDist[nb] === -1) {
        hopDist[nb] = nextDist;
        queue.push(nb);
      }
    }
  }

  const vertexFeather = new Float32Array(count);
  const vertexZone = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const h = hopDist[i];
    // Multi-ring smooth ramp: ring 0 = 0.0, ring 1 = 0.18, ring 2 = 0.52, ring 3 = 0.85, ring 4+ = 1.0
    if (h <= 0) vertexFeather[i] = 0.0;
    else if (h === 1) vertexFeather[i] = 0.18;
    else if (h === 2) vertexFeather[i] = 0.52;
    else if (h === 3) vertexFeather[i] = 0.85;
    else vertexFeather[i] = 1.0;

    if (FOREHEAD_INDICES.has(i)) {
      vertexZone[i] = 1;
    } else if (JAW_INDICES.has(i)) {
      vertexZone[i] = 2;
    } else {
      vertexZone[i] = 0;
    }
  }

  const eyeTris = [...fanTriangulate(LEFT_EYE_RING), ...fanTriangulate(RIGHT_EYE_RING)];
  const mouthTris = fanTriangulate(INNER_MOUTH_RING);

  return {
    triangles: new Uint16Array(filteredTris),
    vertexFeather,
    vertexZone,
    eyeTriangles: new Uint16Array(eyeTris),
    mouthTriangles: new Uint16Array(mouthTris),
  };
}

const ARCFACE_112_TEMPLATE: [number, number][] = [
  [38.2946, 51.6963],
  [73.5318, 51.5014],
  [56.0252, 71.7366],
  [41.5493, 92.3655],
  [70.7299, 92.2041],
];

export function extractFivePointsPixels(
  landmarks: NormalizedPoint[],
  width: number,
  height: number
): [number, number][] {
  const getIris = (idx: number, fallbackA: number, fallbackB: number): [number, number] => {
    if (landmarks.length > idx) {
      return [landmarks[idx].x * width, landmarks[idx].y * height];
    }
    return [
      ((landmarks[fallbackA].x + landmarks[fallbackB].x) * 0.5) * width,
      ((landmarks[fallbackA].y + landmarks[fallbackB].y) * 0.5) * height,
    ];
  };

  const eye1 = getIris(468, 33, 133);
  const eye2 = getIris(473, 362, 263);
  const [leftEye, rightEye] = eye1[0] <= eye2[0] ? [eye1, eye2] : [eye2, eye1];

  const nosePt = landmarks[1] ?? landmarks[4];
  const nose: [number, number] = [nosePt.x * width, nosePt.y * height];

  const m1: [number, number] = [landmarks[61].x * width, landmarks[61].y * height];
  const m2: [number, number] = [landmarks[291].x * width, landmarks[291].y * height];
  const [leftMouth, rightMouth] = m1[0] <= m2[0] ? [m1, m2] : [m2, m1];

  return [leftEye, rightEye, nose, leftMouth, rightMouth];
}

export function estimateSimilarityMatrix(
  srcPoints: [number, number][],
  targetSize: number
): [number, number, number, number, number, number] {
  const scaleFactor = targetSize / 112;
  const dstPoints = ARCFACE_112_TEMPLATE.map(([x, y]): [number, number] => [
    x * scaleFactor,
    y * scaleFactor,
  ]);

  const n = srcPoints.length;
  let meanSrcX = 0;
  let meanSrcY = 0;
  let meanDstX = 0;
  let meanDstY = 0;

  for (let i = 0; i < n; i++) {
    meanSrcX += srcPoints[i][0];
    meanSrcY += srcPoints[i][1];
    meanDstX += dstPoints[i][0];
    meanDstY += dstPoints[i][1];
  }
  meanSrcX /= n;
  meanSrcY /= n;
  meanDstX /= n;
  meanDstY /= n;

  let varSrc = 0;
  let covA = 0;
  let covB = 0;

  for (let i = 0; i < n; i++) {
    const sx = srcPoints[i][0] - meanSrcX;
    const sy = srcPoints[i][1] - meanSrcY;
    const dx = dstPoints[i][0] - meanDstX;
    const dy = dstPoints[i][1] - meanDstY;

    varSrc += sx * sx + sy * sy;
    covA += sx * dx + sy * dy;
    covB += sx * dy - sy * dx;
  }

  const denom = Math.max(varSrc, 1e-8);
  const a = covA / denom;
  const b = covB / denom;
  const tx = meanDstX - (a * meanSrcX - b * meanSrcY);
  const ty = meanDstY - (b * meanSrcX + a * meanSrcY);

  return [a, -b, tx, b, a, ty];
}

export function invertAffine2x3(
  m: [number, number, number, number, number, number]
): [number, number, number, number, number, number] {
  const [a, b, tx, c, d, ty] = m;
  const det = a * d - b * c || 1e-8;
  const ia = d / det;
  const ib = -b / det;
  const ic = -c / det;
  const id = a / det;
  const itx = -(ia * tx + ib * ty);
  const ity = -(ic * tx + id * ty);
  return [ia, ib, itx, ic, id, ity];
}
