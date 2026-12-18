import type { NormalizedPoint } from '../types/studio';

class LowPassFilter {
  private y: number | null = null;
  private s: number | null = null;

  filter(value: number, alpha: number): number {
    if (this.y === null || this.s === null) {
      this.y = value;
      this.s = value;
      return value;
    }
    this.y = value;
    this.s = alpha * value + (1 - alpha) * this.s;
    return this.s;
  }

  lastRaw(): number {
    return this.y ?? 0;
  }

  reset(): void {
    this.y = null;
    this.s = null;
  }
}

class OneEuroScalar {
  private xFilter = new LowPassFilter();
  private dxFilter = new LowPassFilter();
  private lastTimeMs: number | null = null;

  private alpha(cutoff: number, dtSec: number): number {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / Math.max(dtSec, 1e-4));
  }

  filter(value: number, timestampMs: number, minCutoff: number, beta: number, dCutoff = 1.0): number {
    if (this.lastTimeMs === null) {
      this.lastTimeMs = timestampMs;
      this.dxFilter.filter(0, 1);
      return this.xFilter.filter(value, 1);
    }

    const dtSec = Math.max((timestampMs - this.lastTimeMs) / 1000, 1 / 240);
    this.lastTimeMs = timestampMs;

    const prevRaw = this.xFilter.lastRaw();
    const dx = (value - prevRaw) / dtSec;
    const edx = this.dxFilter.filter(dx, this.alpha(dCutoff, dtSec));
    const cutoff = minCutoff + beta * Math.abs(edx);
    return this.xFilter.filter(value, this.alpha(cutoff, dtSec));
  }

  reset(): void {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTimeMs = null;
  }
}

export class LandmarkOneEuroFilter {
  private filters: Array<{ x: OneEuroScalar; y: OneEuroScalar; z: OneEuroScalar }> = [];

  filterLandmarks(
    landmarks: NormalizedPoint[],
    timestampMs: number,
    smoothingAmount: number
  ): NormalizedPoint[] {
    if (smoothingAmount <= 0.02) {
      return landmarks;
    }

    if (this.filters.length !== landmarks.length) {
      this.filters = landmarks.map(() => ({
        x: new OneEuroScalar(),
        y: new OneEuroScalar(),
        z: new OneEuroScalar(),
      }));
    }

    // Map smoothing 0..1 to minCutoff (higher smoothing = lower cutoff when still, high beta for snappy motion)
    const minCutoff = 0.6 + (1 - smoothingAmount) * 4.5;
    const beta = 18.0 + (1 - smoothingAmount) * 28.0;

    return landmarks.map((pt, i) => {
      const f = this.filters[i];
      return {
        x: f.x.filter(pt.x, timestampMs, minCutoff, beta),
        y: f.y.filter(pt.y, timestampMs, minCutoff, beta),
        z: f.z.filter(pt.z ?? 0, timestampMs, minCutoff, beta),
      };
    });
  }

  reset(): void {
    this.filters = [];
  }
}
