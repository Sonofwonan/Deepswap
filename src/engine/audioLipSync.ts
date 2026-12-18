// Real-time Web Audio API microphone analyzer with gain, noise gate, and formant visemes (aa / oh / ih)
export interface AudioLipValues {
  active: boolean;
  volume: number;
  speaking: boolean;
  aa: number;
  oh: number;
  ih: number;
}

export class AudioLipSyncAnalyzer {
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private source: MediaStreamAudioSourceNode | null = null;
  private stream: MediaStream | null = null;
  private bins: Uint8Array<ArrayBuffer> | null = null;
  private smoothVol = 0;
  private smoothAa = 0;
  private smoothOh = 0;
  private smoothIh = 0;

  async start(): Promise<void> {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') {
        await this.ctx.resume().catch(() => undefined);
      }
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Microphone API unavailable in this browser.');
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    });
    const ctx = new AudioContext();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.45;
    const source = ctx.createMediaStreamSource(stream);
    source.connect(analyser);

    this.stream = stream;
    this.ctx = ctx;
    this.analyser = analyser;
    this.source = source;
    this.bins = new Uint8Array(new ArrayBuffer(analyser.frequencyBinCount));
  }

  stop(): void {
    this.source?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    this.ctx?.close().catch(() => undefined);
    this.source = null;
    this.stream = null;
    this.analyser = null;
    this.ctx = null;
    this.bins = null;
    this.smoothVol = 0;
    this.smoothAa = 0;
    this.smoothOh = 0;
    this.smoothIh = 0;
  }

  isActive(): boolean {
    return this.analyser !== null;
  }

  sample(micGain = 1.35, noiseGate = 0.06, responsiveness = 0.8): AudioLipValues {
    if (!this.analyser || !this.bins) {
      return { active: false, volume: 0, speaking: false, aa: 0, oh: 0, ih: 0 };
    }
    this.analyser.getByteFrequencyData(this.bins);
    // Split vocal formants across low (150-600Hz), mid (600-1800Hz), high (1800-4000Hz)
    let low = 0;
    let mid = 0;
    let high = 0;
    for (let i = 2; i < 8; i++) low += this.bins[i];
    for (let i = 8; i < 24; i++) mid += this.bins[i];
    for (let i = 24; i < 52; i++) high += this.bins[i];
    low /= 6 * 255;
    mid /= 16 * 255;
    high /= 28 * 255;

    const rawEnergy = low * 0.44 + mid * 0.46 + high * 0.1;
    const gated = Math.max(0, rawEnergy - noiseGate * 0.45);
    const rawVol = Math.min(1, gated * 3.1 * micGain);
    const speaking = rawVol > 0.04;

    const alpha = 0.25 + responsiveness * 0.55;
    this.smoothVol = this.smoothVol * (1 - alpha) + rawVol * alpha;

    const rawAa = Math.min(1, mid * 2.9 * micGain) * this.smoothVol;
    const rawOh = Math.min(1, low * 2.5 * micGain) * this.smoothVol * 0.85;
    const rawIh = Math.min(1, high * 3.3 * micGain) * this.smoothVol * 0.78;

    this.smoothAa = this.smoothAa * (1 - alpha) + rawAa * alpha;
    this.smoothOh = this.smoothOh * (1 - alpha) + rawOh * alpha;
    this.smoothIh = this.smoothIh * (1 - alpha) + rawIh * alpha;

    return {
      active: true,
      volume: this.smoothVol,
      speaking,
      aa: this.smoothAa,
      oh: this.smoothOh,
      ih: this.smoothIh,
    };
  }
}
