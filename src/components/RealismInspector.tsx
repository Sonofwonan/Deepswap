import React, { useState } from 'react';
import { RotateCcw, Mic, MicOff, Eye, Sliders, Smile, Sparkles } from 'lucide-react';
import {
  DEFAULT_CALIBRATION,
  type BroadcastExpression,
  type LipSyncSource,
  type LipSyncTelemetry,
  type SwapCalibration,
  type SwapMode,
} from '../types/studio';

interface RealismInspectorProps {
  calibration: SwapCalibration;
  swapMode: SwapMode;
  expression: BroadcastExpression;
  telemetry: LipSyncTelemetry;
  micLipSyncOn: boolean;
  hasTargetPersona: boolean;
  hasGeminiKey: boolean;
  aiDirectorLoading: boolean;
  aiDirectorNote: string | null;
  onToggleMic: () => void;
  onChangeExpression: (expr: BroadcastExpression) => void;
  onAiAutoTune: () => void;
  onChange: (next: SwapCalibration) => void;
  onReset: () => void;
}

type InspectorTab = 'lipsync' | 'eyes' | 'blend';

interface SliderSpec {
  key: keyof SwapCalibration;
  label: string;
  min: number;
  max: number;
  step: number;
  format: (v: number) => string;
}

const LIP_SLIDERS: SliderSpec[] = [
  {
    key: 'micGain',
    label: 'Mic Input Gain',
    min: 0.5,
    max: 3.0,
    step: 0.05,
    format: (v) => `${v.toFixed(2)}×`,
  },
  {
    key: 'noiseGate',
    label: 'Mic Noise Gate',
    min: 0,
    max: 0.4,
    step: 0.01,
    format: (v) => `${Math.round(v * 250)}%`,
  },
  {
    key: 'mouthOpenScale',
    label: 'Mouth Open Scale',
    min: 0.4,
    max: 2.0,
    step: 0.02,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'lipResponsiveness',
    label: 'Lip Responsiveness',
    min: 0.1,
    max: 1.0,
    step: 0.02,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'mouthPassthrough',
    label: 'Teeth & Mouth Clarity',
    min: 0,
    max: 1.0,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
];

const EYE_HEAD_SLIDERS: SliderSpec[] = [
  {
    key: 'eyeContactLock',
    label: 'Audience Eye-Contact Lock',
    min: 0,
    max: 1.0,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'blinkSensitivity',
    label: 'Blink Sensitivity',
    min: 0.4,
    max: 2.0,
    step: 0.05,
    format: (v) => `${v.toFixed(2)}×`,
  },
  {
    key: 'expressionIntensity',
    label: 'Expression Intensity',
    min: 0.3,
    max: 1.8,
    step: 0.02,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'headSmoothing',
    label: 'Head Motion Stability',
    min: 0,
    max: 1.0,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'bodyMotionGain',
    label: 'Sit / Stand / Walk Follow',
    min: 0,
    max: 1.6,
    step: 0.02,
    format: (v) => `${Math.round(v * 100)}%`,
  },
];

const BLEND_SLIDERS: SliderSpec[] = [
  {
    key: 'swapOpacity',
    label: 'Identity Strength',
    min: 0,
    max: 1,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'skinMatch',
    label: 'Skin-Tone Match',
    min: 0,
    max: 1,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'relightStrength',
    label: 'Directional Relight',
    min: 0,
    max: 1,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'colorTemp',
    label: 'Color Temperature',
    min: -1,
    max: 1,
    step: 0.02,
    format: (v) => (v > 0 ? `+${Math.round(v * 100)}` : `${Math.round(v * 100)}`),
  },
  {
    key: 'sharpness',
    label: 'Sharpness',
    min: 0,
    max: 1,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'featherRadius',
    label: 'Edge Feathering',
    min: 0.05,
    max: 1,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'maskScale',
    label: 'Face Mask Scale',
    min: 0.85,
    max: 1.15,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'maskOffsetY',
    label: 'Vertical Alignment',
    min: -0.05,
    max: 0.05,
    step: 0.002,
    format: (v) => `${Math.round(v * 1000)}`,
  },
  {
    key: 'jawBlend',
    label: 'Jawline Contour',
    min: 0,
    max: 1,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
  {
    key: 'foreheadBlend',
    label: 'Forehead Blend',
    min: 0,
    max: 1,
    step: 0.01,
    format: (v) => `${Math.round(v * 100)}%`,
  },
];

export const RealismInspector: React.FC<RealismInspectorProps> = ({
  calibration,
  swapMode,
  expression,
  telemetry,
  micLipSyncOn,
  hasTargetPersona,
  hasGeminiKey,
  aiDirectorLoading,
  aiDirectorNote,
  onToggleMic,
  onChangeExpression,
  onAiAutoTune,
  onChange,
  onReset,
}) => {
  const [tab, setTab] = useState<InspectorTab>('lipsync');

  const renderSlider = (item: SliderSpec) => {
    const val = calibration[item.key] as number;
    return (
      <label key={item.key} className="block space-y-1.5 cursor-pointer">
        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-300">{item.label}</span>
          <span className="font-mono text-[11px] text-[#00F0FF] tabular-nums">
            {item.format(val)}
          </span>
        </div>
        <input
          type="range"
          min={item.min}
          max={item.max}
          step={item.step}
          value={val}
          onChange={(e) =>
            onChange({
              ...calibration,
              [item.key]: parseFloat(e.target.value),
            })
          }
          className="studio-slider"
        />
      </label>
    );
  };

  return (
    <aside className="w-full lg:w-[310px] shrink-0 border-t lg:border-t-0 lg:border-l border-white/8 bg-[#0D0F17] flex flex-col">
      <div className="px-4 py-3.5 border-b border-white/8 flex items-center justify-between gap-2">
        <div>
          <h2 className="font-display text-sm font-semibold text-white">
            Face &amp; Lip-Sync Controls
          </h2>
          <p className="text-xs text-slate-400">
            {swapMode === 'live-anchor' ? 'Live Streamer + Mic Sync' : 'Live Camera Swap + Mic'}
          </p>
        </div>
        <button
          type="button"
          onClick={onReset}
          title="Reset all controls"
          className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-[#131622] transition-colors cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Live Speech & Mouth Activity Meter */}
      <div className="px-4 py-3 border-b border-white/8 bg-[#0B0D14] space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={onToggleMic}
            className={`px-2.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1.5 cursor-pointer transition-colors ${
              micLipSyncOn
                ? 'bg-[#00F0FF] text-[#090A0F]'
                : 'bg-[#131622] border border-white/10 text-slate-200 hover:border-[#00F0FF]/50'
            }`}
          >
            {micLipSyncOn ? <Mic className="w-3.5 h-3.5" /> : <MicOff className="w-3.5 h-3.5" />}
            {micLipSyncOn ? 'Mic Active' : 'Enable Mic Sync'}
          </button>
          <span className="font-mono text-[11px] text-slate-400 tabular-nums">
            {telemetry.speaking ? 'Speaking' : micLipSyncOn ? 'Quiet' : 'Cam Lip'}
          </span>
        </div>

        {/* Voice / Mouth / Formant bars */}
        <div className="grid grid-cols-4 gap-2 text-[10px] font-mono text-slate-400">
          {[
            { label: 'VOL', val: telemetry.voiceLevel, color: 'bg-[#00F0FF]' },
            { label: 'MOUTH', val: Math.min(1, telemetry.mouthOpen), color: 'bg-emerald-400' },
            { label: 'AA', val: telemetry.aa, color: 'bg-[#FF2A85]' },
            { label: 'OH', val: telemetry.oh, color: 'bg-amber-400' },
          ].map((bar) => (
            <div key={bar.label} className="space-y-1">
              <div className="flex justify-between">
                <span>{bar.label}</span>
              </div>
              <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                <div
                  className={`h-full ${bar.color} transition-all duration-75`}
                  style={{ width: `${Math.round(Math.min(1, Math.max(0, bar.val)) * 100)}%` }}
                />
              </div>
            </div>
          ))}
        </div>

        {/* AI Studio Director One-Click Lighting & Fit Auto-Tune */}
        <div className="pt-1 space-y-1.5">
          <button
            type="button"
            disabled={!hasGeminiKey || !hasTargetPersona || aiDirectorLoading}
            onClick={onAiAutoTune}
            title={
              !hasGeminiKey
                ? 'Configure GEMINI_API_KEY in Secrets to enable AI Auto-Tune'
                : 'Match lighting, skin tone, sharpness, and mask fit automatically'
            }
            className="w-full py-2 px-3 rounded-lg bg-[#131622] border border-[#00F0FF]/40 hover:border-[#00F0FF] text-xs font-semibold text-[#00F0FF] disabled:opacity-45 flex items-center justify-center gap-1.5 cursor-pointer transition-colors"
          >
            <Sparkles className="w-3.5 h-3.5" />
            {aiDirectorLoading ? 'AI Tuning Light & Fit...' : 'AI Auto-Tune Light & Fit'}
          </button>
          {aiDirectorNote && (
            <p className="text-[11px] text-slate-300 leading-snug px-1">
              {aiDirectorNote}
            </p>
          )}
        </div>
      </div>

      {/* Category Tabs */}
      <div className="px-4 pt-3 pb-2 border-b border-white/8">
        <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#131622]">
          <button
            type="button"
            onClick={() => setTab('lipsync')}
            className={`py-1.5 px-2 rounded-md text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer transition-colors ${
              tab === 'lipsync' ? 'bg-[#00F0FF] text-[#090A0F]' : 'text-slate-300 hover:text-white'
            }`}
          >
            <Mic className="w-3 h-3" />
            Lip Sync
          </button>
          <button
            type="button"
            onClick={() => setTab('eyes')}
            className={`py-1.5 px-2 rounded-md text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer transition-colors ${
              tab === 'eyes' ? 'bg-[#00F0FF] text-[#090A0F]' : 'text-slate-300 hover:text-white'
            }`}
          >
            <Eye className="w-3 h-3" />
            Eyes & Pose
          </button>
          <button
            type="button"
            onClick={() => setTab('blend')}
            className={`py-1.5 px-2 rounded-md text-[11px] font-medium flex items-center justify-center gap-1 cursor-pointer transition-colors ${
              tab === 'blend' ? 'bg-[#00F0FF] text-[#090A0F]' : 'text-slate-300 hover:text-white'
            }`}
          >
            <Sliders className="w-3 h-3" />
            Fit & Light
          </button>
        </div>
      </div>

      <div className="p-4 space-y-4 overflow-y-auto flex-1">
        {tab === 'lipsync' && (
          <>
            <div className="space-y-2">
              <div className="text-xs font-semibold text-slate-300">Lip-Sync Source</div>
              <div className="grid grid-cols-3 gap-1 p-1 rounded-lg bg-[#131622]">
                {(
                  [
                    { id: 'camera', label: 'Camera' },
                    { id: 'mic', label: 'Mic Only' },
                    { id: 'hybrid', label: 'Hybrid' },
                  ] as Array<{ id: LipSyncSource; label: string }>
                ).map((src) => (
                  <button
                    key={src.id}
                    type="button"
                    onClick={() => onChange({ ...calibration, lipSyncSource: src.id })}
                    className={`py-1.5 rounded-md text-[11px] font-medium cursor-pointer transition-colors ${
                      calibration.lipSyncSource === src.id
                        ? 'bg-white/15 text-[#00F0FF]'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    {src.label}
                  </button>
                ))}
              </div>
            </div>

            {swapMode === 'live-anchor' && (
              <div className="space-y-2">
                <div className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                  <Smile className="w-3.5 h-3.5 text-[#00F0FF]" />
                  Live Anchor Expression
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  {(
                    [
                      { id: 'neutral', label: 'Natural' },
                      { id: 'smile', label: 'Warm Smile' },
                      { id: 'serious', label: 'News Serious' },
                      { id: 'surprised', label: 'Surprised' },
                    ] as Array<{ id: BroadcastExpression; label: string }>
                  ).map((ex) => (
                    <button
                      key={ex.id}
                      type="button"
                      onClick={() => onChangeExpression(ex.id)}
                      className={`py-1.5 px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer transition-colors ${
                        expression === ex.id
                          ? 'bg-[#00F0FF]/15 border-[#00F0FF] text-[#00F0FF]'
                          : 'bg-[#131622] border-white/8 text-slate-300 hover:border-white/25'
                      }`}
                    >
                      {ex.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <div className="space-y-3.5 pt-1">
              {LIP_SLIDERS.map(renderSlider)}
            </div>
          </>
        )}

        {tab === 'eyes' && (
          <>
            <div className="space-y-2.5">
              <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer p-2.5 rounded-lg bg-[#131622] border border-white/8">
                <span>Symmetrical Blink Lock</span>
                <input
                  type="checkbox"
                  checked={calibration.symmetricalBlink}
                  onChange={(e) =>
                    onChange({ ...calibration, symmetricalBlink: e.target.checked })
                  }
                  className="accent-[#00F0FF] w-4 h-4 cursor-pointer"
                />
              </label>

              <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer p-2.5 rounded-lg bg-[#131622] border border-white/8">
                <span>Natural Auto-Blink</span>
                <input
                  type="checkbox"
                  checked={calibration.autoBlink}
                  onChange={(e) => onChange({ ...calibration, autoBlink: e.target.checked })}
                  className="accent-[#00F0FF] w-4 h-4 cursor-pointer"
                />
              </label>
            </div>

            <div className="space-y-3.5 pt-1">
              {EYE_HEAD_SLIDERS.map(renderSlider)}
            </div>
          </>
        )}

        {tab === 'blend' && (
          <div className="space-y-3.5">
            <div className="space-y-2 pb-1">
              <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer p-2.5 rounded-lg bg-[#131622] border border-white/8">
                <span>GFPGAN 1.4 Neural Restore</span>
                <input
                  type="checkbox"
                  checked={calibration.neuralRestore}
                  onChange={(e) =>
                    onChange({ ...calibration, neuralRestore: e.target.checked })
                  }
                  className="accent-[#00F0FF] w-4 h-4 cursor-pointer"
                />
              </label>

              <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer p-2.5 rounded-lg bg-[#131622] border border-white/8">
                <span>BiSeNet Hair &amp; Glasses Mask</span>
                <input
                  type="checkbox"
                  checked={calibration.neuralOcclusion}
                  onChange={(e) =>
                    onChange({ ...calibration, neuralOcclusion: e.target.checked })
                  }
                  className="accent-[#00F0FF] w-4 h-4 cursor-pointer"
                />
              </label>

              <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer p-2.5 rounded-lg bg-[#131622] border border-white/8">
                <span>LAB Skin Color Match</span>
                <input
                  type="checkbox"
                  checked={calibration.labColorMatch}
                  onChange={(e) =>
                    onChange({ ...calibration, labColorMatch: e.target.checked })
                  }
                  className="accent-[#00F0FF] w-4 h-4 cursor-pointer"
                />
              </label>
            </div>

            {BLEND_SLIDERS.map(renderSlider)}
            <button
              type="button"
              onClick={() => onChange({ ...DEFAULT_CALIBRATION })}
              className="w-full py-2 rounded-lg border border-white/10 text-xs text-slate-300 hover:text-white hover:border-white/25 cursor-pointer"
            >
              Restore Factory Defaults
            </button>
          </div>
        )}
      </div>
    </aside>
  );
};
