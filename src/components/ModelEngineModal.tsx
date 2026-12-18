import React, { useRef, useState } from 'react';
import {
  X,
  Cpu,
  Download,
  FolderOpen,
  CheckCircle2,
  Trash2,
  Cable,
  FileCode2,
} from 'lucide-react';
import { MODEL_CATALOG } from '../engine/onnxSwapEngine';
import { LOCAL_GPU_WORKER_SCRIPT } from '../engine/localBridgeClient';
import type { EngineBackend, ModelCacheStatus } from '../types/studio';

interface ModelEngineModalProps {
  isOpen: boolean;
  activeBackend: EngineBackend;
  webgpuSupported: boolean;
  modelStatuses: Record<string, ModelCacheStatus>;
  wsUrl: string;
  wsConnected: boolean;
  wsConnecting?: boolean;
  wsError: string | null;
  onClose: () => void;
  onSelectBackend: (backend: EngineBackend) => void;
  onDownloadModel: (modelId: string) => void;
  onUploadLocalModel: (modelId: string, file: File) => void;
  onDeleteModel: (modelId: string) => void;
  onConnectBridge: (url: string) => void;
  onDisconnectBridge: () => void;
}

const BACKEND_OPTIONS: Array<{
  id: EngineBackend;
  title: string;
  subtitle: string;
  throughput: string;
  requiresModels: string[];
}> = [
  {
    id: 'webgpu-mesh',
    title: '60 FPS WebGL Studio Face Blend',
    subtitle: 'Instant zero-download GPU warp with speech clarity & studio relighting',
    throughput: '45–60 FPS',
    requiresModels: [],
  },
  {
    id: 'inswapper-128-fp16',
    title: 'InSwapper 128 FP16 (WebGPU ONNX)',
    subtitle: 'Fast neural identity synthesis · Consistent frame stability',
    throughput: '20–45 FPS',
    requiresModels: ['w600k_r50', 'inswapper_128_fp16'],
  },
  {
    id: 'hyperswap-1a-256',
    title: 'HyperSwap 1A — 256×256 (WebGPU ONNX)',
    subtitle: 'Best occlusion resilience for glasses, hair, and hand gestures',
    throughput: '12–28 FPS',
    requiresModels: ['w600k_r50', 'hyperswap_1a_256'],
  },
  {
    id: 'hyperswap-1b-256',
    title: 'HyperSwap 1B — 256×256 (WebGPU ONNX)',
    subtitle: 'Balanced profile tuned for side-angle head rotations',
    throughput: '12–28 FPS',
    requiresModels: ['w600k_r50', 'hyperswap_1b_256'],
  },
  {
    id: 'hyperswap-1c-256',
    title: 'HyperSwap 1C — 256×256 (WebGPU ONNX)',
    subtitle: 'Maximum 256px skin texture fidelity and facial likeness',
    throughput: '12–28 FPS',
    requiresModels: ['w600k_r50', 'hyperswap_1c_256'],
  },
  {
    id: 'local-ws',
    title: 'Local CUDA / Apple Silicon GPU Bridge',
    subtitle: 'Offloads HyperSwap 256 + TensorRT/CoreML over ws://localhost:8765',
    throughput: '40–60+ FPS',
    requiresModels: [],
  },
];

export const ModelEngineModal: React.FC<ModelEngineModalProps> = ({
  isOpen,
  activeBackend,
  webgpuSupported,
  modelStatuses,
  wsUrl,
  wsConnected,
  wsConnecting = false,
  wsError,
  onClose,
  onSelectBackend,
  onDownloadModel,
  onUploadLocalModel,
  onDeleteModel,
  onConnectBridge,
  onDisconnectBridge,
}) => {
  const [bridgeInput, setBridgeInput] = useState(wsUrl);
  const fileTargetRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  if (!isOpen) return null;

  const hasNeuralReady =
    Boolean(modelStatuses.w600k_r50?.cached) &&
    (Boolean(modelStatuses.hyperswap_1c_256?.cached) ||
      Boolean(modelStatuses.inswapper_128_fp16?.cached));

  const isDownloadingAny = Object.values(modelStatuses).some((s) => s.loading);

  const handleInstallFastPack = () => {
    if (!modelStatuses.w600k_r50?.cached && !modelStatuses.w600k_r50?.loading) {
      onDownloadModel('w600k_r50');
    }
    if (!modelStatuses.inswapper_128_fp16?.cached && !modelStatuses.inswapper_128_fp16?.loading) {
      onDownloadModel('inswapper_128_fp16');
    }
  };

  const handleInstallRecommendedPack = () => {
    if (!modelStatuses.w600k_r50?.cached && !modelStatuses.w600k_r50?.loading) {
      onDownloadModel('w600k_r50');
    }
    if (!modelStatuses.hyperswap_1c_256?.cached && !modelStatuses.hyperswap_1c_256?.loading) {
      onDownloadModel('hyperswap_1c_256');
    }
  };

  const handleDownloadWorkerScript = () => {
    const blob = new Blob([LOCAL_GPU_WORKER_SCRIPT], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'persona_gpu_worker.py';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-4xl max-h-[88vh] bg-[#0D0F17] border border-white/12 rounded-2xl flex flex-col overflow-hidden">
        <div className="px-6 py-4 border-b border-white/8 flex items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-lg font-bold text-white">
              Real-Time Swap Model Engine
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Hardware adapter: {webgpuSupported ? 'WebGPU Compute Ready' : 'WebGL2 / WASM Fallback'} · Cached locally in IndexedDB
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-[#131622] transition-colors cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-6 overflow-y-auto space-y-6">
          {!hasNeuralReady && (
            <div className="p-4 rounded-xl bg-[#131622] border border-[#00F0FF]/35 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <div className="text-sm font-semibold text-white">
                  Photorealistic Neural Face Swap (WebGPU ONNX)
                </div>
                <p className="text-xs text-slate-400 mt-1">
                  Downloads ArcFace R50 + Neural Swapper weights once into your browser cache so facial expressions, lighting, and hairlines synthesize naturally without 2D mesh seams.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <button
                  type="button"
                  disabled={isDownloadingAny}
                  onClick={handleInstallFastPack}
                  className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-[#00F0FF] text-[#090A0F] hover:bg-[#3CF5FF] disabled:opacity-50 flex items-center gap-2 whitespace-nowrap cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  {isDownloadingAny ? 'Downloading...' : 'Install InSwapper 128 (Fast)'}
                </button>
                <button
                  type="button"
                  disabled={isDownloadingAny}
                  onClick={handleInstallRecommendedPack}
                  className="px-3.5 py-2 rounded-lg text-xs font-semibold border border-[#00F0FF]/45 text-[#00F0FF] hover:bg-[#00F0FF]/10 disabled:opacity-50 flex items-center gap-2 whitespace-nowrap cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  HyperSwap 256 (HD)
                </button>
              </div>
            </div>
          )}
          {/* Engine Selection */}
          <div className="space-y-3">
            <h3 className="text-xs font-semibold text-slate-300">Active Inference Pipeline</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {BACKEND_OPTIONS.map((opt) => {
                const isSelected = activeBackend === opt.id;
                const missingModels = opt.requiresModels.filter(
                  (id) => !modelStatuses[id]?.cached
                );
                const ready =
                  opt.id === 'local-ws'
                    ? wsConnected
                    : missingModels.length === 0;

                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => onSelectBackend(opt.id)}
                    className={`p-3.5 rounded-xl border text-left transition-all cursor-pointer ${
                      isSelected
                        ? 'bg-[#131622] border-[#00F0FF] shadow-[0_0_24px_rgba(0,240,255,0.08)]'
                        : 'bg-[#131622]/55 border-white/8 hover:border-white/20'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <Cpu
                          className={`w-4 h-4 shrink-0 ${
                            isSelected ? 'text-[#00F0FF]' : 'text-slate-400'
                          }`}
                        />
                        <span className="text-sm font-semibold text-white truncate">
                          {opt.title}
                        </span>
                      </div>
                      <span className="font-mono text-[11px] text-[#00F0FF] tabular-nums shrink-0">
                        {opt.throughput}
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-1.5 leading-relaxed">
                      {opt.subtitle}
                    </p>
                    <div className="mt-2 text-[11px]">
                      {ready ? (
                        <span className="text-emerald-400">Ready</span>
                      ) : opt.id === 'local-ws' ? (
                        <span className="text-amber-400">Connect local GPU worker below</span>
                      ) : (
                        <span className="text-amber-400">
                          Requires weights: {missingModels.join(', ')}
                        </span>
                      )}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* ONNX Weights Manager */}
          <div className="border-t border-white/8 pt-5 space-y-3">
            <div className="flex items-center justify-between gap-4">
              <div>
                <h3 className="text-xs font-semibold text-slate-300">
                  ONNX Neural Weights (Cached Locally in Browser)
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Fetch verified weights once or load local .onnx files from disk
                </p>
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".onnx"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file && fileTargetRef.current) {
                    onUploadLocalModel(fileTargetRef.current, file);
                  }
                  e.target.value = '';
                }}
              />
            </div>

            <div className="divide-y divide-white/8 rounded-xl border border-white/8 bg-[#131622]/70">
              {MODEL_CATALOG.map((model) => {
                const st = modelStatuses[model.id] ?? {
                  cached: false,
                  loading: false,
                  progress: 0,
                };
                return (
                  <div
                    key={model.id}
                    className="p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-medium text-white">
                          {model.label}
                        </span>
                        <span className="text-xs text-slate-500 font-mono tabular-nums">
                          {model.fileName} · {model.sizeLabel}
                        </span>
                      </div>
                      <p className="text-xs text-slate-400 mt-0.5">{model.description}</p>
                      {st.loading && (
                        <div className="mt-2 w-full max-w-xs">
                          <div className="h-1.5 w-full rounded-full bg-white/10 overflow-hidden">
                            <div
                              className="h-full bg-[#00F0FF] transition-all"
                              style={{ width: `${Math.round(st.progress * 100)}%` }}
                            />
                          </div>
                          <span className="font-mono text-[11px] text-[#00F0FF] tabular-nums">
                            Caching {Math.round(st.progress * 100)}%
                          </span>
                        </div>
                      )}
                      {st.error && (
                        <p className="text-xs text-[#FF2A85] mt-1">{st.error}</p>
                      )}
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      {st.cached ? (
                        <>
                          <span className="text-xs text-emerald-400 flex items-center gap-1 whitespace-nowrap">
                            <CheckCircle2 className="w-3.5 h-3.5" />
                            Cached
                          </span>
                          <button
                            type="button"
                            onClick={() => onDeleteModel(model.id)}
                            title="Remove cached weights"
                            className="p-2 rounded-lg text-slate-400 hover:text-[#FF2A85] hover:bg-white/5 cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </>
                      ) : (
                        <>
                          <button
                            type="button"
                            disabled={st.loading}
                            onClick={() => onDownloadModel(model.id)}
                            className="px-3 py-1.5 rounded-lg text-xs font-medium bg-[#00F0FF] text-[#090A0F] hover:bg-[#3CF5FF] disabled:opacity-50 flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                          >
                            <Download className="w-3.5 h-3.5" />
                            {st.loading ? 'Downloading...' : 'Download'}
                          </button>
                          <button
                            type="button"
                            disabled={st.loading}
                            onClick={() => {
                              fileTargetRef.current = model.id;
                              fileInputRef.current?.click();
                            }}
                            className="px-3 py-1.5 rounded-lg text-xs font-medium border border-white/12 text-slate-200 hover:border-white/30 flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
                          >
                            <FolderOpen className="w-3.5 h-3.5" />
                            Load .onnx
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Local GPU Worker Bridge */}
          <div className="border-t border-white/8 pt-5 space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-semibold text-slate-300">
                  Local CUDA / Apple Silicon GPU Bridge (RTX 4060 Pro Mode)
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Supports InSwapper 128, HyperSwap 256, GFPGAN 1.4 restoration (--restore), and BiSeNet occlusion parsing (--parse)
                </p>
              </div>
              <button
                type="button"
                onClick={handleDownloadWorkerScript}
                className="px-3 py-1.5 rounded-lg text-xs font-medium border border-[#00F0FF]/40 text-[#00F0FF] hover:bg-[#00F0FF]/10 flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <FileCode2 className="w-3.5 h-3.5" />
                Download Pro Worker (.py)
              </button>
            </div>

            <div className="px-3 py-2 rounded-lg bg-[#090A0F] border border-white/8 text-[11px] font-mono text-slate-300 overflow-x-auto">
              py persona_gpu_worker.py --model ./inswapper_128.onnx --restore --parse
            </div>

            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
              <input
                type="text"
                value={bridgeInput}
                onChange={(e) => setBridgeInput(e.target.value)}
                placeholder="ws://localhost:8765"
                className="flex-1 px-3 py-2 rounded-lg bg-[#131622] border border-white/12 text-sm font-mono text-white focus:outline-none focus:border-[#00F0FF]"
              />
              {wsConnected ? (
                <button
                  type="button"
                  onClick={onDisconnectBridge}
                  className="px-4 py-2 rounded-lg text-xs font-semibold bg-[#FF2A85] text-white hover:bg-[#FF4997] whitespace-nowrap cursor-pointer"
                >
                  Disconnect Bridge
                </button>
              ) : (
                <button
                  type="button"
                  disabled={wsConnecting}
                  onClick={() => onConnectBridge(bridgeInput)}
                  className="px-4 py-2 rounded-lg text-xs font-semibold bg-[#131622] border border-[#00F0FF]/50 text-[#00F0FF] hover:bg-[#00F0FF]/10 disabled:opacity-60 flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer"
                >
                  <Cable className="w-3.5 h-3.5" />
                  {wsConnecting ? 'Connecting...' : 'Connect Worker'}
                </button>
              )}
            </div>
            {wsConnected && (
              <p className="text-xs text-emerald-400 flex items-center gap-1.5">
                <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                Connected to GPU worker · Local CUDA / GPU Bridge is now active.
              </p>
            )}
            {wsError && (
              <p className="text-xs text-[#FF2A85] bg-[#FF2A85]/10 border border-[#FF2A85]/25 rounded-lg px-3 py-2">
                {wsError}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
