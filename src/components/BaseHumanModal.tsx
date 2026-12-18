import React, { useEffect, useRef, useState } from 'react';
import {
  X,
  Upload,
  Sparkles,
  Video,
  Trash2,
  CheckCircle2,
  MonitorPlay,
  Circle,
  Square,
  Search,
  Download,
  Cpu,
} from 'lucide-react';
import {
  formatBuildLabel,
  formatGenderLabel,
  formatSceneLabel,
  probeVideoDuration,
  scoreBaseClipMatch,
} from '../engine/baseVideoStore';
import type {
  BaseHumanClip,
  BaseSceneType,
  BodyBuild,
  BodyGender,
  PersonaProfile,
  SkinToneClass,
} from '../types/studio';

interface BaseHumanModalProps {
  isOpen: boolean;
  hasGeminiKey: boolean;
  activePersona: PersonaProfile | undefined;
  clips: BaseHumanClip[];
  activeClipId: string | null;
  onClose: () => void;
  onSelectClip: (id: string | null) => void;
  onSaveClip: (clip: BaseHumanClip, blob: Blob, activate: boolean) => Promise<void>;
  onDeleteClip: (id: string) => Promise<void>;
}

type FreeAiEngine = 'auto' | 'wan22' | 'ltx' | 'veo';

interface StockVideoCandidate {
  id: string;
  title: string;
  durationSec: number;
  previewUrl: string;
  thumbnailUrl?: string;
  source: 'pexels' | 'archive';
}

const BUILD_OPTIONS: BodyBuild[] = ['slim', 'fit', 'athletic', 'large'];
const GENDER_OPTIONS: BodyGender[] = ['female', 'male', 'neutral'];
const SKIN_OPTIONS: SkinToneClass[] = ['fair', 'light', 'medium', 'tan', 'deep'];
const SCENE_OPTIONS: BaseSceneType[] = ['streamer-desk', 'video-call', 'standing-creator'];

const STORAGE_HF_TOKEN = 'personalab_hf_token_v1';
const STORAGE_PEXELS_KEY = 'personalab_pexels_key_v1';

export const BaseHumanModal: React.FC<BaseHumanModalProps> = ({
  isOpen,
  hasGeminiKey,
  activePersona,
  clips,
  activeClipId,
  onClose,
  onSelectClip,
  onSaveClip,
  onDeleteClip,
}) => {
  const traits = activePersona?.traits;

  const [bodyBuild, setBodyBuild] = useState<BodyBuild>(traits?.bodyBuild ?? 'fit');
  const [gender, setGender] = useState<BodyGender>(traits?.gender ?? 'male');
  const [skinTone, setSkinTone] = useState<SkinToneClass>(traits?.skinTone ?? 'medium');
  const [scene, setScene] = useState<BaseSceneType>(traits?.idealScene ?? 'streamer-desk');
  const [clipName, setClipName] = useState('');
  const [customPrompt, setCustomPrompt] = useState('');
  const [genMode, setGenMode] = useState<'physique-body' | 'identity-reference'>('physique-body');
  const [aiEngine, setAiEngine] = useState<FreeAiEngine>('auto');
  const [hfToken, setHfToken] = useState(() => localStorage.getItem(STORAGE_HF_TOKEN) || '');
  const [pexelsKey, setPexelsKey] = useState(() => localStorage.getItem(STORAGE_PEXELS_KEY) || '');
  const [sourceTab, setSourceTab] = useState<'free-ai' | 'stock' | 'capture'>('free-ai');

  const [generating, setGenerating] = useState(false);
  const [genNote, setGenNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Stock real-human search state
  const [stockQuery, setStockQuery] = useState('');
  const [stockResults, setStockResults] = useState<StockVideoCandidate[]>([]);
  const [searchingStock, setSearchingStock] = useState(false);
  const [importingStockId, setImportingStockId] = useState<string | null>(null);

  // 6-second webcam recorder state
  const [recordingSample, setRecordingSample] = useState(false);
  const [recordCountdown, setRecordCountdown] = useState(6);
  const previewVidRef = useRef<HTMLVideoElement>(null);
  const previewStreamRef = useRef<MediaStream | null>(null);
  const sampleRecorderRef = useRef<MediaRecorder | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!traits) return;
    setBodyBuild(traits.bodyBuild);
    setGender(traits.gender);
    setSkinTone(traits.skinTone);
    setScene(traits.idealScene);
    if (traits.baseVideoPrompt && !customPrompt) {
      setCustomPrompt(traits.baseVideoPrompt);
    }
  }, [traits, customPrompt]);

  useEffect(() => {
    if (!isOpen && previewStreamRef.current) {
      previewStreamRef.current.getTracks().forEach((t) => t.stop());
      previewStreamRef.current = null;
      setRecordingSample(false);
    }
  }, [isOpen]);

  if (!isOpen) return null;

  const handleUploadVideo = async (file: File) => {
    setError(null);
    try {
      const durationSec = await probeVideoDuration(file);
      const clip: BaseHumanClip = {
        id: `base-upload-${Date.now()}`,
        name:
          clipName.trim() ||
          file.name.replace(/\.[^.]+$/, '').slice(0, 32) ||
          `${formatBuildLabel(bodyBuild)} ${formatSceneLabel(scene)}`,
        bodyBuild,
        gender,
        skinTone,
        scene,
        sourceType: 'upload',
        durationSec,
        createdAt: Date.now(),
      };
      await onSaveClip(clip, file, true);
      setClipName('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save uploaded video.');
    }
  };

  const handleGenerateAiVideo = async () => {
    setError(null);
    setGenNote(null);
    setGenerating(true);
    try {
      if (hfToken.trim()) {
        localStorage.setItem(STORAGE_HF_TOKEN, hfToken.trim());
      } else {
        localStorage.removeItem(STORAGE_HF_TOKEN);
      }

      let targetDataUrl: string | undefined;
      if (
        genMode === 'identity-reference' &&
        activePersona?.imageUrl &&
        activePersona.imageUrl.startsWith('data:')
      ) {
        targetDataUrl = activePersona.imageUrl;
      }

      const payload = {
        engine: aiEngine,
        prompt: customPrompt.trim() || undefined,
        scene,
        mode: targetDataUrl ? genMode : 'physique-body',
        allowFallback: true,
        targetDataUrl,
        hfToken: hfToken.trim() || undefined,
        traits: {
          bodyBuild,
          gender,
          skinTone,
          hairSummary: traits?.hairSummary,
          outfitSummary: traits?.outfitSummary,
          idealScene: scene,
        },
      };

      const endpoint =
        aiEngine === 'veo' ? '/api/base-videos/generate-live' : '/api/base-videos/generate-free';
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        throw new Error(errBody.error || `Generation failed (HTTP ${res.status})`);
      }

      const engineUsed = res.headers.get('X-Engine-Used') || aiEngine;
      const videoBlob = await res.blob();
      const durationSec = await probeVideoDuration(videoBlob);

      const clip: BaseHumanClip = {
        id: `base-${aiEngine}-${Date.now()}`,
        name:
          clipName.trim() ||
          `${formatBuildLabel(bodyBuild)} ${formatGenderLabel(gender)} · ${formatSceneLabel(scene)}`,
        bodyBuild,
        gender,
        skinTone,
        scene,
        sourceType: aiEngine === 'veo' ? 'veo' : 'free-ai',
        durationSec,
        createdAt: Date.now(),
      };

      await onSaveClip(clip, videoBlob, true);
      setGenNote(`Generated & activated live real-human streamer loop (${engineUsed}).`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to generate AI live base video.');
    } finally {
      setGenerating(false);
    }
  };

  const handleSearchStock = async () => {
    setError(null);
    setSearchingStock(true);
    try {
      if (pexelsKey.trim()) {
        localStorage.setItem(STORAGE_PEXELS_KEY, pexelsKey.trim());
      } else {
        localStorage.removeItem(STORAGE_PEXELS_KEY);
      }

      const qs = new URLSearchParams({
        build: bodyBuild,
        gender,
        scene,
        q: stockQuery.trim(),
        pexelsKey: pexelsKey.trim(),
      });
      const res = await fetch(`/api/base-videos/search-stock?${qs.toString()}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Search failed (${res.status})`);
      setStockResults(Array.isArray(data.items) ? data.items : []);
      if (!data.items || data.items.length === 0) {
        setError('No clips matched that query. Try a broader term like "talking camera" or add a free Pexels API key.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to search real-human stock clips.');
    } finally {
      setSearchingStock(false);
    }
  };

  const handleImportStockClip = async (item: StockVideoCandidate) => {
    setError(null);
    setImportingStockId(item.id);
    try {
      const res = await fetch(item.previewUrl);
      if (!res.ok) throw new Error(`Clip fetch failed (${res.status})`);
      const blob = await res.blob();
      const durationSec = await probeVideoDuration(blob);
      const clip: BaseHumanClip = {
        id: `base-stock-${Date.now()}`,
        name: clipName.trim() || item.title.slice(0, 34),
        bodyBuild,
        gender,
        skinTone,
        scene,
        sourceType: 'stock',
        durationSec: durationSec || item.durationSec,
        createdAt: Date.now(),
      };
      await onSaveClip(clip, blob, true);
      setGenNote(`Saved & activated real-human clip "${clip.name}".`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to download stock clip.');
    } finally {
      setImportingStockId(null);
    }
  };

  const handleExportComfyWorkflow = async () => {
    setError(null);
    try {
      const res = await fetch('/api/base-videos/comfy-workflow', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scene,
          prompt: customPrompt.trim() || undefined,
          traits: {
            bodyBuild,
            gender,
            skinTone,
            hairSummary: traits?.hairSummary,
            outfitSummary: traits?.outfitSummary,
            idealScene: scene,
          },
        }),
      });
      if (!res.ok) throw new Error('Workflow export failed.');
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `personalab_rtx4060_wan22_${scene}.json`;
      a.click();
      URL.revokeObjectURL(url);
      setGenNote('Exported RTX 4060 Wan 2.2 5B ComfyUI workflow JSON. Drop into ComfyUI to render unlimited 480p/720p base loops.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to export ComfyUI workflow.');
    }
  };

  const startWebcamSample = async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera unavailable here. Upload an MP4/WebM video file instead.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
        audio: false,
      });
      previewStreamRef.current = stream;
      if (previewVidRef.current) {
        previewVidRef.current.srcObject = stream;
        await previewVidRef.current.play();
      }

      const mimeType =
        ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'].find((t) =>
          MediaRecorder.isTypeSupported(t)
        ) || '';
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      const chunks: Blob[] = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.push(e.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        previewStreamRef.current = null;
        setRecordingSample(false);
        const blob = new Blob(chunks, { type: mimeType || 'video/webm' });
        if (blob.size > 0) {
          const clip: BaseHumanClip = {
            id: `base-rec-${Date.now()}`,
            name:
              clipName.trim() ||
              `Recorded ${formatBuildLabel(bodyBuild)} ${formatSceneLabel(scene)}`,
            bodyBuild,
            gender,
            skinTone,
            scene,
            sourceType: 'recorded',
            durationSec: 6,
            createdAt: Date.now(),
          };
          await onSaveClip(clip, blob, true);
        }
      };

      sampleRecorderRef.current = recorder;
      recorder.start(250);
      setRecordingSample(true);
      setRecordCountdown(6);

      let left = 6;
      const timer = window.setInterval(() => {
        left -= 1;
        setRecordCountdown(Math.max(0, left));
        if (left <= 0) {
          window.clearInterval(timer);
          if (recorder.state === 'recording') recorder.stop();
        }
      }, 1000);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start webcam sample recording.');
    }
  };

  const stopWebcamSample = () => {
    if (sampleRecorderRef.current?.state === 'recording') {
      sampleRecorderRef.current.stop();
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-4xl max-h-[90vh] bg-[#0D0F17] border border-white/12 rounded-2xl flex flex-col overflow-hidden">
        <div className="px-6 py-4 border-b border-white/8 flex items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-lg font-bold text-white">
              Free Live Streamer &amp; Video-Call Bodies
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Generate free open-weights Wan 2.2 / LTX-Video loops, import real-human clips, or export to RTX 4060 ComfyUI
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-2 rounded-lg text-slate-400 hover:text-white hover:bg-[#131622] cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-6 overflow-y-auto space-y-6">
          {activePersona && (
            <div className="p-4 rounded-xl bg-[#131622] border border-white/10 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-center gap-3 min-w-0">
                <img
                  src={activePersona.imageUrl}
                  alt={activePersona.name}
                  className="w-11 h-11 rounded-lg object-cover border border-white/10 shrink-0"
                />
                <div className="min-w-0">
                  <div className="text-sm font-semibold text-white truncate">
                    Target Identity: {activePersona.name}
                  </div>
                  <div className="text-xs text-slate-400 truncate mt-0.5">
                    {traits
                      ? `${formatBuildLabel(traits.bodyBuild)} · ${formatGenderLabel(traits.gender)} · ${traits.skinTone} skin · ${formatSceneLabel(traits.idealScene)}`
                      : 'Upload or analyze portrait to auto-detect physique & lighting'}
                  </div>
                </div>
              </div>
              {activeClipId && (
                <button
                  type="button"
                  onClick={() => onSelectClip(null)}
                  className="px-3 py-1.5 rounded-lg border border-white/15 text-xs text-slate-300 hover:text-white whitespace-nowrap shrink-0 cursor-pointer"
                >
                  Use Still Portrait Anchor Instead
                </button>
              )}
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* Left column: Physique & Scene Tagging */}
            <div className="p-4 rounded-xl bg-[#131622]/70 border border-white/8 space-y-4">
              <div className="text-xs font-semibold text-white">
                1. Physique &amp; Scene Match Profile
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] text-slate-400">Body Build</label>
                <div className="grid grid-cols-4 gap-1.5">
                  {BUILD_OPTIONS.map((b) => (
                    <button
                      key={b}
                      type="button"
                      onClick={() => setBodyBuild(b)}
                      className={`py-1.5 rounded-lg text-xs font-medium border cursor-pointer transition-colors ${
                        bodyBuild === b
                          ? 'bg-[#00F0FF]/15 border-[#00F0FF] text-[#00F0FF]'
                          : 'bg-[#0D0F17] border-white/10 text-slate-300 hover:border-white/25'
                      }`}
                    >
                      {formatBuildLabel(b)}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <label className="text-[11px] text-slate-400">Presentation</label>
                  <select
                    value={gender}
                    onChange={(e) => setGender(e.target.value as BodyGender)}
                    className="w-full px-3 py-2 rounded-lg bg-[#0D0F17] border border-white/12 text-xs text-white focus:outline-none focus:border-[#00F0FF]"
                  >
                    {GENDER_OPTIONS.map((g) => (
                      <option key={g} value={g}>
                        {formatGenderLabel(g)}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="space-y-1.5">
                  <label className="text-[11px] text-slate-400">Skin Tone</label>
                  <select
                    value={skinTone}
                    onChange={(e) => setSkinTone(e.target.value as SkinToneClass)}
                    className="w-full px-3 py-2 rounded-lg bg-[#0D0F17] border border-white/12 text-xs text-white focus:outline-none focus:border-[#00F0FF]"
                  >
                    {SKIN_OPTIONS.map((s) => (
                      <option key={s} value={s}>
                        {s.charAt(0).toUpperCase() + s.slice(1)}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] text-slate-400">Live Framing Scene</label>
                <div className="grid grid-cols-3 gap-1.5">
                  {SCENE_OPTIONS.map((sc) => (
                    <button
                      key={sc}
                      type="button"
                      onClick={() => setScene(sc)}
                      className={`py-1.5 px-2 rounded-lg text-[11px] font-medium border cursor-pointer transition-colors ${
                        scene === sc
                          ? 'bg-[#00F0FF]/15 border-[#00F0FF] text-[#00F0FF]'
                          : 'bg-[#0D0F17] border-white/10 text-slate-300 hover:border-white/25'
                      }`}
                    >
                      {formatSceneLabel(sc)}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1.5">
                <label className="text-[11px] text-slate-400">Clip Label (Optional)</label>
                <input
                  type="text"
                  value={clipName}
                  onChange={(e) => setClipName(e.target.value)}
                  placeholder={`${formatBuildLabel(bodyBuild)} ${formatSceneLabel(scene)}`}
                  className="w-full px-3 py-2 rounded-lg bg-[#0D0F17] border border-white/12 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-[#00F0FF]"
                />
              </div>

              <div className="pt-1 border-t border-white/8 flex items-center justify-between gap-2">
                <span className="text-[11px] text-slate-400">Have local ComfyUI on RTX 4060?</span>
                <button
                  type="button"
                  onClick={handleExportComfyWorkflow}
                  className="px-2.5 py-1.5 rounded-lg border border-white/15 hover:border-[#00F0FF]/60 text-[11px] text-slate-200 flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
                >
                  <Cpu className="w-3 h-3 text-[#00F0FF]" />
                  Export Wan 2.2 JSON
                </button>
              </div>
            </div>

            {/* Right column: Free Cloud AI / Stock Real Human / Capture */}
            <div className="p-4 rounded-xl bg-[#131622]/70 border border-white/8 space-y-3.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-white">2. Source Living Human Video</span>
                <div className="flex items-center gap-1 p-0.5 rounded-lg bg-[#0D0F17]">
                  {(
                    [
                      { id: 'free-ai', label: 'Free AI Video' },
                      { id: 'stock', label: 'Real Human Search' },
                      { id: 'capture', label: 'Upload / Cam' },
                    ] as const
                  ).map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setSourceTab(t.id)}
                      className={`px-2 py-1 rounded-md text-[11px] font-medium cursor-pointer transition-colors ${
                        sourceTab === t.id ? 'bg-[#00F0FF] text-[#090A0F]' : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>
              </div>

              {sourceTab === 'free-ai' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                    {(
                      [
                        { id: 'auto', label: 'Auto Best (Free)' },
                        { id: 'wan22', label: 'Wan 2.2 14B' },
                        { id: 'ltx', label: 'LTX Distilled' },
                        { id: 'veo', label: 'Veo (Paid)' },
                      ] as Array<{ id: FreeAiEngine; label: string }>
                    ).map((eng) => (
                      <button
                        key={eng.id}
                        type="button"
                        disabled={eng.id === 'veo' && !hasGeminiKey}
                        onClick={() => setAiEngine(eng.id)}
                        className={`py-1.5 px-2 rounded-lg text-[11px] font-medium border cursor-pointer disabled:opacity-40 ${
                          aiEngine === eng.id
                            ? 'bg-[#00F0FF]/12 border-[#00F0FF] text-[#00F0FF]'
                            : 'bg-[#0D0F17] border-white/10 text-slate-300'
                        }`}
                      >
                        {eng.label}
                      </button>
                    ))}
                  </div>

                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      onClick={() => setGenMode('physique-body')}
                      className={`py-1.5 px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                        genMode === 'physique-body'
                          ? 'bg-[#00F0FF]/12 border-[#00F0FF] text-[#00F0FF]'
                          : 'bg-[#0D0F17] border-white/10 text-slate-300'
                      }`}
                    >
                      Matched Physique Host
                    </button>
                    <button
                      type="button"
                      onClick={() => setGenMode('identity-reference')}
                      className={`py-1.5 px-2.5 rounded-lg text-[11px] font-medium border cursor-pointer ${
                        genMode === 'identity-reference'
                          ? 'bg-[#00F0FF]/12 border-[#00F0FF] text-[#00F0FF]'
                          : 'bg-[#0D0F17] border-white/10 text-slate-300'
                      }`}
                    >
                      Animate Target Photo
                    </button>
                  </div>

                  <textarea
                    rows={2}
                    value={customPrompt}
                    onChange={(e) => setCustomPrompt(e.target.value)}
                    placeholder="Optional wardrobe/room note (e.g. grey hoodie, warm desk lamp, home office)..."
                    className="w-full px-3 py-2 rounded-lg bg-[#0D0F17] border border-white/12 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-[#00F0FF] resize-none"
                  />

                  <input
                    type="password"
                    value={hfToken}
                    onChange={(e) => setHfToken(e.target.value)}
                    placeholder="Optional free Hugging Face token (hf_...) for higher ZeroGPU queue priority"
                    className="w-full px-3 py-1.5 rounded-lg bg-[#0D0F17] border border-white/10 text-[11px] text-white placeholder:text-slate-500 focus:outline-none focus:border-[#00F0FF]"
                  />

                  <button
                    type="button"
                    disabled={generating}
                    onClick={handleGenerateAiVideo}
                    className="w-full py-2.5 px-4 rounded-lg bg-[#00F0FF] text-[#090A0F] text-xs font-semibold hover:bg-[#3CF5FF] disabled:opacity-50 flex items-center justify-center gap-2 cursor-pointer"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    {generating
                      ? 'Generating Free AI Living Video (~30–90s)...'
                      : 'Generate Free Living Base Video'}
                  </button>
                </div>
              )}

              {sourceTab === 'stock' && (
                <div className="space-y-2.5">
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={stockQuery}
                      onChange={(e) => setStockQuery(e.target.value)}
                      placeholder={`Search real human (${formatBuildLabel(bodyBuild)} ${formatSceneLabel(scene)})`}
                      className="flex-1 px-3 py-2 rounded-lg bg-[#0D0F17] border border-white/12 text-xs text-white placeholder:text-slate-500 focus:outline-none focus:border-[#00F0FF]"
                    />
                    <button
                      type="button"
                      disabled={searchingStock}
                      onClick={handleSearchStock}
                      className="px-3 py-2 rounded-lg bg-[#00F0FF] text-[#090A0F] text-xs font-semibold hover:bg-[#3CF5FF] disabled:opacity-50 flex items-center gap-1.5 cursor-pointer whitespace-nowrap"
                    >
                      <Search className="w-3.5 h-3.5" />
                      {searchingStock ? 'Searching...' : 'Find Real Humans'}
                    </button>
                  </div>

                  <input
                    type="password"
                    value={pexelsKey}
                    onChange={(e) => setPexelsKey(e.target.value)}
                    placeholder="Optional free Pexels API key for studio HD clips (or leave blank for zero-key Archive)"
                    className="w-full px-3 py-1.5 rounded-lg bg-[#0D0F17] border border-white/10 text-[11px] text-white placeholder:text-slate-500 focus:outline-none focus:border-[#00F0FF]"
                  />

                  <div className="max-h-44 overflow-y-auto space-y-2">
                    {stockResults.map((item) => (
                      <div
                        key={item.id}
                        className="p-2 rounded-lg bg-[#0D0F17] border border-white/10 flex items-center justify-between gap-2.5"
                      >
                        {item.thumbnailUrl && (
                          <img
                            src={item.thumbnailUrl}
                            alt={item.title}
                            className="w-14 h-9 rounded object-cover shrink-0 bg-black"
                          />
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="text-[11px] font-medium text-white truncate">
                            {item.title}
                          </div>
                          <div className="text-[10px] text-slate-400">
                            {item.source.toUpperCase()} · {item.durationSec}s
                          </div>
                        </div>
                        <button
                          type="button"
                          disabled={importingStockId === item.id}
                          onClick={() => handleImportStockClip(item)}
                          className="px-2.5 py-1.5 rounded-md bg-[#131622] border border-[#00F0FF]/50 text-[11px] font-semibold text-[#00F0FF] hover:bg-[#00F0FF]/10 flex items-center gap-1 cursor-pointer whitespace-nowrap"
                        >
                          <Download className="w-3 h-3" />
                          {importingStockId === item.id ? 'Saving...' : 'Use Clip'}
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {sourceTab === 'capture' && (
                <div className="space-y-3">
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="px-3 py-2 rounded-lg bg-[#0D0F17] border border-white/15 hover:border-[#00F0FF]/60 text-xs font-medium text-white flex items-center gap-1.5 cursor-pointer"
                    >
                      <Upload className="w-3.5 h-3.5 text-[#00F0FF]" />
                      Upload MP4 / WebM
                    </button>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="video/mp4,video/webm,video/quicktime"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) handleUploadVideo(f);
                        e.target.value = '';
                      }}
                    />

                    {recordingSample ? (
                      <button
                        type="button"
                        onClick={stopWebcamSample}
                        className="px-3 py-2 rounded-lg bg-[#FF2A85] text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
                      >
                        <Square className="w-3.5 h-3.5 fill-current" />
                        Stop ({recordCountdown}s)
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={startWebcamSample}
                        className="px-3 py-2 rounded-lg bg-[#0D0F17] border border-white/15 hover:border-[#FF2A85]/60 text-xs font-medium text-white flex items-center gap-1.5 cursor-pointer"
                      >
                        <Circle className="w-3.5 h-3.5 fill-[#FF2A85] text-[#FF2A85]" />
                        Record 6s Webcam Loop
                      </button>
                    )}
                  </div>

                  {recordingSample && (
                    <video
                      ref={previewVidRef}
                      muted
                      playsInline
                      className="w-full h-36 rounded-lg object-cover bg-black border border-[#FF2A85]/40"
                    />
                  )}
                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Sit naturally in front of your camera for 6 seconds (or upload any waist-up video). PersonaLab swaps your target identity onto it and drives live mouth, blink, and head behavior.
                  </p>
                </div>
              )}
            </div>
          </div>

          {genNote && (
            <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-200">
              {genNote}
            </div>
          )}

          {error && (
            <div className="p-3 rounded-xl bg-[#FF2A85]/12 border border-[#FF2A85]/35 text-xs text-[#FF85B8]">
              {error}
            </div>
          )}

          <div className="space-y-2.5 border-t border-white/8 pt-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold text-slate-300">
                Saved Live Base Human Loops ({clips.length})
              </h3>
            </div>

            {clips.length === 0 ? (
              <div className="p-6 rounded-xl border border-dashed border-white/12 bg-[#131622]/40 text-center text-xs text-slate-400">
                No living base videos yet. Generate one free with Wan 2.2 / LTX above, search real-human clips, record a 6s webcam loop, or upload any streamer clip.
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {clips.map((clip) => {
                  const isActive = clip.id === activeClipId;
                  const matchScore = traits ? scoreBaseClipMatch(traits, clip) : null;
                  return (
                    <div
                      key={clip.id}
                      className={`p-3.5 rounded-xl border flex items-center justify-between gap-3 transition-colors ${
                        isActive
                          ? 'bg-[#131622] border-[#00F0FF]/70'
                          : 'bg-[#131622]/55 border-white/8 hover:border-white/20'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <MonitorPlay
                            className={`w-4 h-4 shrink-0 ${
                              isActive ? 'text-[#00F0FF]' : 'text-slate-400'
                            }`}
                          />
                          <span className="text-xs font-semibold text-white truncate">
                            {clip.name}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-400 mt-1 flex flex-wrap items-center gap-1.5">
                          <span>{formatBuildLabel(clip.bodyBuild)}</span>
                          <span aria-hidden="true">·</span>
                          <span>{formatGenderLabel(clip.gender)}</span>
                          <span aria-hidden="true">·</span>
                          <span>{formatSceneLabel(clip.scene)}</span>
                          <span aria-hidden="true">·</span>
                          <span className="font-mono">{clip.durationSec}s</span>
                          {matchScore !== null && (
                            <>
                              <span aria-hidden="true">·</span>
                              <span className="text-[#00F0FF]">{matchScore}pt match</span>
                            </>
                          )}
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          onClick={() => onSelectClip(isActive ? null : clip.id)}
                          className={`px-2.5 py-1.5 rounded-lg text-[11px] font-semibold flex items-center gap-1 cursor-pointer whitespace-nowrap ${
                            isActive
                              ? 'bg-[#00F0FF] text-[#090A0F]'
                              : 'bg-[#0D0F17] border border-white/15 text-slate-200 hover:border-[#00F0FF]/60'
                          }`}
                        >
                          {isActive && <CheckCircle2 className="w-3 h-3" />}
                          {isActive ? 'Active' : 'Use Loop'}
                        </button>
                        <button
                          type="button"
                          onClick={() => onDeleteClip(clip.id)}
                          title="Delete base video"
                          className="p-1.5 rounded-lg text-slate-500 hover:text-[#FF2A85] hover:bg-black/30 cursor-pointer"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
