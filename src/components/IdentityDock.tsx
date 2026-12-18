import React, { useRef } from 'react';
import { Upload, Sparkles, Trash2, UserCheck, AlertTriangle, ImagePlus, Video, ScanFace } from 'lucide-react';
import { formatBuildLabel, formatGenderLabel, formatSceneLabel } from '../engine/baseVideoStore';
import type { PersonaProfile } from '../types/studio';

interface IdentityDockProps {
  personas: PersonaProfile[];
  selectedId: string | null;
  extractingId: string | null;
  analyzingId: string | null;
  hasGeminiKey: boolean;
  activeBaseClipName: string | null;
  onSelectPersona: (id: string) => void;
  onUploadPersona: (file: File) => void;
  onDeletePersona: (id: string) => void;
  onAnalyzePersona: (persona: PersonaProfile) => void;
  onOpenBaseModal: () => void;
  onOpenForge: () => void;
}

export const IdentityDock: React.FC<IdentityDockProps> = ({
  personas,
  selectedId,
  extractingId,
  analyzingId,
  hasGeminiKey,
  activeBaseClipName,
  onSelectPersona,
  onUploadPersona,
  onDeletePersona,
  onAnalyzePersona,
  onOpenBaseModal,
  onOpenForge,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);

  return (
    <aside className="w-full lg:w-[272px] shrink-0 border-b lg:border-b-0 lg:border-r border-white/8 bg-[#0D0F17] flex flex-col">
      <div className="px-4 py-3.5 border-b border-white/8 flex items-center justify-between gap-3">
        <div>
          <h2 className="font-display text-sm font-semibold text-white">Target Human</h2>
          <p className="text-xs text-slate-400">User-uploaded photos only</p>
        </div>
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-[#00F0FF] text-[#090A0F] hover:bg-[#3CF5FF] transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer font-semibold"
        >
          <Upload className="w-3.5 h-3.5" />
          Upload
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onUploadPersona(file);
            e.target.value = '';
          }}
        />
      </div>

      <div className="p-3 space-y-2 overflow-y-auto flex-1 max-h-[340px] lg:max-h-none">
        {personas.length === 0 ? (
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="w-full p-5 rounded-xl border border-dashed border-white/20 bg-[#131622]/70 hover:border-[#00F0FF]/60 hover:bg-[#131622] transition-colors flex flex-col items-center text-center gap-2.5 cursor-pointer"
          >
            <div className="w-10 h-10 rounded-full bg-[#00F0FF]/12 border border-[#00F0FF]/35 flex items-center justify-center text-[#00F0FF]">
              <ImagePlus className="w-5 h-5" />
            </div>
            <div className="text-xs font-semibold text-white">Upload Target Identity</div>
            <p className="text-[11px] text-slate-400 leading-relaxed">
              Upload a clear front-facing photo of a real human (head &amp; shoulders work best for Anchor mode).
            </p>
          </button>
        ) : (
          personas.map((persona) => {
            const isSelected = persona.id === selectedId;
            const isExtracting = extractingId === persona.id;
            const isAnalyzing = analyzingId === persona.id;

            return (
              <div
                key={persona.id}
                className={`group relative rounded-xl border transition-all ${
                  isSelected
                    ? 'bg-[#131622] border-[#00F0FF]/70 shadow-[0_0_20px_rgba(0,240,255,0.08)]'
                    : 'bg-[#131622]/60 border-white/8 hover:border-white/20 hover:bg-[#131622]'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectPersona(persona.id)}
                  className="w-full p-2.5 flex items-center gap-3 text-left cursor-pointer focus-visible:outline-2 focus-visible:outline-[#00F0FF] rounded-xl"
                >
                  <div className="relative w-12 h-12 rounded-lg overflow-hidden bg-[#090A0F] shrink-0 border border-white/10">
                    <img
                      src={persona.imageUrl}
                      alt={persona.name}
                      referrerPolicy="no-referrer"
                      className="w-full h-full object-cover"
                    />
                    {(isExtracting || isAnalyzing) && (
                      <div className="absolute inset-0 bg-black/70 flex items-center justify-center">
                        <div className="w-4 h-4 border-2 border-[#00F0FF] border-t-transparent rounded-full animate-spin" />
                      </div>
                    )}
                  </div>

                  <div className="min-w-0 flex-1 pr-5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-medium text-white truncate">
                        {persona.name}
                      </span>
                      {isSelected && (
                        <UserCheck className="w-3.5 h-3.5 text-[#00F0FF] shrink-0" />
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400 truncate mt-0.5">
                      {persona.traits
                        ? `${formatBuildLabel(persona.traits.bodyBuild)} · ${formatGenderLabel(persona.traits.gender)} · ${formatSceneLabel(persona.traits.idealScene)}`
                        : persona.tag}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5 flex items-center gap-1.5">
                      <span>
                        {persona.landmarks
                          ? persona.bodyCutoutUrl
                            ? 'Face + Anchor ready'
                            : '478pt ready'
                          : isExtracting
                            ? 'Analyzing...'
                            : 'Pending'}
                      </span>
                      {persona.arcfaceEmbedding && (
                        <>
                          <span aria-hidden="true">·</span>
                          <span className="text-[#00F0FF]/80">ArcFace</span>
                        </>
                      )}
                    </div>
                  </div>
                </button>

                {isSelected && (
                  <div className="px-2.5 pb-2.5 pt-1 border-t border-white/6 flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={!hasGeminiKey || isAnalyzing}
                      onClick={() => onAnalyzePersona(persona)}
                      title={
                        hasGeminiKey
                          ? 'Detect physique, skin tone, and lighting via Gemini AI'
                          : 'Add GEMINI_API_KEY in Secrets to enable AI physique analysis'
                      }
                      className="flex-1 py-1.5 px-2 rounded-lg bg-[#090A0F] border border-white/10 hover:border-[#00F0FF]/50 text-[11px] font-medium text-slate-200 disabled:opacity-45 flex items-center justify-center gap-1 cursor-pointer whitespace-nowrap"
                    >
                      <ScanFace className="w-3 h-3 text-[#00F0FF]" />
                      {isAnalyzing ? 'Scanning...' : persona.traits ? 'Re-Scan Fit' : 'AI Fit Scan'}
                    </button>
                    <button
                      type="button"
                      onClick={onOpenBaseModal}
                      className="flex-1 py-1.5 px-2 rounded-lg bg-[#090A0F] border border-[#00F0FF]/35 hover:border-[#00F0FF] text-[11px] font-medium text-[#00F0FF] flex items-center justify-center gap-1 cursor-pointer whitespace-nowrap"
                    >
                      <Video className="w-3 h-3" />
                      Live Body
                    </button>
                  </div>
                )}

                {persona.alignmentWarning && (
                  <div className="px-2.5 pb-2 text-[11px] text-amber-400 flex items-center gap-1.5">
                    <AlertTriangle className="w-3 h-3 shrink-0" />
                    <span className="truncate">{persona.alignmentWarning}</span>
                  </div>
                )}

                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeletePersona(persona.id);
                  }}
                  title="Remove identity"
                  className="absolute top-2 right-2 p-1 rounded-md text-slate-500 hover:text-[#FF2A85] hover:bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })
        )}
      </div>

      <div className="p-3 border-t border-white/8 space-y-2">
        {activeBaseClipName && (
          <button
            type="button"
            onClick={onOpenBaseModal}
            className="w-full py-2 px-3 rounded-lg bg-[#00F0FF]/10 border border-[#00F0FF]/35 text-[11px] font-medium text-[#00F0FF] hover:bg-[#00F0FF]/15 flex items-center justify-between gap-2 cursor-pointer"
          >
            <span className="truncate">Base Loop: {activeBaseClipName}</span>
            <Video className="w-3.5 h-3.5 shrink-0" />
          </button>
        )}
        <button
          type="button"
          onClick={onOpenForge}
          className="w-full py-2.5 px-3 rounded-lg border border-white/15 bg-[#131622] hover:border-[#00F0FF]/50 hover:text-[#00F0FF] text-slate-200 text-xs font-semibold flex items-center justify-center gap-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Sparkles className="w-3.5 h-3.5" />
          Generate Studio Portrait
        </button>
      </div>
    </aside>
  );
};
