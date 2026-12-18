import React, { useState } from 'react';
import { X, Sparkles } from 'lucide-react';

interface PersonaForgeModalProps {
  isOpen: boolean;
  hasGeminiKey: boolean;
  onClose: () => void;
  onGenerated: (name: string, imageUrl: string, tier: 'fast' | 'pro') => void;
}

const STYLE_STARTERS = [
  'Photorealistic TV news anchor in tailored navy blazer, soft broadcast studio lighting',
  'Warm, natural conversational host in casual dark crewneck, soft key light',
  'Confident live streamer in modern dark attire, natural skin texture, studio backdrop',
  'Editorial presenter in minimalist charcoal jacket, softbox key and subtle rim light',
];

export const PersonaForgeModal: React.FC<PersonaForgeModalProps> = ({
  isOpen,
  hasGeminiKey,
  onClose,
  onGenerated,
}) => {
  const [name, setName] = useState('');
  const [prompt, setPrompt] = useState('');
  const [tier, setTier] = useState<'free-flux' | 'fast' | 'pro'>(hasGeminiKey ? 'fast' : 'free-flux');
  const [framing, setFraming] = useState<'upper-body' | 'portrait'>('upper-body');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!prompt.trim()) {
      setError('Enter a description first.');
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const useFreeFlux = tier === 'free-flux' || !hasGeminiKey;
      const endpoint = useFreeFlux ? '/api/personas/generate-free' : '/api/personas/generate';
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: prompt.trim(), tier, framing }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Request failed (${res.status})`);
      }
      onGenerated(name.trim() || 'Studio Portrait', data.imageUrl, tier === 'pro' ? 'pro' : 'fast');
      setName('');
      setPrompt('');
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to generate portrait.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-xl bg-[#0D0F17] border border-white/12 rounded-2xl overflow-hidden">
        <div className="px-6 py-4 border-b border-white/8 flex items-center justify-between">
          <div>
            <h2 className="font-display text-lg font-bold text-white">Studio Portrait Generator</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Generate a photorealistic front-aligned real human using Free Flux AI or Gemini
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

        <form onSubmit={handleSubmit} className="p-6 space-y-5">
          {!hasGeminiKey && (
            <div className="p-3.5 rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-xs text-emerald-200 leading-relaxed">
              Free Flux AI is active — no Gemini API key needed to generate photorealistic target humans.
            </div>
          )}

          <div className="space-y-1.5">
            <label className="block text-xs font-medium text-slate-300">
              Identity Name
            </label>
            <input
              type="text"
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Jordan Vance"
              className="w-full px-3.5 py-2.5 rounded-lg bg-[#131622] border border-white/12 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-[#00F0FF]"
            />
          </div>

          <div className="space-y-1.5">
            <label className="block text-xs font-medium text-slate-300">
              Real-Human Appearance & Wardrobe
            </label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Describe face, hair, clothing/outfit, and studio lighting..."
              className="w-full px-3.5 py-2.5 rounded-lg bg-[#131622] border border-white/12 text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-[#00F0FF] resize-none"
            />
            <div className="flex flex-wrap gap-1.5 pt-1">
              {STYLE_STARTERS.map((starter, i) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => setPrompt(starter)}
                  className="text-[11px] px-2.5 py-1 rounded-md bg-[#131622] border border-white/8 text-slate-400 hover:text-white hover:border-white/25 transition-colors text-left cursor-pointer"
                >
                  Style {i + 1}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <span className="block text-xs font-medium text-slate-300">Body Framing</span>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => setFraming('upper-body')}
                  className={`p-2.5 rounded-xl border text-left transition-colors cursor-pointer ${
                    framing === 'upper-body'
                      ? 'bg-[#131622] border-[#00F0FF]'
                      : 'bg-[#131622]/50 border-white/8 hover:border-white/20'
                  }`}
                >
                  <div className="text-xs font-semibold text-white">Upper Body</div>
                  <div className="text-[10px] text-slate-400 mt-0.5">Head & Shoulders</div>
                </button>
                <button
                  type="button"
                  onClick={() => setFraming('portrait')}
                  className={`p-2.5 rounded-xl border text-left transition-colors cursor-pointer ${
                    framing === 'portrait'
                      ? 'bg-[#131622] border-[#00F0FF]'
                      : 'bg-[#131622]/50 border-white/8 hover:border-white/20'
                  }`}
                >
                  <div className="text-xs font-semibold text-white">Portrait</div>
                  <div className="text-[10px] text-slate-400 mt-0.5">Tight Face Crop</div>
                </button>
              </div>
            </div>

            <div className="space-y-1.5">
              <span className="block text-xs font-medium text-slate-300">Synthesis Quality</span>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => setTier('free-flux')}
                  className={`p-2 rounded-xl border text-left transition-colors cursor-pointer ${
                    tier === 'free-flux'
                      ? 'bg-[#131622] border-[#00F0FF]'
                      : 'bg-[#131622]/50 border-white/8 hover:border-white/20'
                  }`}
                >
                  <div className="text-xs font-semibold text-white">Free</div>
                  <div className="text-[10px] text-slate-400 mt-0.5">Flux Open</div>
                </button>
                <button
                  type="button"
                  onClick={() => setTier('fast')}
                  className={`p-2 rounded-xl border text-left transition-colors cursor-pointer ${
                    tier === 'fast'
                      ? 'bg-[#131622] border-[#00F0FF]'
                      : 'bg-[#131622]/50 border-white/8 hover:border-white/20'
                  }`}
                >
                  <div className="text-xs font-semibold text-white">Fast</div>
                  <div className="text-[10px] text-slate-400 mt-0.5">Flash Img</div>
                </button>
                <button
                  type="button"
                  onClick={() => setTier('pro')}
                  className={`p-2 rounded-xl border text-left transition-colors cursor-pointer ${
                    tier === 'pro'
                      ? 'bg-[#131622] border-[#00F0FF]'
                      : 'bg-[#131622]/50 border-white/8 hover:border-white/20'
                  }`}
                >
                  <div className="text-xs font-semibold text-white">Pro 2K</div>
                  <div className="text-[10px] text-slate-400 mt-0.5">Nano 3</div>
                </button>
              </div>
            </div>
          </div>

          {error && (
            <div className="p-3 rounded-lg bg-[#FF2A85]/12 border border-[#FF2A85]/35 text-xs text-[#FF85B8]">
              {error}
            </div>
          )}

          <div className="flex items-center justify-end gap-3 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 rounded-lg text-xs font-medium text-slate-300 hover:text-white cursor-pointer"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={loading}
              className="px-5 py-2.5 rounded-lg text-xs font-semibold bg-[#00F0FF] text-[#090A0F] hover:bg-[#3CF5FF] disabled:opacity-60 flex items-center gap-2 cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {loading ? 'Synthesizing...' : 'Generate Persona'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
