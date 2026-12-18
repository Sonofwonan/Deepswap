import React, { useState } from 'react';
import { X, MonitorPlay, Copy, Check, PictureInPicture2 } from 'lucide-react';

interface ObsOutputModalProps {
  isOpen: boolean;
  onClose: () => void;
  onEnterCleanFeed: () => void;
  onOpenPipWindow: () => void;
  supportsPip: boolean;
}

export const ObsOutputModal: React.FC<ObsOutputModalProps> = ({
  isOpen,
  onClose,
  onEnterCleanFeed,
  onOpenPipWindow,
  supportsPip,
}) => {
  const [copied, setCopied] = useState(false);

  if (!isOpen) return null;

  const obsUrl = `${window.location.origin}${window.location.pathname}?obs=clean`;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(obsUrl);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-lg bg-[#0D0F17] border border-white/12 rounded-2xl overflow-hidden">
        <div className="px-6 py-4 border-b border-white/8 flex items-center justify-between">
          <div>
            <h2 className="font-display text-lg font-bold text-white">
              OBS & Virtual Camera Output
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Route your chromeless 60 FPS feed into OBS Studio, Zoom, or Discord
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

        <div className="p-6 space-y-5">
          <div className="p-4 rounded-xl bg-[#131622] border border-white/8 space-y-3">
            <h3 className="text-xs font-semibold text-white">
              01. Chromeless Clean Feed (Recommended for OBS Window Capture)
            </h3>
            <p className="text-xs text-slate-400 leading-relaxed">
              Switches this viewport to a pure 16:9 broadcast canvas with zero UI overlays. In OBS Studio, add a Window Capture source, then click Start Virtual Camera to use in Discord, Meet, or Twitch.
            </p>
            <div className="flex flex-wrap items-center gap-2.5 pt-1">
              <button
                type="button"
                onClick={() => {
                  onClose();
                  onEnterCleanFeed();
                }}
                className="px-4 py-2 rounded-lg text-xs font-semibold bg-[#00F0FF] text-[#090A0F] hover:bg-[#3CF5FF] flex items-center gap-2 cursor-pointer"
              >
                <MonitorPlay className="w-3.5 h-3.5" />
                Enter Clean Feed
              </button>
              {supportsPip && (
                <button
                  type="button"
                  onClick={() => {
                    onClose();
                    onOpenPipWindow();
                  }}
                  className="px-4 py-2 rounded-lg text-xs font-semibold border border-white/12 text-slate-200 hover:border-[#00F0FF]/50 hover:text-[#00F0FF] flex items-center gap-2 cursor-pointer"
                >
                  <PictureInPicture2 className="w-3.5 h-3.5" />
                  Floating PiP Feed
                </button>
              )}
            </div>
          </div>

          <div className="p-4 rounded-xl bg-[#131622] border border-white/8 space-y-2.5">
            <h3 className="text-xs font-semibold text-white">
              02. Direct Clean Feed URL
            </h3>
            <p className="text-xs text-slate-400">
              Opens PersonaLab directly in clean broadcast mode (press Esc anytime to exit).
            </p>
            <div className="flex items-center gap-2">
              <input
                type="text"
                readOnly
                value={obsUrl}
                className="flex-1 px-3 py-2 rounded-lg bg-[#090A0F] border border-white/10 font-mono text-xs text-slate-300 focus:outline-none"
              />
              <button
                type="button"
                onClick={handleCopy}
                className="px-3 py-2 rounded-lg text-xs font-medium bg-[#090A0F] border border-white/12 text-white hover:border-[#00F0FF] flex items-center gap-1.5 whitespace-nowrap cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-400" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
