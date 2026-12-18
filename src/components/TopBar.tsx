import React from 'react';

export type StudioPanelTarget = 'studio' | 'engine' | 'forge' | 'obs';

interface TopBarProps {
  activeSection: StudioPanelTarget;
  onSelectSection: (section: StudioPanelTarget) => void;
  onEnterCleanFeed: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  activeSection,
  onSelectSection,
  onEnterCleanFeed,
}) => {
  const navItems: Array<{ id: StudioPanelTarget; label: string }> = [
    { id: 'studio', label: 'Live Studio' },
    { id: 'engine', label: 'Model Engine' },
    { id: 'forge', label: 'Persona Forge' },
    { id: 'obs', label: 'OBS Output' },
  ];

  return (
    <header className="h-14 shrink-0 border-b border-white/8 bg-[#0D0F17] px-6 flex items-center justify-between gap-8">
      {/* Zone 1: Single-element Brand Wordmark */}
      <button
        type="button"
        onClick={() => onSelectSection('studio')}
        className="font-display text-lg font-bold tracking-tight text-white whitespace-nowrap shrink-0 cursor-pointer hover:text-[#00F0FF] transition-colors focus-visible:outline-2 focus-visible:outline-[#00F0FF] rounded"
      >
        PersonaLab
      </button>

      {/* Zone 2: Clean single-line navigation links */}
      <nav className="hidden md:flex items-center gap-7" aria-label="Studio navigation">
        {navItems.map((item) => {
          const isActive = activeSection === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectSection(item.id)}
              className={`text-sm font-medium whitespace-nowrap shrink-0 py-1 border-b-2 transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-[#00F0FF] ${
                isActive
                  ? 'text-[#00F0FF] border-[#00F0FF]'
                  : 'text-slate-400 border-transparent hover:text-white'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Zone 3: Single Primary Action */}
      <div className="flex items-center shrink-0">
        <button
          type="button"
          onClick={onEnterCleanFeed}
          className="px-4 py-2 rounded-lg text-xs font-semibold bg-[#00F0FF] text-[#090A0F] hover:bg-[#3CF5FF] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#00F0FF]"
        >
          Clean OBS Feed
        </button>
      </div>
    </header>
  );
};
