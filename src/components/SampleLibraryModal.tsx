import React from 'react';
import { SAMPLE_SCENES, SampleSceneDef } from '../utils/imageUtils';
import { Check, Plus, X } from 'lucide-react';

interface SampleLibraryModalProps {
  isOpen: boolean;
  existingFilenames: Set<string>;
  loadingSceneId: string | null;
  isLoadingAll: boolean;
  onClose: () => void;
  onAddScene: (scene: SampleSceneDef) => void;
  onAddAllMissing: () => void;
}

export const SampleLibraryModal: React.FC<SampleLibraryModalProps> = ({
  isOpen,
  existingFilenames,
  loadingSceneId,
  isLoadingAll,
  onClose,
  onAddScene,
  onAddAllMissing,
}) => {
  if (!isOpen) return null;

  const missingCount = SAMPLE_SCENES.filter((s) => !existingFilenames.has(s.filename)).length;

  return (
    <div
      className="fixed inset-0 z-50 bg-[#0D0D0D]/80 backdrop-blur-[2px] flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl max-h-[86vh] bg-[#222222] border border-[#4A4A4A] rounded-md flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Orange gradient accent line */}
        <div className="h-1 bg-gradient-to-r from-[#F59A1B] to-[#FF6F00] shrink-0" />

        {/* Header */}
        <div className="px-5 py-4 border-b border-[#333333] flex items-center justify-between gap-4 shrink-0">
          <div>
            <h2 className="text-base font-semibold text-[#FFFFFF]">
              Indian Road Scene Sample Library
            </h2>
            <p className="text-xs text-[#B5B5B5] mt-0.5">
              Curated daytime, monsoon rain, and nighttime dashcam frames with pre-filled GPS
              coordinates. Click any scene to add it to your queue.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {missingCount > 0 && (
              <button
                type="button"
                onClick={onAddAllMissing}
                disabled={isLoadingAll || loadingSceneId !== null}
                className="px-3.5 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-50 rounded transition-colors whitespace-nowrap"
              >
                {isLoadingAll ? 'Adding Scenes...' : `Add All Remaining (${missingCount})`}
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close sample library"
              className="p-1.5 text-[#B5B5B5] hover:text-[#FFFFFF] border border-[#4A4A4A] rounded transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* 4-column visual thumbnail grid */}
        <div className="p-5 overflow-y-auto grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {SAMPLE_SCENES.map((scene) => {
            const added = existingFilenames.has(scene.filename);
            const busy = loadingSceneId === scene.id || isLoadingAll;
            return (
              <div
                key={scene.id}
                className="bg-[#1A1A1A] border border-[#333333] rounded overflow-hidden flex flex-col"
              >
                <div className="aspect-video bg-[#141414] overflow-hidden relative">
                  <img
                    src={scene.url}
                    alt={`${scene.title} — ${scene.city}`}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                </div>
                <div className="p-3 flex-1 flex flex-col justify-between gap-2.5">
                  <div>
                    <h3 className="text-xs font-semibold text-[#FFFFFF] truncate">{scene.title}</h3>
                    <p className="text-[11px] text-[#B5B5B5] mt-0.5 capitalize">
                      {scene.city} · {scene.condition}
                    </p>
                    <p className="text-[11px] text-[#888888] mt-1 leading-snug">
                      {scene.highlights}
                    </p>
                  </div>

                  {added ? (
                    <div className="flex items-center justify-center gap-1.5 py-1.5 text-[11px] font-medium text-[#22C55E] border border-[#333333] rounded bg-[#222222]">
                      <Check className="w-3.5 h-3.5" />
                      <span>In Queue</span>
                    </div>
                  ) : (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onAddScene(scene)}
                      className="w-full flex items-center justify-center gap-1.5 py-1.5 px-2.5 text-[11px] font-medium text-[#E6E6E6] hover:text-[#FFFFFF] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors disabled:opacity-40"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>{loadingSceneId === scene.id ? 'Adding...' : 'Add to Queue'}</span>
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
