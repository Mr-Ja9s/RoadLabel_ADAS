import React, { useState, useEffect } from 'react';
import { ADAS_CLASSES, DEFAULT_GUIDELINES, GuidelinesData } from '../types';
import { Check, RotateCcw, Save } from 'lucide-react';

interface GuidelinesViewProps {
  guidelines: GuidelinesData;
  onSave: (next: GuidelinesData) => Promise<void>;
}

const RULE_SECTIONS: Array<{
  key: keyof Omit<GuidelinesData, 'updatedAt' | 'sidebarSummary'>;
  title: string;
  hint: string;
}> = [
  {
    key: 'boxTightness',
    title: '01. Box Tightness & Boundaries',
    hint: 'Define pixel tolerance, mirrors, cargo racks, and shadow exclusions.',
  },
  {
    key: 'occlusion',
    title: '02. Occlusion & Crowded Traffic',
    hint: 'Rules for partially hidden road users, rider + two-wheeler grouping, and overlap thresholds.',
  },
  {
    key: 'truncation',
    title: '03. Frame-Edge Truncation',
    hint: 'Handling vehicles, pedestrians, and road hazards cut off by image borders.',
  },
  {
    key: 'smallObjects',
    title: '04. Small & Distant Objects',
    hint: 'Minimum pixel thresholds for far vehicles, signals, potholes, and speed breakers.',
  },
  {
    key: 'whatToSkip',
    title: '05. What to Skip / Exclusions',
    hint: 'Objects to exclude such as ego-hood, reflections, commercial billboards, and unidentifiable blurs.',
  },
];

export const GuidelinesView: React.FC<GuidelinesViewProps> = ({ guidelines, onSave }) => {
  const [draft, setDraft] = useState<GuidelinesData>(guidelines);
  const [savedNotice, setSavedNotice] = useState(false);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setDraft(guidelines);
  }, [guidelines]);

  const isDirty =
    draft.boxTightness !== guidelines.boxTightness ||
    draft.occlusion !== guidelines.occlusion ||
    draft.truncation !== guidelines.truncation ||
    draft.smallObjects !== guidelines.smallObjects ||
    draft.whatToSkip !== guidelines.whatToSkip ||
    draft.sidebarSummary !== guidelines.sidebarSummary;

  const handleSave = async () => {
    setSaving(true);
    try {
      await onSave({ ...draft, updatedAt: Date.now() });
      setSavedNotice(true);
      setTimeout(() => setSavedNotice(false), 2200);
    } finally {
      setSaving(false);
    }
  };

  const handleReset = () => {
    setDraft({ ...DEFAULT_GUIDELINES, updatedAt: Date.now() });
  };

  return (
    <div className="flex-1 overflow-y-auto bg-[#1A1A1A] p-6">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#333333] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#FFFFFF] tracking-tight">
              ADAS Annotation Guidelines
            </h1>
            <p className="text-xs text-[#B5B5B5] mt-1">
              Standardized labeling specification for Indian road datasets. Saved locally in
              IndexedDB and referenced in the annotation sidebar.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleReset}
              className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Defaults</span>
            </button>
            <button
              type="button"
              onClick={handleSave}
              disabled={saving}
              className="flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-50 rounded transition-colors whitespace-nowrap"
            >
              {savedNotice ? (
                <>
                  <Check className="w-3.5 h-3.5" />
                  <span>Saved</span>
                </>
              ) : (
                <>
                  <Save className="w-3.5 h-3.5" />
                  <span>{isDirty ? 'Save Guidelines' : 'Saved'}</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Visual Reference Examples for Indian Road Edge Cases */}
        <section className="space-y-2.5">
          <div>
            <h2 className="text-sm font-semibold text-[#FFFFFF]">
              Visual Reference Scenarios
            </h2>
            <p className="text-xs text-[#B5B5B5] mt-0.5">
              Common Indian road perception edge cases covered by the labeling rules below.
            </p>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="bg-[#222222] border border-[#333333] rounded-md overflow-hidden">
              <div className="aspect-video bg-[#1A1A1A] overflow-hidden">
                <img
                  src="/src/assets/images/indian_road_chennai_market_1796055920146.jpg"
                  alt="Dense urban market street with occluded pedestrians, auto-rickshaws, two-wheelers, and speed breaker"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="p-3.5">
                <h3 className="text-xs font-semibold text-[#FFFFFF]">
                  Dense Urban Occlusion &amp; Two-Wheelers
                </h3>
                <p className="text-[11px] text-[#B5B5B5] mt-1 leading-relaxed">
                  Group rider + scooter into one <span className="text-[#E6E6E6]">two-wheeler</span>{' '}
                  box. Label crossing pedestrians &gt;25% visible; skip shop boards.
                </p>
              </div>
            </div>

            <div className="bg-[#222222] border border-[#333333] rounded-md overflow-hidden">
              <div className="aspect-video bg-[#1A1A1A] overflow-hidden">
                <img
                  src="/src/assets/images/indian_road_monsoon_rain_1796054207586.jpg"
                  alt="Monsoon wet asphalt road with waterlogged pothole, heavy goods truck, and regulatory signs"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="p-3.5">
                <h3 className="text-xs font-semibold text-[#FFFFFF]">
                  Monsoon Potholes &amp; Reflections
                </h3>
                <p className="text-[11px] text-[#B5B5B5] mt-1 leading-relaxed">
                  Bound the physical crater edge of water-filled{' '}
                  <span className="text-[#E6E6E6]">potholes</span> in the drivable lane; exclude
                  headlight glare and road reflections.
                </p>
              </div>
            </div>

            <div className="bg-[#222222] border border-[#333333] rounded-md overflow-hidden">
              <div className="aspect-video bg-[#1A1A1A] overflow-hidden">
                <img
                  src="/src/assets/images/indian_road_jaipur_cattle_crossing_1796055921292.jpg"
                  alt="Semi-urban highway with stray cows crossing, speed breaker, warning sign, and approaching truck"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="p-3.5">
                <h3 className="text-xs font-semibold text-[#FFFFFF]">
                  Stray Animals &amp; Speed Breakers
                </h3>
                <p className="text-[11px] text-[#B5B5B5] mt-1 leading-relaxed">
                  Label each crossing cow individually as <span className="text-[#E6E6E6]">animal</span>{' '}
                  and draw tight full-width boxes on painted{' '}
                  <span className="text-[#E6E6E6]">speed breakers</span>.
                </p>
              </div>
            </div>
          </div>
        </section>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left 8 cols: Full Editable Rulebook */}
          <div className="lg:col-span-8 space-y-4">
            {RULE_SECTIONS.map((sec) => (
              <div
                key={sec.key}
                className="bg-[#222222] border border-[#333333] rounded-md p-4 space-y-2"
              >
                <div>
                  <label
                    htmlFor={`rule-${sec.key}`}
                    className="block text-sm font-semibold text-[#FFFFFF]"
                  >
                    {sec.title}
                  </label>
                  <p className="text-xs text-[#B5B5B5] mt-0.5">{sec.hint}</p>
                </div>
                <textarea
                  id={`rule-${sec.key}`}
                  rows={3}
                  value={draft[sec.key]}
                  onChange={(e) => setDraft((prev) => ({ ...prev, [sec.key]: e.target.value }))}
                  className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-3 py-2 text-xs leading-relaxed text-[#E6E6E6] focus:outline-none focus:border-[#EE6F0C] resize-y"
                />
              </div>
            ))}
          </div>

          {/* Right 4 cols: Sidebar Quick-Reference Editor + Fixed Class Taxonomy */}
          <div className="lg:col-span-4 space-y-5">
            <div className="bg-[#222222] border border-[#333333] rounded-md p-4 space-y-2.5">
              <div>
                <label
                  htmlFor="rule-sidebarSummary"
                  className="block text-sm font-semibold text-[#FFFFFF]"
                >
                  Sidebar Quick Summary
                </label>
                <p className="text-xs text-[#B5B5B5] mt-0.5">
                  Shown directly in the left sidebar while verifying RF-DETR Nano detections and
                  drawing ground-truth boxes.
                </p>
              </div>
              <textarea
                id="rule-sidebarSummary"
                rows={7}
                value={draft.sidebarSummary}
                onChange={(e) =>
                  setDraft((prev) => ({ ...prev, sidebarSummary: e.target.value }))
                }
                className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-3 py-2 text-xs leading-relaxed font-mono text-[#E6E6E6] focus:outline-none focus:border-[#EE6F0C] resize-y"
              />
            </div>

            <div className="bg-[#222222] border border-[#333333] rounded-md p-4">
              <h2 className="text-sm font-semibold text-[#FFFFFF] mb-2.5">
                Fixed 10-Class Taxonomy
              </h2>
              <div className="divide-y divide-[#2C2C2C] text-xs">
                {ADAS_CLASSES.map((cls) => (
                  <div key={cls.id} className="py-1.5 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <span
                        className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                        style={{ backgroundColor: cls.color }}
                      />
                      <span className="text-[#E6E6E6]">{cls.id}</span>
                    </div>
                    <span className="font-mono text-[11px] text-[#B5B5B5]">
                      Key [{cls.shortcut}] · ID {cls.index}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
