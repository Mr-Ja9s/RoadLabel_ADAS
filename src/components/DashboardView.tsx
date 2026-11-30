import React, { useMemo } from 'react';
import { ADAS_CLASSES, RoadImageRecord, formatDuration } from '../types';
import { DatasetQAReport } from '../utils/iou';

interface DashboardViewProps {
  images: RoadImageRecord[];
  qaReport: DatasetQAReport;
  onGoToAnnotate: () => void;
  onGoToQA: () => void;
}

export const DashboardView: React.FC<DashboardViewProps> = ({
  images,
  qaReport,
  onGoToAnnotate,
  onGoToQA,
}) => {
  const stats = useMemo(() => {
    const totalImages = images.length;
    const unlabeled = images.filter((i) => i.status === 'unlabeled').length;
    const autoLabeled = images.filter((i) => i.status === 'auto-labeled').length;
    const reviewed = images.filter((i) => i.status === 'reviewed').length;

    let totalBoxes = 0;
    let humanDrawn = 0;
    let aiAccepted = 0;
    let aiEdited = 0;
    let aiPending = 0;
    let aiDeleted = 0;

    const classCounts: Record<string, number> = {};
    for (const c of ADAS_CLASSES) classCounts[c.id] = 0;

    for (const img of images) {
      aiDeleted += img.deletedAiCount;
      for (const box of img.boxes) {
        totalBoxes++;
        classCounts[box.classId] = (classCounts[box.classId] ?? 0) + 1;
        if (box.origin === 'human') {
          humanDrawn++;
        } else {
          if (box.aiOutcome === 'accepted') aiAccepted++;
          else if (box.aiOutcome === 'edited') aiEdited++;
          else aiPending++;
        }
      }
    }

    const totalAiResolved = aiAccepted + aiEdited + aiDeleted;
    const totalAiGenerated = totalAiResolved + aiPending;

    const pctAccepted = totalAiGenerated > 0 ? (aiAccepted / totalAiGenerated) * 100 : 0;
    const pctEdited = totalAiGenerated > 0 ? (aiEdited / totalAiGenerated) * 100 : 0;
    const pctDeleted = totalAiGenerated > 0 ? (aiDeleted / totalAiGenerated) * 100 : 0;
    const pctPending = totalAiGenerated > 0 ? (aiPending / totalAiGenerated) * 100 : 0;

    const timedImages = images.filter((i) => i.timeSpentSec > 0 || i.boxes.length > 0);
    const avgTimeOverall =
      timedImages.length > 0
        ? timedImages.reduce((s, i) => s + i.timeSpentSec, 0) / timedImages.length
        : 0;

    const autoAssistedImgs = timedImages.filter((i) => i.usedGemini);
    const manualImgs = timedImages.filter((i) => !i.usedGemini);

    const avgTimeAuto =
      autoAssistedImgs.length > 0
        ? autoAssistedImgs.reduce((s, i) => s + i.timeSpentSec, 0) / autoAssistedImgs.length
        : null;
    const avgTimeManual =
      manualImgs.length > 0
        ? manualImgs.reduce((s, i) => s + i.timeSpentSec, 0) / manualImgs.length
        : null;

    const maxClassCount = Math.max(1, ...Object.values(classCounts));

    return {
      totalImages,
      unlabeled,
      autoLabeled,
      reviewed,
      totalBoxes,
      humanDrawn,
      aiAccepted,
      aiEdited,
      aiPending,
      aiDeleted,
      totalAiGenerated,
      pctAccepted,
      pctEdited,
      pctDeleted,
      pctPending,
      avgTimeOverall,
      avgTimeAuto,
      avgTimeManual,
      autoCount: autoAssistedImgs.length,
      manualCount: manualImgs.length,
      classCounts,
      maxClassCount,
    };
  }, [images]);

  return (
    <div className="flex-1 overflow-y-auto bg-[#1A1A1A] p-6">
      <div className="max-w-[1360px] mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#333333] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#FFFFFF] tracking-tight">
              Dataset Quality &amp; Velocity Dashboard
            </h1>
            <p className="text-xs text-[#B5B5B5] mt-1">
              Live telemetry computed from IndexedDB annotations, local RF-DETR Nano pre-annotation
              audits, and QA second-pass IoU checks.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onGoToQA}
              className="px-3.5 py-2 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
            >
              Open QA Audit
            </button>
            <button
              type="button"
              onClick={onGoToAnnotate}
              className="px-3.5 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors whitespace-nowrap"
            >
              Return to Canvas
            </button>
          </div>
        </div>

        {/* 4-Column KPI Row */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">Total Images</p>
            <p className="text-3xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-2">
              {stats.totalImages}
            </p>
            <p className="text-xs text-[#888888] mt-2.5 font-mono tabular-nums">
              {stats.reviewed} reviewed · {stats.autoLabeled} auto · {stats.unlabeled} new
            </p>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">Total Bounding Boxes</p>
            <p className="text-3xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-2">
              {stats.totalBoxes}
            </p>
            <p className="text-xs text-[#888888] mt-2.5 font-mono tabular-nums">
              {stats.totalImages > 0
                ? `${(stats.totalBoxes / stats.totalImages).toFixed(1)} avg boxes / frame`
                : 'No frames imported'}
            </p>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">Avg Labeling Time</p>
            <p className="text-3xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-2">
              {stats.avgTimeOverall > 0 ? formatDuration(stats.avgTimeOverall) : '—'}
            </p>
            <p className="text-xs text-[#888888] mt-2.5 font-mono tabular-nums">
              Auto: {stats.avgTimeAuto !== null ? formatDuration(stats.avgTimeAuto) : '—'} · Manual:{' '}
              {stats.avgTimeManual !== null ? formatDuration(stats.avgTimeManual) : '—'}
            </p>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">Average QA IoU</p>
            <p
              className={`text-3xl font-mono font-semibold tabular-nums mt-2 ${
                qaReport.averageIoU === null
                  ? 'text-[#FFFFFF]'
                  : qaReport.averageIoU >= 0.8
                    ? 'text-[#22C55E]'
                    : 'text-[#F59A1B]'
              }`}
            >
              {qaReport.averageIoU !== null ? qaReport.averageIoU.toFixed(3) : '—'}
            </p>
            <p className="text-xs text-[#888888] mt-2.5 font-mono tabular-nums">
              {qaReport.completedImages} QA passes · {qaReport.totalFlagged} flagged &lt; 0.80
            </p>
          </div>
        </div>

        {/* Main 2-Column Analytical Split */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
          {/* Class Distribution Horizontal Bar Chart */}
          <section className="lg:col-span-7 bg-[#222222] border border-[#333333] rounded-md p-5 flex flex-col">
            <div className="flex items-baseline justify-between mb-4">
              <div>
                <h2 className="text-sm font-semibold text-[#FFFFFF]">Class Distribution</h2>
                <p className="text-xs text-[#B5B5B5] mt-0.5">
                  Instance counts across all 10 Indian road ADAS classes
                </p>
              </div>
              <span className="text-xs font-mono tabular-nums text-[#B5B5B5]">
                {stats.totalBoxes} total
              </span>
            </div>

            <div className="space-y-3 flex-1">
              {ADAS_CLASSES.map((cls) => {
                const count = stats.classCounts[cls.id] ?? 0;
                const share = stats.totalBoxes > 0 ? (count / stats.totalBoxes) * 100 : 0;
                const widthPct = count > 0 ? Math.max(2, (count / stats.maxClassCount) * 100) : 0;
                return (
                  <div key={cls.id} className="grid grid-cols-12 items-center gap-3 text-xs">
                    <div className="col-span-4 sm:col-span-3 flex items-center gap-2 min-w-0">
                      <span
                        className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                        style={{ backgroundColor: cls.color }}
                      />
                      <span className="text-[#E6E6E6] truncate">{cls.label}</span>
                    </div>
                    <div className="col-span-5 sm:col-span-6 h-5 bg-[#1A1A1A] border border-[#333333] rounded-sm overflow-hidden flex items-center">
                      <div
                        className="h-full transition-all duration-300"
                        style={{
                          width: `${widthPct}%`,
                          backgroundColor: cls.color,
                          opacity: 0.9,
                        }}
                      />
                    </div>
                    <div className="col-span-3 text-right font-mono tabular-nums">
                      <span className="text-[#FFFFFF] font-medium">{count}</span>
                      <span className="text-[#888888] ml-2 text-[11px]">{share.toFixed(1)}%</span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Right Column: AI Disposition + Auto vs Manual Timing */}
          <div className="lg:col-span-5 flex flex-col gap-5">
            {/* AI Box Accepted vs Edited vs Deleted */}
            <section className="bg-[#222222] border border-[#333333] rounded-md p-5">
              <div className="flex items-baseline justify-between mb-3">
                <div>
                  <h2 className="text-sm font-semibold text-[#FFFFFF]">
                    RF-DETR AI Box Disposition
                  </h2>
                  <p className="text-xs text-[#B5B5B5] mt-0.5">
                    Human review outcome of all locally detected AI boxes
                  </p>
                </div>
                <span className="text-xs font-mono tabular-nums text-[#B5B5B5]">
                  {stats.totalAiGenerated} AI boxes
                </span>
              </div>

              {stats.totalAiGenerated === 0 ? (
                <div className="py-6 text-center text-xs text-[#B5B5B5] bg-[#1A1A1A] border border-[#333333] rounded">
                  Run &ldquo;Detect (RF-DETR)&rdquo; on an image to track AI acceptance, edit, and
                  deletion rates.
                </div>
              ) : (
                <>
                  {/* Stacked bar */}
                  <div className="h-3 w-full bg-[#1A1A1A] rounded-sm overflow-hidden flex mb-4 border border-[#333333]">
                    {stats.pctAccepted > 0 && (
                      <div
                        style={{ width: `${stats.pctAccepted}%` }}
                        className="bg-[#22C55E] h-full"
                        title={`Accepted: ${stats.pctAccepted.toFixed(1)}%`}
                      />
                    )}
                    {stats.pctEdited > 0 && (
                      <div
                        style={{ width: `${stats.pctEdited}%` }}
                        className="bg-[#EE6F0C] h-full"
                        title={`Edited: ${stats.pctEdited.toFixed(1)}%`}
                      />
                    )}
                    {stats.pctDeleted > 0 && (
                      <div
                        style={{ width: `${stats.pctDeleted}%` }}
                        className="bg-[#F43F5E] h-full"
                        title={`Deleted: ${stats.pctDeleted.toFixed(1)}%`}
                      />
                    )}
                    {stats.pctPending > 0 && (
                      <div
                        style={{ width: `${stats.pctPending}%` }}
                        className="bg-[#F59A1B] h-full"
                        title={`Pending Review: ${stats.pctPending.toFixed(1)}%`}
                      />
                    )}
                  </div>

                  <div className="divide-y divide-[#2C2C2C] text-xs">
                    <div className="py-2 flex items-center justify-between">
                      <span className="flex items-center gap-2 text-[#E6E6E6]">
                        <span className="w-2.5 h-2.5 rounded-[2px] bg-[#22C55E]" />
                        Accepted as-is
                      </span>
                      <span className="font-mono tabular-nums text-[#FFFFFF]">
                        {stats.aiAccepted}{' '}
                        <span className="text-[#B5B5B5] ml-1.5">
                          ({stats.pctAccepted.toFixed(1)}%)
                        </span>
                      </span>
                    </div>
                    <div className="py-2 flex items-center justify-between">
                      <span className="flex items-center gap-2 text-[#E6E6E6]">
                        <span className="w-2.5 h-2.5 rounded-[2px] bg-[#EE6F0C]" />
                        Edited (moved / resized / reclassed)
                      </span>
                      <span className="font-mono tabular-nums text-[#FFFFFF]">
                        {stats.aiEdited}{' '}
                        <span className="text-[#B5B5B5] ml-1.5">
                          ({stats.pctEdited.toFixed(1)}%)
                        </span>
                      </span>
                    </div>
                    <div className="py-2 flex items-center justify-between">
                      <span className="flex items-center gap-2 text-[#E6E6E6]">
                        <span className="w-2.5 h-2.5 rounded-[2px] bg-[#F43F5E]" />
                        Deleted (false positive)
                      </span>
                      <span className="font-mono tabular-nums text-[#FFFFFF]">
                        {stats.aiDeleted}{' '}
                        <span className="text-[#B5B5B5] ml-1.5">
                          ({stats.pctDeleted.toFixed(1)}%)
                        </span>
                      </span>
                    </div>
                    <div className="py-2 flex items-center justify-between">
                      <span className="flex items-center gap-2 text-[#E6E6E6]">
                        <span className="w-2.5 h-2.5 rounded-[2px] bg-[#F59A1B]" />
                        Pending human review
                      </span>
                      <span className="font-mono tabular-nums text-[#FFFFFF]">
                        {stats.aiPending}{' '}
                        <span className="text-[#B5B5B5] ml-1.5">
                          ({stats.pctPending.toFixed(1)}%)
                        </span>
                      </span>
                    </div>
                  </div>
                </>
              )}
            </section>

            {/* Auto-Assisted vs Manual Labeling Time */}
            <section className="bg-[#222222] border border-[#333333] rounded-md p-5 flex-1">
              <h2 className="text-sm font-semibold text-[#FFFFFF]">
                Labeling Time: Auto-Assisted vs Fully Manual
              </h2>
              <p className="text-xs text-[#B5B5B5] mt-0.5 mb-4">
                Active annotation time tracked per frame
              </p>

              <div className="space-y-4">
                {(() => {
                  const maxSec = Math.max(
                    1,
                    stats.avgTimeAuto ?? 0,
                    stats.avgTimeManual ?? 0
                  );
                  return (
                    <>
                      <div>
                        <div className="flex items-center justify-between text-xs mb-1.5">
                          <span className="text-[#E6E6E6]">
                            Auto-Assisted ({stats.autoCount}{' '}
                            {stats.autoCount === 1 ? 'frame' : 'frames'})
                          </span>
                          <span className="font-mono tabular-nums font-semibold text-[#F59A1B]">
                            {stats.avgTimeAuto !== null
                              ? formatDuration(stats.avgTimeAuto)
                              : '—'}
                          </span>
                        </div>
                        <div className="h-2.5 bg-[#1A1A1A] border border-[#333333] rounded-sm overflow-hidden">
                          <div
                            className="h-full bg-gradient-to-r from-[#F59A1B] to-[#FF6F00] transition-all duration-300"
                            style={{
                              width:
                                stats.avgTimeAuto !== null
                                  ? `${Math.max(4, (stats.avgTimeAuto / maxSec) * 100)}%`
                                  : '0%',
                            }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="flex items-center justify-between text-xs mb-1.5">
                          <span className="text-[#E6E6E6]">
                            Fully Manual ({stats.manualCount}{' '}
                            {stats.manualCount === 1 ? 'frame' : 'frames'})
                          </span>
                          <span className="font-mono tabular-nums font-semibold text-[#E6E6E6]">
                            {stats.avgTimeManual !== null
                              ? formatDuration(stats.avgTimeManual)
                              : '—'}
                          </span>
                        </div>
                        <div className="h-2.5 bg-[#1A1A1A] border border-[#333333] rounded-sm overflow-hidden">
                          <div
                            className="h-full bg-[#666666] transition-all duration-300"
                            style={{
                              width:
                                stats.avgTimeManual !== null
                                  ? `${Math.max(4, (stats.avgTimeManual / maxSec) * 100)}%`
                                  : '0%',
                            }}
                          />
                        </div>
                      </div>
                    </>
                  );
                })()}

                {stats.avgTimeAuto !== null &&
                  stats.avgTimeManual !== null &&
                  stats.avgTimeManual > 0 && (
                    <div className="pt-3 border-t border-[#2C2C2C] text-xs text-[#B5B5B5]">
                      {stats.avgTimeAuto < stats.avgTimeManual ? (
                        <span>
                          RF-DETR Nano pre-annotation reduced mean frame labeling time by{' '}
                          <span className="font-mono font-semibold text-[#22C55E]">
                            {(
                              ((stats.avgTimeManual - stats.avgTimeAuto) / stats.avgTimeManual) *
                              100
                            ).toFixed(0)}
                            %
                          </span>
                          .
                        </span>
                      ) : (
                        <span>
                          Auto-assisted frames currently average{' '}
                          <span className="font-mono text-[#FFFFFF]">
                            {formatDuration(stats.avgTimeAuto - stats.avgTimeManual)}
                          </span>{' '}
                          longer than manual frames.
                        </span>
                      )}
                    </div>
                  )}
              </div>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
};
