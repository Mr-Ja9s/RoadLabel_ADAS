import React, { useMemo, useState, useEffect } from 'react';
import {
  ADAClassId,
  ADAS_CLASSES,
  CLASS_BY_ID,
  CLASS_BY_SHORTCUT,
  QABox,
  RoadImageRecord,
} from '../types';
import {
  DatasetQAReport,
  QA_IOU_THRESHOLD,
  QAMatchItem,
  evaluateImageQA,
} from '../utils/iou';
import { AnnotationCanvas, CanvasBox } from './AnnotationCanvas';
import { generateId } from '../utils/imageUtils';
import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  EyeOff,
  Layers,
  RefreshCw,
  ShieldCheck,
  Trash2,
} from 'lucide-react';

interface QAViewProps {
  images: RoadImageRecord[];
  qaReport: DatasetQAReport;
  onSampleQA: () => void;
  onUpdateQAPass2: (imageId: string, pass2Boxes: QABox[], completed?: boolean) => void;
  onAdoptPass2Box: (imageId: string, item: QAMatchItem) => void;
  onDeletePass1Box: (imageId: string, boxId: string) => void;
  onOpenInAnnotate: (imageId: string, boxId?: string) => void;
}

export const QAView: React.FC<QAViewProps> = ({
  images,
  qaReport,
  onSampleQA,
  onUpdateQAPass2,
  onAdoptPass2Box,
  onDeletePass1Box,
  onOpenInAnnotate,
}) => {
  const qaImages = useMemo(() => images.filter((img) => img.qaSelected), [images]);
  const labeledCount = useMemo(
    () => images.filter((img) => img.boxes.length > 0).length,
    [images]
  );

  const [activeQaImageId, setActiveQaImageId] = useState<string | null>(
    () => qaImages[0]?.id ?? null
  );
  const [viewMode, setViewMode] = useState<'blind' | 'audit'>('blind');
  const [activeClassId, setActiveClassId] = useState<ADAClassId>('car');
  const [selectedPass2Id, setSelectedPass2Id] = useState<string | null>(null);
  const [selectedFlagId, setSelectedFlagId] = useState<string | null>(null);

  useEffect(() => {
    if (qaImages.length === 0) {
      setActiveQaImageId(null);
      return;
    }
    if (!activeQaImageId || !qaImages.some((i) => i.id === activeQaImageId)) {
      const first = qaImages[0];
      setActiveQaImageId(first.id);
      setViewMode(first.qaCompleted ? 'audit' : 'blind');
    }
  }, [qaImages, activeQaImageId]);

  const activeImage = useMemo(
    () => qaImages.find((img) => img.id === activeQaImageId) ?? null,
    [qaImages, activeQaImageId]
  );

  const activeEval = useMemo(
    () => (activeImage && activeImage.qaCompleted ? evaluateImageQA(activeImage) : null),
    [activeImage]
  );

  useEffect(() => {
    if (viewMode !== 'blind' || !activeImage) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }
      if (CLASS_BY_SHORTCUT[e.key]) {
        const cls = CLASS_BY_SHORTCUT[e.key].id;
        setActiveClassId(cls);
        if (selectedPass2Id) {
          const updated = activeImage.qaPass2Boxes.map((b) =>
            b.id === selectedPass2Id ? { ...b, classId: cls } : b
          );
          onUpdateQAPass2(activeImage.id, updated, false);
        }
        return;
      }
      if ((e.key === 'Delete' || e.key === 'Backspace') && selectedPass2Id) {
        e.preventDefault();
        const updated = activeImage.qaPass2Boxes.filter((b) => b.id !== selectedPass2Id);
        setSelectedPass2Id(null);
        onUpdateQAPass2(activeImage.id, updated, false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [viewMode, activeImage, selectedPass2Id, onUpdateQAPass2]);

  const handleSelectImage = (img: RoadImageRecord) => {
    setActiveQaImageId(img.id);
    setSelectedPass2Id(null);
    setSelectedFlagId(null);
    setViewMode(img.qaCompleted ? 'audit' : 'blind');
  };

  const handleCreatePass2Box = (rect: {
    x: number;
    y: number;
    width: number;
    height: number;
    classId: ADAClassId;
  }) => {
    if (!activeImage) return;
    const newBox: QABox = {
      id: generateId('qa'),
      classId: rect.classId,
      x: rect.x,
      y: rect.y,
      width: rect.width,
      height: rect.height,
    };
    onUpdateQAPass2(activeImage.id, [...activeImage.qaPass2Boxes, newBox], false);
    setSelectedPass2Id(newBox.id);
  };

  const handleUpdatePass2Rect = (
    id: string,
    rect: { x: number; y: number; width: number; height: number }
  ) => {
    if (!activeImage) return;
    const updated = activeImage.qaPass2Boxes.map((b) =>
      b.id === id ? { ...b, ...rect } : b
    );
    onUpdateQAPass2(activeImage.id, updated, false);
  };

  const handleSubmitPass2 = () => {
    if (!activeImage) return;
    onUpdateQAPass2(activeImage.id, activeImage.qaPass2Boxes, true);
    setViewMode('audit');
    setSelectedPass2Id(null);
  };

  const blindCanvasBoxes: CanvasBox[] = useMemo(() => {
    if (!activeImage) return [];
    return activeImage.qaPass2Boxes.map((b) => ({
      id: b.id,
      classId: b.classId,
      x: b.x,
      y: b.y,
      width: b.width,
      height: b.height,
      badgeText: 'P2',
    }));
  }, [activeImage]);

  const { auditPass1Boxes, auditPass2Overlay } = useMemo(() => {
    if (!activeImage || !activeEval) {
      return { auditPass1Boxes: [] as CanvasBox[], auditPass2Overlay: [] as CanvasBox[] };
    }
    const selFlag = activeEval.items.find((it) => it.id === selectedFlagId) ?? null;

    const p1: CanvasBox[] = activeImage.boxes.map((b) => {
      const isHighlighted = selFlag?.pass1Box?.id === b.id;
      return {
        id: b.id,
        classId: b.classId,
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
        badgeText: 'P1',
        dashed: false,
        highlighted: isHighlighted,
        dimmed: selFlag ? !isHighlighted : false,
      };
    });

    const p2: CanvasBox[] = activeImage.qaPass2Boxes.map((b) => {
      const isHighlighted = selFlag?.pass2Box?.id === b.id;
      return {
        id: `p2_${b.id}`,
        classId: b.classId,
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
        badgeText: 'P2',
        dashed: true,
        highlighted: isHighlighted,
        dimmed: selFlag ? !isHighlighted : false,
      };
    });

    return { auditPass1Boxes: p1, auditPass2Overlay: p2 };
  }, [activeImage, activeEval, selectedFlagId]);

  const targetSampleCount = labeledCount > 0 ? Math.max(1, Math.ceil(labeledCount * 0.1)) : 0;

  return (
    <div className="flex flex-1 min-h-0 overflow-hidden bg-[#1A1A1A]">
      {/* LEFT QA QUEUE SIDEBAR */}
      <aside className="w-[264px] shrink-0 bg-[#222222] border-r border-[#333333] flex flex-col min-h-0">
        <div className="p-3.5 border-b border-[#333333] space-y-2.5">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold text-[#FFFFFF]">QA Second-Pass Queue</h2>
            <span className="text-xs font-mono tabular-nums text-[#B5B5B5]">
              {qaReport.completedImages}/{qaImages.length}
            </span>
          </div>
          <p className="text-[11px] text-[#B5B5B5] leading-relaxed">
            Double-blind audit samples 10% of labeled frames ({targetSampleCount} of {labeledCount}{' '}
            labeled). First-pass boxes stay hidden until submission.
          </p>
          <button
            type="button"
            onClick={onSampleQA}
            disabled={labeledCount === 0}
            className="w-full flex items-center justify-center gap-1.5 py-2 px-3 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-40 rounded transition-colors whitespace-nowrap"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>
              {qaImages.length > 0 ? 'Resample 10% QA Set' : 'Select 10% QA Sample'}
            </span>
          </button>
        </div>

        {/* Sampled QA Frame List */}
        <div className="flex-1 overflow-y-auto divide-y divide-[#2C2C2C]">
          {qaImages.length === 0 ? (
            <div className="p-4 text-xs text-[#B5B5B5]">
              {labeledCount === 0
                ? 'Annotate at least one image first to enable 10% QA sampling.'
                : 'Click "Select 10% QA Sample" above to begin blind second-pass auditing.'}
            </div>
          ) : (
            qaImages.map((img) => {
              const isActive = img.id === activeQaImageId;
              const ev = img.qaCompleted ? evaluateImageQA(img) : null;
              return (
                <div
                  key={img.id}
                  onClick={() => handleSelectImage(img)}
                  className={`flex items-center gap-2.5 px-3 py-2.5 cursor-pointer transition-colors ${
                    isActive ? 'bg-[#2E2E2E]' : 'hover:bg-[#282828]'
                  }`}
                >
                  <div className="w-11 h-8 rounded bg-[#1A1A1A] border border-[#3A3A3A] overflow-hidden shrink-0">
                    {img.thumbnailDataUrl && (
                      <img
                        src={img.thumbnailDataUrl}
                        alt={img.filename}
                        referrerPolicy="no-referrer"
                        className="w-full h-full object-cover"
                      />
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="text-xs font-medium text-[#FFFFFF] truncate">{img.filename}</p>
                    <div className="flex items-center gap-1.5 text-[11px] font-mono tabular-nums mt-0.5">
                      {ev ? (
                        <>
                          <span
                            className={
                              ev.meanIoU >= QA_IOU_THRESHOLD ? 'text-[#22C55E]' : 'text-[#F59A1B]'
                            }
                          >
                            IoU {ev.meanIoU.toFixed(2)}
                          </span>
                          <span className="text-[#4A4A4A]">·</span>
                          <span
                            className={ev.flaggedCount > 0 ? 'text-[#F43F5E]' : 'text-[#888888]'}
                          >
                            {ev.flaggedCount} flags
                          </span>
                        </>
                      ) : (
                        <span className="text-[#B5B5B5]">
                          Pass 2 ({img.qaPass2Boxes.length} boxes)
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Overall QA Metrics Footer */}
        <div className="p-3.5 border-t border-[#333333] bg-[#1C1C1C] space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#B5B5B5]">Dataset Avg IoU</span>
            <span className="font-mono font-semibold tabular-nums text-[#FFFFFF]">
              {qaReport.averageIoU !== null ? qaReport.averageIoU.toFixed(3) : '—'}
            </span>
          </div>
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#B5B5B5]">Flagged (&lt; 0.80)</span>
            <span
              className={`font-mono font-semibold tabular-nums ${
                qaReport.totalFlagged > 0 ? 'text-[#F43F5E]' : 'text-[#22C55E]'
              }`}
            >
              {qaReport.totalFlagged}
            </span>
          </div>
        </div>
      </aside>

      {/* MAIN QA WORKSPACE */}
      {!activeImage ? (
        <main className="flex-1 flex items-center justify-center bg-[#1A1A1A] p-8">
          <div className="max-w-md w-full bg-[#222222] border border-[#333333] rounded-md p-7 text-center">
            <ShieldCheck className="w-8 h-8 text-[#EE6F0C] mx-auto mb-3" />
            <h2 className="text-base font-semibold text-[#FFFFFF]">
              Double-Blind QA Audit Mode
            </h2>
            <p className="text-xs text-[#B5B5B5] mt-1.5 leading-relaxed">
              Sample 10% of your labeled frames, re-annotate them without viewing first-pass boxes,
              and evaluate greedy per-class IoU to catch geometry or classification drift below 0.80.
            </p>
            <button
              type="button"
              onClick={onSampleQA}
              disabled={labeledCount === 0}
              className="mt-5 px-4 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-40 rounded transition-colors"
            >
              {labeledCount === 0
                ? 'Label At Least 1 Image First'
                : `Start QA Sample (${targetSampleCount} ${targetSampleCount === 1 ? 'Frame' : 'Frames'})`}
            </button>
          </div>
        </main>
      ) : viewMode === 'blind' ? (
        /* BLIND SECOND-PASS RE-LABELING STAGE */
        <main className="flex-1 flex flex-col min-w-0 min-h-0 bg-[#1A1A1A]">
          {/* Slim orange gradient indicator strip for active blind audit */}
          <div className="h-1 bg-gradient-to-r from-[#F59A1B] to-[#FF6F00] shrink-0" />

          <div className="h-12 px-4 bg-[#222222] border-b border-[#333333] flex items-center justify-between gap-3 shrink-0">
            <div className="flex items-center gap-2.5 min-w-0 text-xs">
              <EyeOff className="w-4 h-4 text-[#F59A1B] shrink-0" />
              <span className="font-semibold text-[#FFFFFF] truncate">{activeImage.filename}</span>
              <span className="text-[#4A4A4A]">·</span>
              <span className="text-[#F59A1B] whitespace-nowrap">
                Blind Pass 2 (Pass 1 Hidden)
              </span>
              <span className="text-[#4A4A4A]">·</span>
              <span className="font-mono tabular-nums text-[#B5B5B5] whitespace-nowrap">
                {activeImage.qaPass2Boxes.length} boxes drawn
              </span>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              {selectedPass2Id && (
                <button
                  type="button"
                  onClick={() => {
                    const updated = activeImage.qaPass2Boxes.filter(
                      (b) => b.id !== selectedPass2Id
                    );
                    setSelectedPass2Id(null);
                    onUpdateQAPass2(activeImage.id, updated, false);
                  }}
                  className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs text-[#FDA4AF] bg-[#3B1212] hover:bg-[#5B1A1A] border border-[#7F1D1D] rounded transition-colors whitespace-nowrap"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Delete Selected</span>
                </button>
              )}
              {activeImage.qaCompleted && (
                <button
                  type="button"
                  onClick={() => setViewMode('audit')}
                  className="px-3 py-1.5 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
                >
                  View IoU Report
                </button>
              )}
              <button
                type="button"
                onClick={handleSubmitPass2}
                className="flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors whitespace-nowrap"
              >
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Submit Pass 2 &amp; Compute IoU</span>
              </button>
            </div>
          </div>

          <div className="flex-1 min-h-0 flex">
            <AnnotationCanvas
              imageBlob={activeImage.blob}
              imageWidth={activeImage.width}
              imageHeight={activeImage.height}
              boxes={blindCanvasBoxes}
              selectedBoxId={selectedPass2Id}
              activeClassId={activeClassId}
              onSelectBox={setSelectedPass2Id}
              onCreateBox={handleCreatePass2Box}
              onUpdateBox={handleUpdatePass2Rect}
            />
          </div>

          {/* Class Palette Bar */}
          <div className="px-3 py-2 bg-[#222222] border-t border-[#333333] flex items-center gap-1.5 overflow-x-auto shrink-0">
            {ADAS_CLASSES.map((cls) => {
              const isActive = cls.id === activeClassId;
              return (
                <button
                  key={cls.id}
                  type="button"
                  onClick={() => {
                    setActiveClassId(cls.id);
                    if (selectedPass2Id) {
                      const updated = activeImage.qaPass2Boxes.map((b) =>
                        b.id === selectedPass2Id ? { ...b, classId: cls.id } : b
                      );
                      onUpdateQAPass2(activeImage.id, updated, false);
                    }
                  }}
                  className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded text-xs transition-colors whitespace-nowrap shrink-0 border ${
                    isActive
                      ? 'bg-[#2E2E2E] border-[#EE6F0C] text-[#FFFFFF] font-semibold'
                      : 'bg-[#1A1A1A] border-[#333333] text-[#B5B5B5] hover:text-[#FFFFFF] hover:border-[#4A4A4A]'
                  }`}
                >
                  <span
                    className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                    style={{ backgroundColor: cls.color }}
                  />
                  <span className="font-mono text-[10px] text-[#888888]">{cls.shortcut}</span>
                  <span>{cls.label}</span>
                </button>
              );
            })}
          </div>
        </main>
      ) : (
        /* AUDIT & IoU COMPARISON REPORT VIEW */
        <main className="flex-1 flex flex-col min-w-0 min-h-0 bg-[#1A1A1A] overflow-y-auto">
          {/* Top Audit Bar */}
          <div className="h-12 px-4 bg-[#222222] border-b border-[#333333] flex items-center justify-between gap-3 shrink-0">
            <div className="flex items-center gap-2.5 text-xs min-w-0">
              <Layers className="w-4 h-4 text-[#EE6F0C] shrink-0" />
              <span className="font-semibold text-[#FFFFFF] truncate">{activeImage.filename}</span>
              <span className="text-[#4A4A4A]">·</span>
              <span className="font-mono tabular-nums text-[#E6E6E6]">
                Frame Mean IoU: {activeEval ? activeEval.meanIoU.toFixed(3) : '—'}
              </span>
              <span className="text-[#4A4A4A]">·</span>
              <span className="text-[#B5B5B5]">Solid = Pass 1 / Dashed = Pass 2</span>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setViewMode('blind')}
                className="px-3 py-1.5 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
              >
                Re-edit Pass 2
              </button>
              <button
                type="button"
                onClick={() => onOpenInAnnotate(activeImage.id)}
                className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors whitespace-nowrap"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>Open in Annotate</span>
              </button>
            </div>
          </div>

          {/* Upper Split: Comparison Canvas + Flagged Boxes List */}
          <div className="grid grid-cols-1 lg:grid-cols-12 border-b border-[#333333] min-h-[380px]">
            <div className="lg:col-span-7 xl:col-span-8 h-[400px] lg:h-[440px] border-b lg:border-b-0 lg:border-r border-[#333333] flex">
              <AnnotationCanvas
                imageBlob={activeImage.blob}
                imageWidth={activeImage.width}
                imageHeight={activeImage.height}
                boxes={auditPass1Boxes}
                overlayBoxes={auditPass2Overlay}
                selectedBoxId={null}
                activeClassId={activeClassId}
                readOnly
              />
            </div>

            {/* Flagged Boxes < 0.80 IoU */}
            <div className="lg:col-span-5 xl:col-span-4 bg-[#222222] flex flex-col max-h-[440px]">
              <div className="px-4 py-3 border-b border-[#333333] flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-[#F59A1B]" />
                  <h3 className="text-xs font-semibold text-[#FFFFFF]">
                    Flagged Discrepancies (&lt; 0.80 IoU)
                  </h3>
                </div>
                <span className="text-xs font-mono tabular-nums text-[#B5B5B5]">
                  {activeEval?.flaggedCount ?? 0}
                </span>
              </div>

              <div className="flex-1 overflow-y-auto divide-y divide-[#2C2C2C]">
                {!activeEval || activeEval.flaggedCount === 0 ? (
                  <div className="p-5 text-xs text-[#22C55E]">
                    All boxes on this frame meet or exceed the 0.80 IoU consistency threshold.
                  </div>
                ) : (
                  activeEval.items
                    .filter((it) => it.flagged)
                    .map((item) => {
                      const cls = CLASS_BY_ID[item.classId];
                      const isSel = item.id === selectedFlagId;
                      return (
                        <div
                          key={item.id}
                          onClick={() => setSelectedFlagId(isSel ? null : item.id)}
                          className={`p-3.5 cursor-pointer transition-colors ${
                            isSel ? 'bg-[#2E2E2E]' : 'hover:bg-[#282828]'
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span
                                className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                                style={{ backgroundColor: cls.color }}
                              />
                              <span className="text-xs font-medium text-[#FFFFFF]">
                                {cls.label}
                              </span>
                            </div>
                            <span className="text-xs font-mono tabular-nums text-[#F43F5E]">
                              IoU {item.iou.toFixed(2)}
                            </span>
                          </div>

                          <p className="text-[11px] text-[#B5B5B5] mt-1">
                            {item.type === 'match'
                              ? 'Geometry mismatch between Pass 1 and Pass 2.'
                              : item.type === 'missed_in_pass2'
                                ? 'Present in Pass 1 but missed during blind Pass 2.'
                                : 'Detected in Pass 2 but missing from Pass 1.'}
                          </p>

                          <div className="flex items-center gap-1.5 mt-2.5">
                            {item.pass2Box && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onAdoptPass2Box(activeImage.id, item);
                                }}
                                className="px-2.5 py-1 text-[11px] font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors"
                              >
                                Adopt Pass 2
                              </button>
                            )}
                            {item.pass1Box && item.type === 'missed_in_pass2' && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onDeletePass1Box(activeImage.id, item.pass1Box!.id);
                                }}
                                className="px-2.5 py-1 text-[11px] font-medium text-[#FDA4AF] bg-[#3B1212] hover:bg-[#5B1A1A] border border-[#7F1D1D] rounded transition-colors"
                              >
                                Remove Pass 1
                              </button>
                            )}
                            {item.pass1Box && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onOpenInAnnotate(activeImage.id, item.pass1Box!.id);
                                }}
                                className="px-2.5 py-1 text-[11px] font-medium text-[#E6E6E6] bg-transparent hover:bg-[#333333] border border-[#4A4A4A] rounded transition-colors"
                              >
                                Fix in Canvas
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })
                )}
              </div>
            </div>
          </div>

          {/* Lower Section: Dataset-Wide Per-Class IoU Table */}
          <div className="p-6 max-w-6xl w-full">
            <div className="flex items-baseline justify-between mb-3">
              <div>
                <h3 className="text-sm font-semibold text-[#FFFFFF]">
                  Per-Class IoU Breakdown (All Completed QA Frames)
                </h3>
                <p className="text-xs text-[#B5B5B5] mt-0.5">
                  Greedy 1-to-1 matching per class · Threshold 0.80 IoU · Average IoU:{' '}
                  <span className="font-mono text-[#FFFFFF]">
                    {qaReport.averageIoU !== null ? qaReport.averageIoU.toFixed(3) : '—'}
                  </span>
                </p>
              </div>
              <span className="text-xs font-mono tabular-nums text-[#B5B5B5]">
                {qaReport.completedImages} completed / {qaReport.selectedImages} sampled
              </span>
            </div>

            <div className="bg-[#222222] border border-[#333333] rounded-md overflow-hidden">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-[#333333] bg-[#1C1C1C] text-[#B5B5B5]">
                    <th className="py-2.5 px-4 font-medium">Class</th>
                    <th className="py-2.5 px-4 font-medium text-right">Pass 1</th>
                    <th className="py-2.5 px-4 font-medium text-right">Pass 2</th>
                    <th className="py-2.5 px-4 font-medium text-right">Matched</th>
                    <th className="py-2.5 px-4 font-medium text-right">Flagged (&lt; 0.8)</th>
                    <th className="py-2.5 px-4 font-medium text-right">Mean IoU</th>
                    <th className="py-2.5 px-4 font-medium text-right">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#2C2C2C]">
                  {qaReport.perClass.map((row) => {
                    const cls = CLASS_BY_ID[row.classId];
                    const hasData = row.meanIoU !== null;
                    const passing = hasData && (row.meanIoU as number) >= QA_IOU_THRESHOLD;
                    return (
                      <tr key={row.classId} className="hover:bg-[#282828] transition-colors">
                        <td className="py-2.5 px-4">
                          <div className="flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                              style={{ backgroundColor: cls.color }}
                            />
                            <span className="text-[#E6E6E6] font-medium">{cls.label}</span>
                          </div>
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#E6E6E6]">
                          {row.pass1Count}
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#E6E6E6]">
                          {row.pass2Count}
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#E6E6E6]">
                          {row.matchedCount}
                        </td>
                        <td
                          className={`py-2.5 px-4 text-right font-mono tabular-nums ${
                            row.flaggedCount > 0 ? 'text-[#F43F5E]' : 'text-[#888888]'
                          }`}
                        >
                          {row.flaggedCount}
                        </td>
                        <td className="py-2.5 px-4 text-right font-mono font-semibold tabular-nums text-[#FFFFFF]">
                          {hasData ? (row.meanIoU as number).toFixed(3) : '—'}
                        </td>
                        <td className="py-2.5 px-4 text-right text-[11px]">
                          {!hasData ? (
                            <span className="text-[#888888]">No samples</span>
                          ) : passing ? (
                            <span className="text-[#22C55E]">Pass</span>
                          ) : (
                            <span className="text-[#F59A1B]">Review needed</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </main>
      )}
    </div>
  );
};
