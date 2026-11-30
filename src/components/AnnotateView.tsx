import React, { useMemo, useState } from 'react';
import {
  ADAClassId,
  ADAS_CLASSES,
  AiInferenceSettings,
  AiModelStatus,
  BatchJobStatus,
  CLASS_BY_ID,
  GuidelinesData,
  ImageStatus,
  RoadImageRecord,
  WeatherCondition,
  formatTimerMMSS,
} from '../types';
import { AnnotationCanvas, CanvasBox } from './AnnotationCanvas';
import {
  Check,
  CheckCheck,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Eye,
  EyeOff,
  FolderOpen,
  Images,
  Layers,
  MapPin,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
} from 'lucide-react';
import { SAMPLE_SCENES } from '../utils/imageUtils';

interface AnnotateViewProps {
  images: RoadImageRecord[];
  activeImageId: string | null;
  activeClassId: ADAClassId;
  selectedBoxId: string | null;
  guidelines: GuidelinesData;
  isPreAnnotating: boolean;
  preAnnotateLabel: string;
  isRefiningSam2: boolean;
  isLoadingSamples: boolean;
  apiError: string | null;
  aiNotice: string | null;
  modelStatus: AiModelStatus | null;
  aiSettings: AiInferenceSettings;
  activeBatchJob: BatchJobStatus | null;
  canUndo: boolean;
  onSelectImage: (id: string) => void;
  onSelectClass: (cls: ADAClassId) => void;
  onSelectBox: (id: string | null) => void;
  onCreateBox: (rect: { x: number; y: number; width: number; height: number; classId: ADAClassId }) => void;
  onUpdateBoxRect: (id: string, rect: { x: number; y: number; width: number; height: number }) => void;
  onChangeBoxClass: (id: string, classId: ADAClassId) => void;
  onAcceptBox: (id: string) => void;
  onAcceptAllAiBoxes: () => void;
  onDeleteBox: (id: string) => void;
  onMarkReviewed: () => void;
  onPreAnnotate: () => void;
  onRefineSelectedWithSam2: () => void;
  onUpdateAiSettings: (patch: Partial<AiInferenceSettings>) => void;
  onUpdateMetadata: (meta: { latitude?: string; longitude?: string; condition?: WeatherCondition }) => void;
  onDeleteImage: (id: string) => void;
  onTriggerUpload: () => void;
  onDropFiles: (files: FileList) => void;
  onLoadSamples: () => void;
  onOpenSampleLibrary: () => void;
  onUndo: () => void;
  onDismissError: () => void;
  onDismissNotice: () => void;
  onOpenGuidelines: () => void;
  onOpenAiPipeline: () => void;
}

const STATUS_LABELS: Record<ImageStatus, { text: string; tone: string }> = {
  unlabeled: { text: 'Unlabeled', tone: 'text-[#B5B5B5]' },
  'auto-labeled': { text: 'Auto-labeled', tone: 'text-[#F59A1B]' },
  reviewed: { text: 'Reviewed', tone: 'text-[#22C55E]' },
};

export const AnnotateView: React.FC<AnnotateViewProps> = ({
  images,
  activeImageId,
  activeClassId,
  selectedBoxId,
  guidelines,
  isPreAnnotating,
  preAnnotateLabel,
  isRefiningSam2,
  isLoadingSamples,
  apiError,
  aiNotice,
  modelStatus,
  aiSettings,
  activeBatchJob,
  canUndo,
  onSelectImage,
  onSelectClass,
  onSelectBox,
  onCreateBox,
  onUpdateBoxRect,
  onChangeBoxClass,
  onAcceptBox,
  onAcceptAllAiBoxes,
  onDeleteBox,
  onMarkReviewed,
  onPreAnnotate,
  onRefineSelectedWithSam2,
  onUpdateAiSettings,
  onUpdateMetadata,
  onDeleteImage,
  onTriggerUpload,
  onDropFiles,
  onLoadSamples,
  onOpenSampleLibrary,
  onUndo,
  onDismissError,
  onDismissNotice,
  onOpenGuidelines,
  onOpenAiPipeline,
}) => {
  const [statusFilter, setStatusFilter] = useState<'all' | ImageStatus>('all');
  const [showLabels, setShowLabels] = useState(true);
  const [isDraggingFiles, setIsDraggingFiles] = useState(false);

  const activeImage = useMemo(
    () => images.find((img) => img.id === activeImageId) ?? null,
    [images, activeImageId]
  );

  const activeIndex = useMemo(
    () => (activeImage ? images.findIndex((i) => i.id === activeImage.id) : -1),
    [images, activeImage]
  );

  const filteredImages = useMemo(() => {
    if (statusFilter === 'all') return images;
    return images.filter((img) => img.status === statusFilter);
  }, [images, statusFilter]);

  const canvasBoxes: CanvasBox[] = useMemo(() => {
    if (!activeImage) return [];
    return activeImage.boxes.map((b) => ({
      id: b.id,
      classId: b.classId,
      x: b.x,
      y: b.y,
      width: b.width,
      height: b.height,
      reviewStatus: b.reviewStatus,
      confidence: b.confidence,
      refinedBySam2: b.refinedBySam2,
      polygon: b.polygon,
    }));
  }, [activeImage]);

  const selectedBox = useMemo(
    () => activeImage?.boxes.find((b) => b.id === selectedBoxId) ?? null,
    [activeImage, selectedBoxId]
  );

  const pendingAiCount = useMemo(
    () => activeImage?.boxes.filter((b) => b.reviewStatus === 'ai').length ?? 0,
    [activeImage]
  );

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.types.includes('Files')) {
      setIsDraggingFiles(true);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDraggingFiles(false);
    if (e.dataTransfer.files?.length) {
      onDropFiles(e.dataTransfer.files);
    }
  };

  return (
    <div
      className="flex flex-col flex-1 min-h-0 overflow-hidden relative"
      onDragOver={handleDragOver}
      onDragLeave={() => setIsDraggingFiles(false)}
      onDrop={handleDrop}
    >
      {/* Contextual Orange Gradient Banner when workspace has no images yet */}
      {images.length === 0 && (
        <div className="px-5 py-2 bg-gradient-to-r from-[#F59A1B] to-[#FF6F00] text-[#1A1A1A] flex items-center justify-between gap-4 text-xs shrink-0">
          <p className="font-medium truncate">
            Indian ADAS Workstation Ready — Upload JPG/PNG frames or load built-in Bengaluru,
            Mumbai, and Jaipur dashcam scenes to run local RF-DETR Nano detection.
          </p>
          <button
            type="button"
            onClick={onLoadSamples}
            disabled={isLoadingSamples}
            className="px-3 py-1 text-xs font-semibold bg-[#1A1A1A] text-[#FFFFFF] hover:bg-[#2C2C2C] rounded transition-colors whitespace-nowrap shrink-0 disabled:opacity-60"
          >
            {isLoadingSamples ? 'Loading...' : 'Load Sample Scenes'}
          </button>
        </div>
      )}

      {/* Active Batch Job Progress Strip */}
      {activeBatchJob && (activeBatchJob.status === 'queued' || activeBatchJob.status === 'running') && (
        <div className="px-5 py-1.5 bg-[#222222] border-b border-[#333333] flex items-center justify-between gap-4 text-xs shrink-0">
          <div className="flex items-center gap-3 min-w-0 flex-1">
            <span className="text-[#F59A1B] font-medium whitespace-nowrap">
              Batch RF-DETR ({activeBatchJob.completed + activeBatchJob.failed}/{activeBatchJob.total})
            </span>
            <div className="h-1.5 flex-1 max-w-xs bg-[#1A1A1A] border border-[#333333] rounded-sm overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-[#F59A1B] to-[#FF6F00] transition-all duration-300"
                style={{ width: `${activeBatchJob.progressPct}%` }}
              />
            </div>
            <span className="font-mono text-[11px] text-[#B5B5B5] whitespace-nowrap">
              {activeBatchJob.progressPct.toFixed(0)}%
            </span>
          </div>
          <button
            type="button"
            onClick={onOpenAiPipeline}
            className="text-[11px] text-[#F59A1B] hover:underline whitespace-nowrap"
          >
            View Job Details
          </button>
        </div>
      )}

      <div className="flex flex-1 min-h-0 overflow-hidden relative">
        {/* Drag-and-drop overlay */}
        {isDraggingFiles && (
          <div className="absolute inset-0 z-40 bg-[#1A1A1A]/90 border-2 border-dashed border-[#EE6F0C] flex items-center justify-center pointer-events-none">
            <div className="text-center">
              <Upload className="w-8 h-8 text-[#EE6F0C] mx-auto mb-2" />
              <p className="text-base font-semibold text-[#FFFFFF]">Drop Road Images to Import</p>
              <p className="text-xs text-[#B5B5B5] mt-1">Supports JPG and PNG dashcam frames</p>
            </div>
          </div>
        )}

        {/* LEFT SIDEBAR: Image Queue + Compact Guidelines Quick-Ref */}
        <aside className="w-[248px] xl:w-[264px] shrink-0 bg-[#222222] border-r border-[#333333] flex flex-col min-h-0">
          {/* Queue Header & Filter */}
          <div className="px-3.5 pt-3.5 pb-2.5 border-b border-[#333333]">
            <div className="flex items-center justify-between mb-2.5 gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <h2 className="text-xs font-semibold text-[#FFFFFF] tracking-wide truncate">
                  Image Queue
                </h2>
                <span className="text-xs font-mono tabular-nums text-[#B5B5B5]">
                  {filteredImages.length}/{images.length}
                </span>
              </div>
              <button
                type="button"
                onClick={onOpenSampleLibrary}
                title="Browse 8 built-in Indian road sample scenes"
                className="flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium text-[#E6E6E6] hover:text-[#FFFFFF] bg-[#1A1A1A] hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap shrink-0"
              >
                <Images className="w-3 h-3 text-[#EE6F0C]" />
                <span>Samples</span>
              </button>
            </div>

            <div className="grid grid-cols-4 gap-1 bg-[#1A1A1A] p-0.5 rounded border border-[#333333]">
              {(
                [
                  { id: 'all', label: 'All' },
                  { id: 'unlabeled', label: 'New' },
                  { id: 'auto-labeled', label: 'Auto' },
                  { id: 'reviewed', label: 'Done' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setStatusFilter(tab.id)}
                  className={`py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                    statusFilter === tab.id
                      ? 'bg-[#333333] text-[#FFFFFF]'
                      : 'text-[#B5B5B5] hover:text-[#FFFFFF]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* Scrollable Image List */}
          <div className="flex-1 overflow-y-auto divide-y divide-[#2C2C2C]">
            {filteredImages.length === 0 ? (
              <div className="p-4 text-center">
                <p className="text-xs text-[#B5B5B5] mb-3">
                  {images.length === 0
                    ? 'No road frames imported yet.'
                    : 'No frames match this status filter.'}
                </p>
                {images.length === 0 && (
                  <button
                    type="button"
                    onClick={onLoadSamples}
                    disabled={isLoadingSamples}
                    className="w-full py-2 px-3 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors disabled:opacity-50"
                  >
                    {isLoadingSamples ? 'Loading Samples...' : 'Load Sample Scenes'}
                  </button>
                )}
              </div>
            ) : (
              filteredImages.map((img) => {
                const isActive = img.id === activeImageId;
                const statusInfo = STATUS_LABELS[img.status];
                return (
                  <div
                    key={img.id}
                    onClick={() => onSelectImage(img.id)}
                    className={`group flex items-center gap-2.5 px-3 py-2.5 cursor-pointer transition-colors ${
                      isActive ? 'bg-[#2E2E2E]' : 'hover:bg-[#282828]'
                    }`}
                  >
                    <div className="w-12 h-9 rounded bg-[#1A1A1A] border border-[#3A3A3A] overflow-hidden shrink-0">
                      {img.thumbnailDataUrl ? (
                        <img
                          src={img.thumbnailDataUrl}
                          alt={img.filename}
                          referrerPolicy="no-referrer"
                          className="w-full h-full object-cover"
                        />
                      ) : (
                        <div className="w-full h-full flex items-center justify-center text-[10px] text-[#888888]">
                          IMG
                        </div>
                      )}
                    </div>
                    <div className="min-w-0 flex-1">
                      <p
                        className={`text-xs font-medium truncate ${
                          isActive ? 'text-[#FFFFFF]' : 'text-[#E6E6E6]'
                        }`}
                        title={img.filename}
                      >
                        {img.filename}
                      </p>
                      <div className="flex items-center gap-1.5 text-[11px] mt-0.5">
                        <span className={statusInfo.tone}>{statusInfo.text}</span>
                        <span className="text-[#4A4A4A]" aria-hidden="true">
                          ·
                        </span>
                        <span className="font-mono tabular-nums text-[#888888]">
                          {img.boxes.length} {img.boxes.length === 1 ? 'box' : 'boxes'}
                        </span>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteImage(img.id);
                      }}
                      title="Remove frame"
                      className="opacity-0 group-hover:opacity-100 p-1 text-[#888888] hover:text-[#F43F5E] transition-opacity"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })
            )}
          </div>

          {/* Compact Guideline Summary pinned at bottom of sidebar */}
          <div className="border-t border-[#333333] bg-[#1C1C1C] p-3.5">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs font-semibold text-[#FFFFFF]">Labeling Rules</span>
              <button
                type="button"
                onClick={onOpenGuidelines}
                className="text-[11px] text-[#F59A1B] hover:underline whitespace-nowrap"
              >
                Edit rules
              </button>
            </div>
            <p className="text-[11px] leading-relaxed text-[#B5B5B5] whitespace-pre-line max-h-28 overflow-y-auto">
              {guidelines.sidebarSummary}
            </p>
          </div>
        </aside>

        {/* CENTER STAGE: Compact Action Toolbar + Canvas + Class Palette Bar */}
        <main className="flex-1 flex flex-col min-w-0 min-h-0 bg-[#1A1A1A]">
          {/* Top Workspace Control Bar */}
          <div className="h-12 px-4 bg-[#222222] border-b border-[#333333] flex items-center justify-between gap-3 shrink-0">
            {/* Frame navigation & filename */}
            <div className="flex items-center gap-2 min-w-0">
              <div className="flex items-center border border-[#4A4A4A] rounded bg-[#1A1A1A] shrink-0">
                <button
                  type="button"
                  disabled={activeIndex <= 0}
                  onClick={() => activeIndex > 0 && onSelectImage(images[activeIndex - 1].id)}
                  title="Previous image (Left Arrow)"
                  className="p-1.5 text-[#B5B5B5] hover:text-[#FFFFFF] disabled:opacity-30 transition-colors"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="px-2 text-xs font-mono tabular-nums text-[#E6E6E6] border-x border-[#3A3A3A]">
                  {activeImage ? `${activeIndex + 1} / ${images.length}` : '0 / 0'}
                </span>
                <button
                  type="button"
                  disabled={activeIndex < 0 || activeIndex >= images.length - 1}
                  onClick={() =>
                    activeIndex >= 0 &&
                    activeIndex < images.length - 1 &&
                    onSelectImage(images[activeIndex + 1].id)
                  }
                  title="Next image (Right Arrow)"
                  className="p-1.5 text-[#B5B5B5] hover:text-[#FFFFFF] disabled:opacity-30 transition-colors"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>

              {activeImage && (
                <div className="min-w-0 flex items-center gap-2 text-xs">
                  <span className="font-medium text-[#FFFFFF] truncate max-w-[170px] xl:max-w-[240px]">
                    {activeImage.filename}
                  </span>
                  <span className="text-[#4A4A4A]" aria-hidden="true">
                    ·
                  </span>
                  <span className={`whitespace-nowrap ${STATUS_LABELS[activeImage.status].tone}`}>
                    {STATUS_LABELS[activeImage.status].text}
                  </span>
                  <span className="text-[#4A4A4A] hidden lg:inline" aria-hidden="true">
                    ·
                  </span>
                  <span className="font-mono tabular-nums text-[#B5B5B5] hidden lg:inline whitespace-nowrap">
                    {formatTimerMMSS(activeImage.timeSpentSec)}
                  </span>
                </div>
              )}
            </div>

            {/* Primary Annotation & Local AI Actions */}
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={onUndo}
                disabled={!canUndo}
                title="Undo last box edit (Ctrl+Z)"
                className="p-1.5 text-[#B5B5B5] hover:text-[#FFFFFF] disabled:opacity-30 border border-[#4A4A4A] rounded bg-[#1A1A1A] transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setShowLabels((v) => !v)}
                title={showLabels ? 'Hide box labels & confidence' : 'Show box labels & confidence'}
                className="p-1.5 text-[#B5B5B5] hover:text-[#FFFFFF] border border-[#4A4A4A] rounded bg-[#1A1A1A] transition-colors"
              >
                {showLabels ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
              </button>

              {/* Inline Confidence Threshold Selector */}
              <select
                value={aiSettings.confidenceThreshold}
                onChange={(e) =>
                  onUpdateAiSettings({ confidenceThreshold: parseFloat(e.target.value) })
                }
                title="RF-DETR Nano minimum detection confidence"
                className="bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2 py-1 text-[11px] font-mono text-[#E6E6E6] focus:outline-none focus:border-[#EE6F0C] hidden xl:block"
              >
                {[0.2, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75].map((v) => (
                  <option key={v} value={v}>
                    Conf {Math.round(v * 100)}%
                  </option>
                ))}
              </select>

              {activeImage && pendingAiCount > 0 && (
                <button
                  type="button"
                  onClick={onAcceptAllAiBoxes}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#22C55E] bg-[#22C55E]/10 hover:bg-[#22C55E]/20 border border-[#22C55E]/40 rounded transition-colors whitespace-nowrap shrink-0"
                >
                  <CheckCheck className="w-3.5 h-3.5" />
                  <span>Accept AI ({pendingAiCount})</span>
                </button>
              )}

              {activeImage && activeImage.status !== 'reviewed' && activeImage.boxes.length > 0 && (
                <button
                  type="button"
                  onClick={onMarkReviewed}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap shrink-0"
                >
                  <Check className="w-3.5 h-3.5 text-[#22C55E]" />
                  <span>Mark Reviewed</span>
                </button>
              )}

              <button
                type="button"
                onClick={onPreAnnotate}
                disabled={!activeImage || isPreAnnotating || isRefiningSam2}
                title={
                  modelStatus?.backendOnline
                    ? `Run local ${modelStatus.detectorModel} (${modelStatus.activeRuntime})`
                    : 'Run local RF-DETR Nano detection (requires FastAPI backend)'
                }
                className="flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-40 rounded transition-colors whitespace-nowrap shrink-0"
              >
                <Cpu className="w-3.5 h-3.5" />
                <span>{isPreAnnotating ? 'Detecting...' : 'Detect (RF-DETR)'}</span>
              </button>
            </div>
          </div>

          {/* Inline Error Notification */}
          {apiError && (
            <div className="px-4 py-2 bg-[#3B1212] border-b border-[#7F1D1D] flex items-center justify-between gap-4 text-xs text-[#FECACA]">
              <span className="truncate">{apiError}</span>
              <div className="flex items-center gap-3 shrink-0">
                <button
                  type="button"
                  onClick={onOpenAiPipeline}
                  className="text-[#F59A1B] hover:underline whitespace-nowrap"
                >
                  AI Pipeline Setup
                </button>
                <button
                  type="button"
                  onClick={onDismissError}
                  className="text-[#FCA5A5] hover:text-white underline whitespace-nowrap"
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}

          {/* Subtle Informational Notice (e.g. Cache Hit / Inference Time / COCO 7/10 reminder) */}
          {aiNotice && !apiError && (
            <div className="px-4 py-1.5 bg-[#242424] border-b border-[#333333] flex items-center justify-between gap-4 text-[11px] text-[#E6E6E6]">
              <span className="truncate">{aiNotice}</span>
              <button
                type="button"
                onClick={onDismissNotice}
                className="text-[#B5B5B5] hover:text-white whitespace-nowrap shrink-0"
              >
                Close
              </button>
            </div>
          )}

          {/* HTML5 Canvas Viewport (gets maximum space) */}
          <div className="flex-1 min-h-0 flex">
            <AnnotationCanvas
              imageBlob={activeImage?.blob ?? null}
              imageWidth={activeImage?.width ?? 0}
              imageHeight={activeImage?.height ?? 0}
              boxes={canvasBoxes}
              selectedBoxId={selectedBoxId}
              activeClassId={activeClassId}
              isPreAnnotating={isPreAnnotating || isRefiningSam2}
              preAnnotateLabel={preAnnotateLabel}
              showLabels={showLabels}
              onSelectBox={onSelectBox}
              onCreateBox={onCreateBox}
              onUpdateBox={onUpdateBoxRect}
              emptyState={
                <div className="max-w-xl w-full bg-[#222222] border border-[#333333] rounded-md p-6 text-center">
                  <FolderOpen className="w-7 h-7 text-[#EE6F0C] mx-auto mb-2.5" />
                  <h2 className="text-base font-semibold text-[#FFFFFF]">
                    Import Indian Road Scenes
                  </h2>
                  <p className="text-xs text-[#B5B5B5] mt-1.5 leading-relaxed">
                    Upload JPG or PNG dashcam frames to start labeling and local RF-DETR Nano
                    detection, or pick from 8 built-in daytime, monsoon, and nighttime scenes.
                  </p>

                  {/* Visual preview strip of sample scenes */}
                  <div className="grid grid-cols-3 gap-2.5 mt-4">
                    {SAMPLE_SCENES.slice(0, 3).map((scene) => (
                      <button
                        key={scene.id}
                        type="button"
                        onClick={onOpenSampleLibrary}
                        className="group text-left bg-[#1A1A1A] border border-[#333333] hover:border-[#EE6F0C] rounded overflow-hidden transition-colors"
                      >
                        <div className="aspect-video overflow-hidden">
                          <img
                            src={scene.url}
                            alt={scene.title}
                            referrerPolicy="no-referrer"
                            className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-200"
                          />
                        </div>
                        <div className="px-2 py-1.5">
                          <p className="text-[11px] font-medium text-[#FFFFFF] truncate">
                            {scene.city}
                          </p>
                          <p className="text-[10px] text-[#B5B5B5] capitalize">{scene.condition}</p>
                        </div>
                      </button>
                    ))}
                  </div>

                  <div className="flex items-center justify-center gap-2.5 mt-5">
                    <button
                      type="button"
                      onClick={onTriggerUpload}
                      className="px-4 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors whitespace-nowrap"
                    >
                      Upload Images
                    </button>
                    <button
                      type="button"
                      onClick={onOpenSampleLibrary}
                      disabled={isLoadingSamples}
                      className="px-4 py-2 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap disabled:opacity-50"
                    >
                      Browse Sample Library (8)
                    </button>
                  </div>
                </div>
              }
            />
          </div>

          {/* Bottom Compact 10-Class Palette Strip (Shortcuts 1-9, 0) */}
          <div className="px-3 py-2 bg-[#222222] border-t border-[#333333] flex items-center gap-1.5 overflow-x-auto shrink-0">
            {ADAS_CLASSES.map((cls) => {
              const isActive = cls.id === activeClassId;
              return (
                <button
                  key={cls.id}
                  type="button"
                  onClick={() => {
                    onSelectClass(cls.id);
                    if (selectedBoxId) {
                      onChangeBoxClass(selectedBoxId, cls.id);
                    }
                  }}
                  title={`Shortcut [${cls.shortcut}]: ${cls.label}`}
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

        {/* RIGHT INSPECTOR SIDEBAR: Selected Box, All Frame Boxes, Frame Metadata */}
        <aside className="w-[272px] xl:w-[288px] shrink-0 bg-[#222222] border-l border-[#333333] flex flex-col min-h-0">
          {!activeImage ? (
            <div className="p-4 text-xs text-[#B5B5B5]">
              Select or upload a road image to inspect bounding boxes and frame metadata.
            </div>
          ) : (
            <>
              {/* Selected Box Inspector */}
              <div className="p-3.5 border-b border-[#333333]">
                <div className="flex items-center justify-between mb-2">
                  <h2 className="text-xs font-semibold text-[#FFFFFF]">Selected Box</h2>
                  {selectedBox && (
                    <span className="text-[11px] font-mono text-[#B5B5B5]">
                      {selectedBox.reviewStatus === 'ai'
                        ? 'AI'
                        : selectedBox.reviewStatus === 'human-reviewed'
                          ? 'Human-reviewed'
                          : 'Human'}
                    </span>
                  )}
                </div>

                {selectedBox ? (
                  <div className="space-y-2.5">
                    <div>
                      <label className="block text-[11px] text-[#B5B5B5] mb-1">Object Class</label>
                      <select
                        value={selectedBox.classId}
                        onChange={(e) => onChangeBoxClass(selectedBox.id, e.target.value as ADAClassId)}
                        className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2.5 py-1.5 text-xs text-[#FFFFFF] focus:outline-none focus:border-[#EE6F0C]"
                      >
                        {ADAS_CLASSES.map((c) => (
                          <option key={c.id} value={c.id}>
                            [{c.shortcut}] {c.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono tabular-nums text-[#B5B5B5] bg-[#1A1A1A] border border-[#333333] rounded px-2.5 py-1.5">
                      <span>x: {selectedBox.x.toFixed(3)}</span>
                      <span>y: {selectedBox.y.toFixed(3)}</span>
                      <span>w: {selectedBox.width.toFixed(3)}</span>
                      <span>h: {selectedBox.height.toFixed(3)}</span>
                      {typeof selectedBox.confidence === 'number' && (
                        <span className="col-span-2 text-[#F59A1B] border-t border-[#2C2C2C] pt-1 mt-0.5">
                          Conf: {(selectedBox.confidence * 100).toFixed(1)}%
                          {selectedBox.rawLabel ? ` (${selectedBox.rawLabel})` : ''}
                        </span>
                      )}
                      {selectedBox.refinedBySam2 && typeof selectedBox.maskScore === 'number' && (
                        <span className="col-span-2 text-[#38BDF8]">
                          SAM 2 Mask IoU: {(selectedBox.maskScore * 100).toFixed(1)}%
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5">
                      {selectedBox.reviewStatus === 'ai' && (
                        <button
                          type="button"
                          onClick={() => onAcceptBox(selectedBox.id)}
                          className="flex-1 flex items-center justify-center gap-1.5 py-1.5 px-2.5 text-xs font-semibold text-[#1A1A1A] bg-[#22C55E] hover:bg-[#4ADE80] rounded transition-colors"
                        >
                          <Check className="w-3.5 h-3.5" />
                          <span>Accept</span>
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={onRefineSelectedWithSam2}
                        disabled={isRefiningSam2 || !modelStatus?.backendOnline || !modelStatus?.sam2Installed}
                        title={
                          modelStatus?.sam2Installed
                            ? 'Tighten selected box using local SAM 2.1 Hiera Tiny mask'
                            : 'Optional: install facebookresearch/sam2 in backend/.venv to enable'
                        }
                        className="flex items-center justify-center gap-1.5 py-1.5 px-2.5 text-xs font-medium text-[#E6E6E6] bg-[#1A1A1A] hover:bg-[#2C2C2C] border border-[#4A4A4A] disabled:opacity-40 rounded transition-colors whitespace-nowrap"
                      >
                        <Layers className="w-3.5 h-3.5 text-[#38BDF8]" />
                        <span>SAM 2</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteBox(selectedBox.id)}
                        className="flex items-center justify-center gap-1 py-1.5 px-2.5 text-xs font-medium text-[#FDA4AF] bg-[#3B1212] hover:bg-[#5B1A1A] border border-[#7F1D1D] rounded transition-colors"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ) : (
                  <p className="text-xs text-[#B5B5B5]">
                    Click a box on canvas to edit, or drag to draw a new{' '}
                    <span className="text-[#FFFFFF]">{CLASS_BY_ID[activeClassId].label}</span> box.
                  </p>
                )}
              </div>

              {/* Annotations List for Active Image */}
              <div className="flex-1 min-h-0 flex flex-col border-b border-[#333333]">
                <div className="px-3.5 py-2.5 flex items-center justify-between border-b border-[#2C2C2C]">
                  <h2 className="text-xs font-semibold text-[#FFFFFF]">Frame Annotations</h2>
                  <span className="text-xs font-mono tabular-nums text-[#B5B5B5]">
                    {activeImage.boxes.length}
                  </span>
                </div>
                <div className="flex-1 overflow-y-auto divide-y divide-[#2C2C2C]">
                  {activeImage.boxes.length === 0 ? (
                    <div className="p-4 text-xs text-[#B5B5B5]">
                      No annotations yet. Drag on canvas or click Detect (RF-DETR).
                    </div>
                  ) : (
                    activeImage.boxes.map((box, idx) => {
                      const cls = CLASS_BY_ID[box.classId];
                      const isSel = box.id === selectedBoxId;
                      const provenanceLabel =
                        box.reviewStatus === 'ai'
                          ? 'AI'
                          : box.reviewStatus === 'human-reviewed'
                            ? 'Human-reviewed'
                            : 'Human';
                      return (
                        <div
                          key={box.id}
                          onClick={() => onSelectBox(box.id)}
                          className={`flex items-center justify-between gap-2 px-3.5 py-2 cursor-pointer transition-colors ${
                            isSel ? 'bg-[#2E2E2E]' : 'hover:bg-[#282828]'
                          }`}
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <span
                              className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                              style={{ backgroundColor: cls.color }}
                            />
                            <div className="min-w-0">
                              <p className="text-xs text-[#E6E6E6] truncate">
                                {idx + 1}. {cls.label}
                              </p>
                              <div className="flex items-center gap-1.5 text-[10px] font-mono tabular-nums">
                                <span
                                  className={
                                    box.reviewStatus === 'ai'
                                      ? 'text-[#F59A1B]'
                                      : box.reviewStatus === 'human-reviewed'
                                        ? 'text-[#22C55E]'
                                        : 'text-[#888888]'
                                  }
                                >
                                  {provenanceLabel}
                                </span>
                                {typeof box.confidence === 'number' && (
                                  <span className="text-[#B5B5B5]">
                                    · {Math.round(box.confidence * 100)}%
                                  </span>
                                )}
                                {box.refinedBySam2 && (
                                  <span className="text-[#38BDF8]">· SAM2</span>
                                )}
                              </div>
                            </div>
                          </div>

                          <div className="flex items-center gap-1 shrink-0">
                            {box.reviewStatus === 'ai' && (
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onAcceptBox(box.id);
                                }}
                                title="Accept AI box"
                                className="p-1 text-[#22C55E] hover:bg-[#22C55E]/15 rounded transition-colors"
                              >
                                <Check className="w-3.5 h-3.5" />
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onDeleteBox(box.id);
                              }}
                              title="Delete box"
                              className="p-1 text-[#888888] hover:text-[#F43F5E] rounded transition-colors"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </div>
                      );
                    })
                  )}
                </div>
              </div>

              {/* Frame Metadata Panel (Lat / Lon / Weather & Time-of-Day + Inference Telemetry) */}
              <div className="p-3.5 bg-[#1C1C1C] space-y-2.5">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold text-[#FFFFFF] flex items-center gap-1.5">
                    <MapPin className="w-3.5 h-3.5 text-[#B5B5B5]" />
                    <span>Scene Metadata</span>
                  </h2>
                  <span className="text-[11px] font-mono tabular-nums text-[#B5B5B5]">
                    {activeImage.usedGemini ? 'AI-assisted' : 'Manual'}
                  </span>
                </div>

                {activeImage.aiModelName && (
                  <div className="text-[10px] font-mono text-[#B5B5B5] bg-[#1A1A1A] border border-[#2E2E2E] rounded px-2 py-1 flex items-center justify-between gap-2">
                    <span className="truncate flex items-center gap-1">
                      <Sparkles className="w-3 h-3 text-[#EE6F0C] shrink-0" />
                      {activeImage.aiModelName}
                    </span>
                    <span className="shrink-0 text-[#F59A1B]">
                      {activeImage.aiCached
                        ? 'Cached'
                        : activeImage.aiInferenceMs
                          ? `${activeImage.aiInferenceMs.toFixed(0)}ms`
                          : ''}
                    </span>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[11px] text-[#B5B5B5] mb-1">Latitude</label>
                    <input
                      type="text"
                      inputMode="decimal"
                      placeholder="12.9716"
                      value={activeImage.metadata.latitude}
                      onChange={(e) => onUpdateMetadata({ latitude: e.target.value })}
                      className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2 py-1 text-xs font-mono tabular-nums text-[#FFFFFF] placeholder-[#777777] focus:outline-none focus:border-[#EE6F0C]"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-[#B5B5B5] mb-1">Longitude</label>
                    <input
                      type="text"
                      inputMode="decimal"
                      placeholder="77.5946"
                      value={activeImage.metadata.longitude}
                      onChange={(e) => onUpdateMetadata({ longitude: e.target.value })}
                      className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2 py-1 text-xs font-mono tabular-nums text-[#FFFFFF] placeholder-[#777777] focus:outline-none focus:border-[#EE6F0C]"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-[11px] text-[#B5B5B5] mb-1">
                    Weather / Time of Day
                  </label>
                  <div className="grid grid-cols-3 gap-1 bg-[#1A1A1A] p-0.5 rounded border border-[#4A4A4A]">
                    {(['day', 'night', 'rain'] as const).map((cond) => (
                      <button
                        key={cond}
                        type="button"
                        onClick={() => onUpdateMetadata({ condition: cond })}
                        className={`py-1 text-xs capitalize rounded transition-colors ${
                          activeImage.metadata.condition === cond
                            ? 'bg-[#EE6F0C] text-[#1A1A1A] font-semibold'
                            : 'text-[#B5B5B5] hover:text-[#FFFFFF]'
                        }`}
                      >
                        {cond}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
};
