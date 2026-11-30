import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ADAClassId,
  ActiveTab,
  AiInferenceSettings,
  AiModelStatus,
  BatchJobStatus,
  BoundingBox,
  CLASS_BY_SHORTCUT,
  DEFAULT_AI_SETTINGS,
  DEFAULT_GUIDELINES,
  DetectedBoxPayload,
  GuidelinesData,
  QABox,
  RoadImageRecord,
  TrainingRunStatus,
  WeatherCondition,
} from './types';
import {
  deleteImageRecord,
  getAllImages,
  getGuidelines,
  getInitialSeedDone,
  markInitialSeedDone,
  saveGuidelines,
  saveImage,
  saveImagesBatch,
} from './utils/db';
import {
  SampleSceneDef,
  generateId,
  loadSampleRoadScenes,
  loadSingleSampleScene,
  processImageBlob,
} from './utils/imageUtils';
import {
  clearAiPredictionCache,
  detectImageLocal,
  fetchAiModelStatus,
  fetchBatchJobStatus,
  fetchTrainingRun,
  fetchTrainingRuns,
  refineBoxesWithSam2,
  reloadAiModels,
  startCustomTraining,
  submitBatchDetectionJob,
} from './utils/aiClient';
import { QAMatchItem, computeDatasetQAReport } from './utils/iou';
import { HomeView } from './components/HomeView';
import { AnnotateView } from './components/AnnotateView';
import { AiPipelineView } from './components/AiPipelineView';
import { QAView } from './components/QAView';
import { DashboardView } from './components/DashboardView';
import { GuidelinesView } from './components/GuidelinesView';
import { ExportView } from './components/ExportView';
import { SampleLibraryModal } from './components/SampleLibraryModal';
import { Upload } from 'lucide-react';

interface UndoSnapshot {
  imageId: string;
  boxes: BoundingBox[];
  deletedAiCount: number;
  status: RoadImageRecord['status'];
}

function mapDetectedPayloadToBoxes(returned: DetectedBoxPayload[]): BoundingBox[] {
  const now = Date.now();
  return returned.map((b) => ({
    id: generateId('ai'),
    classId: b.class,
    x: b.x,
    y: b.y,
    width: b.width,
    height: b.height,
    origin: 'ai',
    reviewStatus: 'ai',
    aiOutcome: 'pending',
    confidence: b.confidence,
    rawLabel: b.raw_label,
    refinedBySam2: Boolean(b.refined_by_sam2),
    maskScore: b.mask_score,
    polygon: b.polygon,
    createdAt: now,
    updatedAt: now,
  }));
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('home');
  const [images, setImages] = useState<RoadImageRecord[]>([]);
  const [activeImageId, setActiveImageId] = useState<string | null>(null);
  const [activeClassId, setActiveClassId] = useState<ADAClassId>('car');
  const [selectedBoxId, setSelectedBoxId] = useState<string | null>(null);
  const [guidelines, setGuidelines] = useState<GuidelinesData>(DEFAULT_GUIDELINES);

  const [isHydrating, setIsHydrating] = useState(true);
  const [isUploading, setIsUploading] = useState(false);
  const [isLoadingSamples, setIsLoadingSamples] = useState(false);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);
  const [isSampleModalOpen, setIsSampleModalOpen] = useState(false);

  // Local Open-Source AI State (RF-DETR Nano + optional SAM 2 + Batch Queue + Training)
  const [modelStatus, setModelStatus] = useState<AiModelStatus | null>(null);
  const [isCheckingStatus, setIsCheckingStatus] = useState(false);
  const [aiSettings, setAiSettings] = useState<AiInferenceSettings>(DEFAULT_AI_SETTINGS);
  const [isPreAnnotating, setIsPreAnnotating] = useState(false);
  const [preAnnotateLabel, setPreAnnotateLabel] = useState('Running Local RF-DETR Nano Inference');
  const [isRefiningSam2, setIsRefiningSam2] = useState(false);
  const [activeBatchJob, setActiveBatchJob] = useState<BatchJobStatus | null>(null);
  const [isSubmittingBatch, setIsSubmittingBatch] = useState(false);
  const [trainingRuns, setTrainingRuns] = useState<TrainingRunStatus[]>([]);
  const [isStartingTraining, setIsStartingTraining] = useState(false);

  const [apiError, setApiError] = useState<string | null>(null);
  const [aiNotice, setAiNotice] = useState<string | null>(null);
  const [undoStack, setUndoStack] = useState<UndoSnapshot[]>([]);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const imagesRef = useRef<RoadImageRecord[]>([]);
  imagesRef.current = images;
  const mergedBatchItemsRef = useRef<Set<string>>(new Set());

  const refreshModelStatus = useCallback(async () => {
    setIsCheckingStatus(true);
    try {
      const status = await fetchAiModelStatus();
      setModelStatus(status);
      if (status.backendOnline) {
        const runs = await fetchTrainingRuns().catch(() => []);
        setTrainingRuns(runs);
      }
    } catch {
      // fetchAiModelStatus returns structured offline JSON from server.ts; ignore transient network noise
    } finally {
      setIsCheckingStatus(false);
    }
  }, []);

  // Hydrate images & guidelines from IndexedDB on initial mount + check local AI backend status
  useEffect(() => {
    let cancelled = false;
    refreshModelStatus();

    (async () => {
      try {
        const [storedImages, storedGuidelines, seeded] = await Promise.all([
          getAllImages(),
          getGuidelines(),
          getInitialSeedDone(),
        ]);
        if (cancelled) return;
        setGuidelines(storedGuidelines);

        if (storedImages.length === 0 && !seeded) {
          try {
            const starters = await loadSampleRoadScenes({ onlyStarter: true });
            if (!cancelled && starters.length > 0) {
              await saveImagesBatch(starters);
              await markInitialSeedDone();
              setImages(starters);
              setActiveImageId(starters[0].id);
            }
          } catch {
            // Non-fatal: user can still upload or load samples manually
          }
        } else {
          setImages(storedImages);
          if (storedImages.length > 0) {
            setActiveImageId(storedImages[0].id);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setApiError(
            err instanceof Error
              ? `Browser storage error: ${err.message}`
              : 'Could not initialize IndexedDB storage.'
          );
        }
      } finally {
        if (!cancelled) setIsHydrating(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [refreshModelStatus]);

  // Persist helper for single image update
  const updateImageRecord = useCallback(
    (
      imageId: string,
      updater: (prev: RoadImageRecord) => RoadImageRecord,
      recordUndo = false
    ) => {
      setImages((prevList) => {
        const idx = prevList.findIndex((img) => img.id === imageId);
        if (idx === -1) return prevList;
        const current = prevList[idx];

        if (recordUndo) {
          setUndoStack((stack) => [
            ...stack.slice(-24),
            {
              imageId: current.id,
              boxes: current.boxes,
              deletedAiCount: current.deletedAiCount,
              status: current.status,
            },
          ]);
        }

        const updated: RoadImageRecord = {
          ...updater(current),
          updatedAt: Date.now(),
        };

        const nextList = [...prevList];
        nextList[idx] = updated;
        saveImage(updated).catch((err) => {
          console.error('Failed to persist image update to IndexedDB:', err);
        });
        return nextList;
      });
    },
    []
  );

  // Poll active async batch detection job and merge completed detections into IndexedDB
  useEffect(() => {
    if (!activeBatchJob) return;
    if (activeBatchJob.status !== 'queued' && activeBatchJob.status !== 'running') return;

    const timer = window.setInterval(async () => {
      try {
        const nextStatus = await fetchBatchJobStatus(activeBatchJob.jobId);
        setActiveBatchJob(nextStatus);

        for (const item of nextStatus.results) {
          const mergeKey = `${nextStatus.jobId}:${item.imageId}`;
          if (item.status === 'completed' && !mergedBatchItemsRef.current.has(mergeKey)) {
            mergedBatchItemsRef.current.add(mergeKey);
            const newAiBoxes = mapDetectedPayloadToBoxes(item.boxes);
            if (newAiBoxes.length > 0) {
              updateImageRecord(item.imageId, (img) => {
                const kept = img.boxes.filter((b) => b.reviewStatus !== 'ai');
                return {
                  ...img,
                  boxes: [...kept, ...newAiBoxes],
                  usedGemini: true,
                  aiModelName: modelStatus?.detectorModel || 'RF-DETR Nano',
                  aiRuntime: modelStatus?.activeRuntime,
                  aiInferenceMs: item.inferenceMs,
                  aiCached: item.cached,
                  status: 'auto-labeled',
                };
              });
            }
          }
        }

        if (nextStatus.status !== 'queued' && nextStatus.status !== 'running') {
          refreshModelStatus();
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 900);

    return () => window.clearInterval(timer);
  }, [activeBatchJob, modelStatus, refreshModelStatus, updateImageRecord]);

  // Poll active custom training run
  useEffect(() => {
    const activeRun = trainingRuns.find(
      (r) => r.status === 'preparing' || r.status === 'running' || r.status === 'exporting_onnx'
    );
    if (!activeRun) return;

    const timer = window.setInterval(async () => {
      try {
        const updated = await fetchTrainingRun(activeRun.runId);
        setTrainingRuns((prev) => prev.map((r) => (r.runId === updated.runId ? updated : r)));
        if (updated.status === 'completed' || updated.status === 'failed') {
          refreshModelStatus();
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 2000);

    return () => window.clearInterval(timer);
  }, [trainingRuns, refreshModelStatus]);

  // Active labeling timer per image (ticks while viewing an image in Annotate tab)
  useEffect(() => {
    if (activeTab !== 'annotate' || !activeImageId) return;
    let ticksSinceFlush = 0;

    const timer = window.setInterval(() => {
      if (document.visibilityState !== 'visible') return;
      ticksSinceFlush++;
      const shouldFlush = ticksSinceFlush >= 5;
      if (shouldFlush) ticksSinceFlush = 0;

      setImages((prev) => {
        const idx = prev.findIndex((i) => i.id === activeImageId);
        if (idx === -1) return prev;
        const nextRec: RoadImageRecord = {
          ...prev[idx],
          timeSpentSec: prev[idx].timeSpentSec + 1,
        };
        const nextList = [...prev];
        nextList[idx] = nextRec;
        if (shouldFlush) {
          saveImage(nextRec).catch(() => {});
        }
        return nextList;
      });
    }, 1000);

    return () => {
      window.clearInterval(timer);
      const current = imagesRef.current.find((i) => i.id === activeImageId);
      if (current) {
        saveImage(current).catch(() => {});
      }
    };
  }, [activeTab, activeImageId]);

  // Upload JPG / PNG files
  const handleImportFiles = useCallback(async (files: FileList | File[]) => {
    const fileArray = Array.from(files).filter((f) =>
      /^image\/(jpeg|jpg|png)$/i.test(f.type) || /\.(jpe?g|png)$/i.test(f.name)
    );
    if (fileArray.length === 0) {
      setApiError('Please select valid JPG or PNG road images.');
      return;
    }

    setApiError(null);
    setIsUploading(true);
    try {
      const processed: RoadImageRecord[] = [];
      const failedNames: string[] = [];

      for (const file of fileArray) {
        try {
          const rec = await processImageBlob(file, file.name);
          processed.push(rec);
        } catch {
          failedNames.push(file.name);
        }
      }

      if (processed.length > 0) {
        await saveImagesBatch(processed);
        setImages((prev) => [...prev, ...processed]);
        setActiveImageId((curr) => curr ?? processed[0].id);
        setActiveTab('annotate');
      }

      if (failedNames.length > 0) {
        setApiError(`Could not decode ${failedNames.length} file(s): ${failedNames.join(', ')}`);
      }
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to import images.');
    } finally {
      setIsUploading(false);
    }
  }, []);

  // Load all remaining sample Indian road scenes
  const handleLoadSamples = useCallback(async () => {
    setApiError(null);
    setIsLoadingSamples(true);
    try {
      const existingNames = new Set(imagesRef.current.map((i) => i.filename));
      const samples = await loadSampleRoadScenes({ excludeFilenames: existingNames });
      if (samples.length > 0) {
        await saveImagesBatch(samples);
        await markInitialSeedDone();
        setImages((prev) => [...prev, ...samples]);
        setActiveImageId((curr) => curr ?? samples[0].id);
      }
      setIsSampleModalOpen(false);
      setActiveTab('annotate');
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to load sample scenes.');
    } finally {
      setIsLoadingSamples(false);
    }
  }, []);

  // Load a single selected scene from the Sample Library modal
  const handleAddSingleSample = useCallback(async (scene: SampleSceneDef) => {
    setApiError(null);
    setLoadingSampleId(scene.id);
    try {
      const rec = await loadSingleSampleScene(scene);
      await saveImage(rec);
      await markInitialSeedDone();
      setImages((prev) => [...prev, rec]);
      setActiveImageId(rec.id);
      setSelectedBoxId(null);
      setActiveTab('annotate');
    } catch (err) {
      setApiError(err instanceof Error ? err.message : `Failed to load ${scene.title}.`);
    } finally {
      setLoadingSampleId(null);
    }
  }, []);

  // Open a sample scene from the Home gallery
  const handleOpenSampleScene = useCallback(
    async (scene: SampleSceneDef) => {
      const existing = imagesRef.current.find((img) => img.filename === scene.filename);
      if (existing) {
        setActiveImageId(existing.id);
        setSelectedBoxId(null);
        setActiveTab('annotate');
        return;
      }
      await handleAddSingleSample(scene);
    },
    [handleAddSingleSample]
  );

  // Box CRUD operations
  const handleCreateBox = useCallback(
    (rect: { x: number; y: number; width: number; height: number; classId: ADAClassId }) => {
      if (!activeImageId) return;
      const now = Date.now();
      const newBox: BoundingBox = {
        id: generateId('box'),
        classId: rect.classId,
        x: rect.x,
        y: rect.y,
        width: rect.width,
        height: rect.height,
        origin: 'human',
        reviewStatus: 'human',
        createdAt: now,
        updatedAt: now,
      };
      updateImageRecord(
        activeImageId,
        (img) => ({
          ...img,
          boxes: [...img.boxes, newBox],
          status: img.status === 'unlabeled' ? 'reviewed' : img.status,
        }),
        true
      );
      setSelectedBoxId(newBox.id);
    },
    [activeImageId, updateImageRecord]
  );

  const handleUpdateBoxRect = useCallback(
    (boxId: string, rect: { x: number; y: number; width: number; height: number }) => {
      if (!activeImageId) return;
      updateImageRecord(
        activeImageId,
        (img) => {
          const nextBoxes = img.boxes.map((b) => {
            if (b.id !== boxId) return b;
            const isAi = b.origin === 'ai';
            return {
              ...b,
              ...rect,
              reviewStatus: isAi ? ('human-reviewed' as const) : b.reviewStatus,
              aiOutcome: isAi ? ('edited' as const) : b.aiOutcome,
              updatedAt: Date.now(),
            };
          });
          const hasPendingAi = nextBoxes.some((b) => b.reviewStatus === 'ai');
          return {
            ...img,
            boxes: nextBoxes,
            status: !hasPendingAi && nextBoxes.length > 0 ? 'reviewed' : img.status,
          };
        },
        true
      );
    },
    [activeImageId, updateImageRecord]
  );

  const handleChangeBoxClass = useCallback(
    (boxId: string, classId: ADAClassId) => {
      if (!activeImageId) return;
      updateImageRecord(
        activeImageId,
        (img) => {
          const nextBoxes = img.boxes.map((b) => {
            if (b.id !== boxId || b.classId === classId) return b;
            const isAi = b.origin === 'ai';
            return {
              ...b,
              classId,
              reviewStatus: isAi ? ('human-reviewed' as const) : b.reviewStatus,
              aiOutcome: isAi ? ('edited' as const) : b.aiOutcome,
              updatedAt: Date.now(),
            };
          });
          const hasPendingAi = nextBoxes.some((b) => b.reviewStatus === 'ai');
          return {
            ...img,
            boxes: nextBoxes,
            status: !hasPendingAi && nextBoxes.length > 0 ? 'reviewed' : img.status,
          };
        },
        true
      );
    },
    [activeImageId, updateImageRecord]
  );

  const handleAcceptBox = useCallback(
    (boxId: string) => {
      if (!activeImageId) return;
      updateImageRecord(
        activeImageId,
        (img) => {
          const nextBoxes = img.boxes.map((b) =>
            b.id === boxId && b.origin === 'ai'
              ? {
                  ...b,
                  reviewStatus: 'human-reviewed' as const,
                  aiOutcome: b.aiOutcome === 'edited' ? ('edited' as const) : ('accepted' as const),
                  updatedAt: Date.now(),
                }
              : b
          );
          const hasPendingAi = nextBoxes.some((b) => b.reviewStatus === 'ai');
          return {
            ...img,
            boxes: nextBoxes,
            status: !hasPendingAi && nextBoxes.length > 0 ? 'reviewed' : img.status,
          };
        },
        true
      );
    },
    [activeImageId, updateImageRecord]
  );

  const handleAcceptAllAiBoxes = useCallback(() => {
    if (!activeImageId) return;
    updateImageRecord(
      activeImageId,
      (img) => {
        const nextBoxes = img.boxes.map((b) =>
          b.origin === 'ai' && b.reviewStatus === 'ai'
            ? {
                ...b,
                reviewStatus: 'human-reviewed' as const,
                aiOutcome: 'accepted' as const,
                updatedAt: Date.now(),
              }
            : b
        );
        return {
          ...img,
          boxes: nextBoxes,
          status: nextBoxes.length > 0 ? 'reviewed' : img.status,
        };
      },
      true
    );
  }, [activeImageId, updateImageRecord]);

  const handleDeleteBox = useCallback(
    (boxId: string) => {
      if (!activeImageId) return;
      updateImageRecord(
        activeImageId,
        (img) => {
          const target = img.boxes.find((b) => b.id === boxId);
          const nextBoxes = img.boxes.filter((b) => b.id !== boxId);
          const deletedAiDelta = target?.origin === 'ai' ? 1 : 0;
          const hasPendingAi = nextBoxes.some((b) => b.reviewStatus === 'ai');
          return {
            ...img,
            boxes: nextBoxes,
            deletedAiCount: img.deletedAiCount + deletedAiDelta,
            status:
              nextBoxes.length === 0
                ? 'unlabeled'
                : !hasPendingAi
                  ? 'reviewed'
                  : 'auto-labeled',
          };
        },
        true
      );
      setSelectedBoxId((curr) => (curr === boxId ? null : curr));
    },
    [activeImageId, updateImageRecord]
  );

  const handleMarkReviewed = useCallback(() => {
    if (!activeImageId) return;
    updateImageRecord(
      activeImageId,
      (img) => ({
        ...img,
        boxes: img.boxes.map((b) =>
          b.origin === 'ai' && b.reviewStatus === 'ai'
            ? {
                ...b,
                reviewStatus: 'human-reviewed' as const,
                aiOutcome: 'accepted' as const,
                updatedAt: Date.now(),
              }
            : b
        ),
        status: 'reviewed',
      }),
      true
    );
  }, [activeImageId, updateImageRecord]);

  const handleUndo = useCallback(() => {
    if (!activeImageId) return;
    setUndoStack((stack) => {
      const idx = [...stack].reverse().findIndex((s) => s.imageId === activeImageId);
      if (idx === -1) return stack;
      const actualIndex = stack.length - 1 - idx;
      const snap = stack[actualIndex];
      updateImageRecord(
        activeImageId,
        (img) => ({
          ...img,
          boxes: snap.boxes,
          deletedAiCount: snap.deletedAiCount,
          status: snap.status,
        }),
        false
      );
      setSelectedBoxId(null);
      return [...stack.slice(0, actualIndex), ...stack.slice(actualIndex + 1)];
    });
  }, [activeImageId, updateImageRecord]);

  const handleUpdateMetadata = useCallback(
    (meta: { latitude?: string; longitude?: string; condition?: WeatherCondition }) => {
      if (!activeImageId) return;
      updateImageRecord(activeImageId, (img) => ({
        ...img,
        metadata: {
          ...img.metadata,
          ...meta,
        },
      }));
    },
    [activeImageId, updateImageRecord]
  );

  const handleDeleteImage = useCallback(
    async (id: string) => {
      await deleteImageRecord(id).catch(() => {});
      setImages((prev) => {
        const next = prev.filter((i) => i.id !== id);
        if (activeImageId === id) {
          setActiveImageId(next[0]?.id ?? null);
          setSelectedBoxId(null);
        }
        return next;
      });
    },
    [activeImageId]
  );

  // Local Open-Source RF-DETR Nano Pre-Annotation (with optional SAM 2 & SHA-256 cache)
  const handlePreAnnotate = useCallback(async () => {
    if (!activeImageId) return;
    const activeImage = imagesRef.current.find((i) => i.id === activeImageId);
    if (!activeImage) return;

    setApiError(null);
    setAiNotice(null);
    setPreAnnotateLabel(
      aiSettings.useSam2Refine
        ? 'Running RF-DETR Nano + SAM 2.1 Refinement'
        : 'Running Local RF-DETR Nano Inference'
    );
    setIsPreAnnotating(true);

    try {
      const payload = await detectImageLocal(activeImage, aiSettings);
      const returned = Array.isArray(payload.boxes) ? payload.boxes : [];

      if (returned.length === 0) {
        setAiNotice(
          `${payload.model} (${payload.runtime}) found 0 objects above ${Math.round(
            aiSettings.confidenceThreshold * 100
          )}% confidence (${payload.cached ? 'cached' : `${payload.inferenceMs.toFixed(0)} ms`}). Try lowering confidence or draw manually.`
        );
        refreshModelStatus();
        return;
      }

      const newAiBoxes = mapDetectedPayloadToBoxes(returned);
      updateImageRecord(
        activeImage.id,
        (img) => {
          const kept = img.boxes.filter((b) => b.reviewStatus !== 'ai');
          return {
            ...img,
            boxes: [...kept, ...newAiBoxes],
            usedGemini: true,
            aiModelName: payload.model,
            aiRuntime: payload.runtime,
            aiInferenceMs: payload.inferenceMs,
            aiCached: payload.cached,
            status: 'auto-labeled',
          };
        },
        true
      );
      setSelectedBoxId(null);

      const cachePart = payload.cached ? 'cache hit' : `${payload.inferenceMs.toFixed(0)} ms`;
      const samPart = payload.sam2Applied ? ` + SAM 2 (${payload.sam2Ms.toFixed(0)} ms)` : '';
      const modeHint =
        payload.weightsMode === 'coco_pretrained'
          ? ' · COCO 7/10 mapped (fine-tune in AI Pipeline for auto-rickshaw/pothole/speed breaker)'
          : ' · Custom 10-class weights';
      setAiNotice(
        `${payload.model} detected ${newAiBoxes.length} box${newAiBoxes.length === 1 ? '' : 'es'} via ${payload.runtime} (${cachePart}${samPart})${modeHint}`
      );
      refreshModelStatus();
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : 'Local AI inference failed. Check that FastAPI is running.'
      );
      refreshModelStatus();
    } finally {
      setIsPreAnnotating(false);
    }
  }, [activeImageId, aiSettings, refreshModelStatus, updateImageRecord]);

  // Optional SAM 2.1 refinement for the currently selected bounding box
  const handleRefineSelectedWithSam2 = useCallback(async () => {
    if (!activeImageId || !selectedBoxId) return;
    const activeImage = imagesRef.current.find((i) => i.id === activeImageId);
    const targetBox = activeImage?.boxes.find((b) => b.id === selectedBoxId);
    if (!activeImage || !targetBox) return;

    setApiError(null);
    setPreAnnotateLabel('Refining Selected Box with SAM 2.1 Hiera Tiny');
    setIsRefiningSam2(true);

    try {
      const resp = await refineBoxesWithSam2(activeImage, [targetBox]);
      const refined = resp.boxes[0];
      if (!refined) return;

      updateImageRecord(
        activeImage.id,
        (img) => ({
          ...img,
          boxes: img.boxes.map((b) =>
            b.id === selectedBoxId
              ? {
                  ...b,
                  x: refined.x,
                  y: refined.y,
                  width: refined.width,
                  height: refined.height,
                  refinedBySam2: true,
                  maskScore: refined.maskScore,
                  polygon: refined.polygon,
                  reviewStatus: b.origin === 'ai' ? 'human-reviewed' : 'human',
                  aiOutcome: b.origin === 'ai' ? 'edited' : b.aiOutcome,
                  updatedAt: Date.now(),
                }
              : b
          ),
        }),
        true
      );
      setAiNotice(
        `SAM 2.1 refined box boundary in ${resp.inferenceMs.toFixed(0)} ms (mask IoU ${(refined.maskScore * 100).toFixed(1)}%).`
      );
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'SAM 2 refinement failed.');
    } finally {
      setIsRefiningSam2(false);
    }
  }, [activeImageId, selectedBoxId, updateImageRecord]);

  // Async Batch Detection submission
  const handleStartBatchJob = useCallback(
    async (scope: 'unlabeled' | 'all') => {
      const targets =
        scope === 'unlabeled'
          ? imagesRef.current.filter((i) => i.status === 'unlabeled')
          : imagesRef.current;
      if (targets.length === 0) return;

      setApiError(null);
      setIsSubmittingBatch(true);
      try {
        const job = await submitBatchDetectionJob(targets, aiSettings);
        setActiveBatchJob(job);
      } catch (err) {
        setApiError(err instanceof Error ? err.message : 'Could not start batch detection job.');
      } finally {
        setIsSubmittingBatch(false);
      }
    },
    [aiSettings]
  );

  const handleClearCache = useCallback(async () => {
    setApiError(null);
    try {
      const res = await clearAiPredictionCache();
      setAiNotice(`Cleared ${res.clearedEntries} cached prediction entries.`);
      refreshModelStatus();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to clear prediction cache.');
    }
  }, [refreshModelStatus]);

  const handleReloadModels = useCallback(async () => {
    setApiError(null);
    try {
      await reloadAiModels();
      setAiNotice('Reloaded local model registry and checked for custom fine-tuned checkpoints.');
      refreshModelStatus();
    } catch (err) {
      setApiError(err instanceof Error ? err.message : 'Failed to reload local models.');
    }
  }, [refreshModelStatus]);

  const handleStartTraining = useCallback(
    async (config: {
      runName: string;
      epochs: number;
      batchSize: number;
      gradAccumSteps: number;
      learningRate: number;
      resolution: number;
      exportOnnxAfterTrain: boolean;
      onlyReviewed: boolean;
    }) => {
      const eligible = imagesRef.current.filter((img) =>
        config.onlyReviewed ? img.status === 'reviewed' && img.boxes.length > 0 : img.boxes.length > 0
      );
      if (eligible.length < 2) {
        setApiError('At least 2 labeled frames are required to create a train/valid split for fine-tuning.');
        return;
      }

      setApiError(null);
      setIsStartingTraining(true);
      try {
        const run = await startCustomTraining({
          runName: config.runName,
          epochs: config.epochs,
          batchSize: config.batchSize,
          gradAccumSteps: config.gradAccumSteps,
          learningRate: config.learningRate,
          resolution: config.resolution,
          exportOnnxAfterTrain: config.exportOnnxAfterTrain,
          images: eligible,
        });
        setTrainingRuns((prev) => [run, ...prev.filter((r) => r.runId !== run.runId)]);
      } catch (err) {
        setApiError(err instanceof Error ? err.message : 'Failed to launch RF-DETR Nano training.');
      } finally {
        setIsStartingTraining(false);
      }
    },
    []
  );

  // QA 10% Sampling
  const handleSampleQA = useCallback(async () => {
    const labeled = imagesRef.current.filter((img) => img.boxes.length > 0);
    if (labeled.length === 0) return;

    const sampleSize = Math.max(1, Math.ceil(labeled.length * 0.1));
    const ids = labeled.map((i) => i.id);
    for (let i = ids.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [ids[i], ids[j]] = [ids[j], ids[i]];
    }
    const chosen = new Set(ids.slice(0, sampleSize));

    const updatedAll = imagesRef.current.map((img) => {
      const isSelected = chosen.has(img.id);
      return {
        ...img,
        qaSelected: isSelected,
        qaPass2Boxes: isSelected ? [] : img.qaPass2Boxes,
        qaCompleted: isSelected ? false : false,
        qaCompletedAt: undefined,
      };
    });

    setImages(updatedAll);
    await saveImagesBatch(updatedAll).catch(() => {});
  }, []);

  const handleUpdateQAPass2 = useCallback(
    (imageId: string, pass2Boxes: QABox[], completed = false) => {
      updateImageRecord(imageId, (img) => ({
        ...img,
        qaPass2Boxes: pass2Boxes,
        qaCompleted: completed ? true : img.qaCompleted,
        qaCompletedAt: completed ? Date.now() : img.qaCompletedAt,
      }));
    },
    [updateImageRecord]
  );

  const handleAdoptPass2Box = useCallback(
    (imageId: string, item: QAMatchItem) => {
      if (!item.pass2Box) return;
      const p2 = item.pass2Box;
      updateImageRecord(imageId, (img) => {
        const now = Date.now();
        if (item.pass1Box) {
          const targetId = item.pass1Box.id;
          return {
            ...img,
            boxes: img.boxes.map((b) =>
              b.id === targetId
                ? {
                    ...b,
                    x: p2.x,
                    y: p2.y,
                    width: p2.width,
                    height: p2.height,
                    reviewStatus: b.origin === 'ai' ? 'human-reviewed' : 'human',
                    aiOutcome: b.origin === 'ai' ? 'edited' : b.aiOutcome,
                    updatedAt: now,
                  }
                : b
            ),
          };
        }
        const added: BoundingBox = {
          id: generateId('box'),
          classId: p2.classId,
          x: p2.x,
          y: p2.y,
          width: p2.width,
          height: p2.height,
          origin: 'human',
          reviewStatus: 'human',
          createdAt: now,
          updatedAt: now,
        };
        return {
          ...img,
          boxes: [...img.boxes, added],
        };
      });
    },
    [updateImageRecord]
  );

  const handleDeletePass1BoxFromQA = useCallback(
    (imageId: string, boxId: string) => {
      updateImageRecord(imageId, (img) => {
        const target = img.boxes.find((b) => b.id === boxId);
        return {
          ...img,
          boxes: img.boxes.filter((b) => b.id !== boxId),
          deletedAiCount: img.deletedAiCount + (target?.origin === 'ai' ? 1 : 0),
        };
      });
    },
    [updateImageRecord]
  );

  const handleOpenInAnnotate = useCallback((imageId: string, boxId?: string) => {
    setActiveImageId(imageId);
    setSelectedBoxId(boxId ?? null);
    setActiveTab('annotate');
  }, []);

  const handleSaveGuidelines = useCallback(async (next: GuidelinesData) => {
    setGuidelines(next);
    await saveGuidelines(next);
  }, []);

  // Global keyboard shortcuts for Annotate mode: 1-9/0 class, Delete, ArrowLeft/ArrowRight, Ctrl+Z
  useEffect(() => {
    if (activeTab !== 'annotate') return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement ||
        e.target instanceof HTMLSelectElement
      ) {
        return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndo();
        return;
      }

      if (!e.ctrlKey && !e.metaKey && !e.altKey && CLASS_BY_SHORTCUT[e.key]) {
        const nextClass = CLASS_BY_SHORTCUT[e.key].id;
        setActiveClassId(nextClass);
        if (selectedBoxId) {
          handleChangeBoxClass(selectedBoxId, nextClass);
        }
        return;
      }

      if ((e.key === 'Delete' || e.key === 'Backspace') && selectedBoxId) {
        e.preventDefault();
        handleDeleteBox(selectedBoxId);
        return;
      }

      if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && imagesRef.current.length > 0) {
        e.preventDefault();
        const list = imagesRef.current;
        const currIdx = list.findIndex((i) => i.id === activeImageId);
        if (currIdx === -1) return;
        const nextIdx =
          e.key === 'ArrowLeft'
            ? Math.max(0, currIdx - 1)
            : Math.min(list.length - 1, currIdx + 1);
        if (nextIdx !== currIdx) {
          setActiveImageId(list[nextIdx].id);
          setSelectedBoxId(null);
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, activeImageId, selectedBoxId, handleChangeBoxClass, handleDeleteBox, handleUndo]);

  const qaReport = useMemo(() => computeDatasetQAReport(images), [images]);
  const canUndo = useMemo(
    () => Boolean(activeImageId && undoStack.some((u) => u.imageId === activeImageId)),
    [activeImageId, undoStack]
  );

  const navTabs: Array<{ id: ActiveTab; label: string }> = [
    { id: 'home', label: 'Home' },
    { id: 'annotate', label: 'Annotate' },
    { id: 'ai', label: 'AI Pipeline' },
    { id: 'qa', label: 'QA Review' },
    { id: 'dashboard', label: 'Dashboard' },
    { id: 'guidelines', label: 'Guidelines' },
    { id: 'export', label: 'Export' },
  ];

  return (
    <div className="h-screen w-screen flex flex-col bg-[#1A1A1A] text-[#FFFFFF] overflow-hidden">
      {/* Hidden global file input for JPG/PNG upload */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/jpeg,image/png,.jpg,.jpeg,.png"
        multiple
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) {
            handleImportFiles(e.target.files);
            e.target.value = '';
          }
        }}
      />

      {/* TOP BAR CONTRACT: 3 clean zones separated by gap-8 */}
      <header className="h-14 px-5 bg-[#222222] border-b border-[#333333] flex items-center justify-between gap-8 shrink-0">
        {/* Zone 1: Single-element brand wordmark */}
        <button
          type="button"
          onClick={() => setActiveTab('home')}
          className="text-base font-bold tracking-tight text-[#FFFFFF] whitespace-nowrap shrink-0 hover:text-[#EE6F0C] transition-colors"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          RoadLabel ADAS
        </button>

        {/* Zone 2: Concise single-line text nav links */}
        <nav className="flex items-center gap-6 h-full overflow-x-auto">
          {navTabs.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`h-full flex items-center text-xs font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'border-[#EE6F0C] text-[#FFFFFF]'
                    : 'border-transparent text-[#E6E6E6]/80 hover:text-[#FFFFFF]'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: 1 primary action (Inverted white nav CTA button) */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            className="flex items-center gap-2 px-4 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#FFFFFF] hover:bg-[#E6E6E6] disabled:opacity-50 rounded transition-colors whitespace-nowrap shrink-0"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>{isUploading ? 'Importing...' : 'Upload Images'}</span>
          </button>
        </div>
      </header>

      {/* MAIN VIEWPORT */}
      {isHydrating ? (
        <div className="flex-1 flex items-center justify-center bg-[#1A1A1A]">
          <div className="flex items-center gap-3 text-xs text-[#B5B5B5]">
            <div className="w-4 h-4 border-2 border-[#EE6F0C] border-t-transparent rounded-full animate-spin" />
            <span>Loading RoadLabel ADAS workspace from IndexedDB...</span>
          </div>
        </div>
      ) : (
        <>
          {activeTab === 'home' && (
            <HomeView
              images={images}
              qaReport={qaReport}
              onNavigate={setActiveTab}
              onTriggerUpload={() => fileInputRef.current?.click()}
              onOpenSampleScene={handleOpenSampleScene}
            />
          )}

          {activeTab === 'annotate' && (
            <AnnotateView
              images={images}
              activeImageId={activeImageId}
              activeClassId={activeClassId}
              selectedBoxId={selectedBoxId}
              guidelines={guidelines}
              isPreAnnotating={isPreAnnotating}
              preAnnotateLabel={preAnnotateLabel}
              isRefiningSam2={isRefiningSam2}
              isLoadingSamples={isLoadingSamples}
              apiError={apiError}
              aiNotice={aiNotice}
              modelStatus={modelStatus}
              aiSettings={aiSettings}
              activeBatchJob={activeBatchJob}
              canUndo={canUndo}
              onSelectImage={(id) => {
                setActiveImageId(id);
                setSelectedBoxId(null);
              }}
              onSelectClass={setActiveClassId}
              onSelectBox={setSelectedBoxId}
              onCreateBox={handleCreateBox}
              onUpdateBoxRect={handleUpdateBoxRect}
              onChangeBoxClass={handleChangeBoxClass}
              onAcceptBox={handleAcceptBox}
              onAcceptAllAiBoxes={handleAcceptAllAiBoxes}
              onDeleteBox={handleDeleteBox}
              onMarkReviewed={handleMarkReviewed}
              onPreAnnotate={handlePreAnnotate}
              onRefineSelectedWithSam2={handleRefineSelectedWithSam2}
              onUpdateAiSettings={(patch) => setAiSettings((prev) => ({ ...prev, ...patch }))}
              onUpdateMetadata={handleUpdateMetadata}
              onDeleteImage={handleDeleteImage}
              onTriggerUpload={() => fileInputRef.current?.click()}
              onDropFiles={handleImportFiles}
              onLoadSamples={handleLoadSamples}
              onOpenSampleLibrary={() => setIsSampleModalOpen(true)}
              onUndo={handleUndo}
              onDismissError={() => setApiError(null)}
              onDismissNotice={() => setAiNotice(null)}
              onOpenGuidelines={() => setActiveTab('guidelines')}
              onOpenAiPipeline={() => setActiveTab('ai')}
            />
          )}

          {activeTab === 'ai' && (
            <AiPipelineView
              images={images}
              modelStatus={modelStatus}
              isCheckingStatus={isCheckingStatus}
              aiSettings={aiSettings}
              activeBatchJob={activeBatchJob}
              isSubmittingBatch={isSubmittingBatch}
              trainingRuns={trainingRuns}
              isStartingTraining={isStartingTraining}
              aiError={apiError}
              onRefreshStatus={refreshModelStatus}
              onUpdateSettings={(patch) => setAiSettings((prev) => ({ ...prev, ...patch }))}
              onClearCache={handleClearCache}
              onReloadModels={handleReloadModels}
              onStartBatchJob={handleStartBatchJob}
              onStartTraining={handleStartTraining}
              onDismissError={() => setApiError(null)}
              onGoToAnnotate={() => setActiveTab('annotate')}
            />
          )}

          {activeTab === 'qa' && (
            <QAView
              images={images}
              qaReport={qaReport}
              onSampleQA={handleSampleQA}
              onUpdateQAPass2={handleUpdateQAPass2}
              onAdoptPass2Box={handleAdoptPass2Box}
              onDeletePass1Box={handleDeletePass1BoxFromQA}
              onOpenInAnnotate={handleOpenInAnnotate}
            />
          )}

          {activeTab === 'dashboard' && (
            <DashboardView
              images={images}
              qaReport={qaReport}
              onGoToAnnotate={() => setActiveTab('annotate')}
              onGoToQA={() => setActiveTab('qa')}
            />
          )}

          {activeTab === 'guidelines' && (
            <GuidelinesView guidelines={guidelines} onSave={handleSaveGuidelines} />
          )}

          {activeTab === 'export' && <ExportView images={images} />}
        </>
      )}

      {/* Visual Sample Library Modal (8 Indian road scenes) */}
      <SampleLibraryModal
        isOpen={isSampleModalOpen}
        existingFilenames={new Set(images.map((i) => i.filename))}
        loadingSceneId={loadingSampleId}
        isLoadingAll={isLoadingSamples}
        onClose={() => setIsSampleModalOpen(false)}
        onAddScene={handleAddSingleSample}
        onAddAllMissing={handleLoadSamples}
      />
    </div>
  );
}
