import React, { useMemo, useState } from 'react';
import {
  ADAS_CLASSES,
  AiInferenceSettings,
  AiModelStatus,
  AiRuntimeMode,
  BatchJobStatus,
  RoadImageRecord,
  TrainingRunStatus,
} from '../types';
import {
  Cpu,
  Database,
  Layers,
  Play,
  RefreshCw,
  Sliders,
  Trash2,
  Zap,
} from 'lucide-react';

interface AiPipelineViewProps {
  images: RoadImageRecord[];
  modelStatus: AiModelStatus | null;
  isCheckingStatus: boolean;
  aiSettings: AiInferenceSettings;
  activeBatchJob: BatchJobStatus | null;
  isSubmittingBatch: boolean;
  trainingRuns: TrainingRunStatus[];
  isStartingTraining: boolean;
  aiError: string | null;
  onRefreshStatus: () => void;
  onUpdateSettings: (patch: Partial<AiInferenceSettings>) => void;
  onClearCache: () => void;
  onReloadModels: () => void;
  onStartBatchJob: (scope: 'unlabeled' | 'all') => void;
  onStartTraining: (config: {
    runName: string;
    epochs: number;
    batchSize: number;
    gradAccumSteps: number;
    learningRate: number;
    resolution: number;
    exportOnnxAfterTrain: boolean;
    onlyReviewed: boolean;
  }) => void;
  onDismissError: () => void;
  onGoToAnnotate: () => void;
}

const LICENSE_AUDIT = [
  { name: 'RF-DETR Nano (Code & Weights)', repo: 'roboflow/rf-detr', license: 'Apache-2.0', role: 'Primary 10-class object detector' },
  { name: 'SAM 2.1 Hiera Tiny (Optional)', repo: 'facebookresearch/sam2', license: 'Apache-2.0', role: 'Mask-guided box tightening' },
  { name: 'FastAPI + Uvicorn', repo: 'fastapi/fastapi', license: 'MIT / BSD-3', role: 'Local Python inference & training API' },
  { name: 'OpenCV', repo: 'opencv/opencv', license: 'Apache-2.0', role: 'Image decode, resize, CLAHE & contours' },
  { name: 'PyTorch', repo: 'pytorch/pytorch', license: 'BSD-3-Clause', role: 'CUDA FP16 execution & custom fine-tuning' },
  { name: 'ONNX Runtime', repo: 'microsoft/onnxruntime', license: 'MIT', role: 'Optimized CUDA / DirectML / CPU inference' },
  { name: 'Celery + Redis / Valkey', repo: 'celery / valkey-io', license: 'BSD-3-Clause', role: 'Async background jobs & prediction cache' },
] as const;

export const AiPipelineView: React.FC<AiPipelineViewProps> = ({
  images,
  modelStatus,
  isCheckingStatus,
  aiSettings,
  activeBatchJob,
  isSubmittingBatch,
  trainingRuns,
  isStartingTraining,
  aiError,
  onRefreshStatus,
  onUpdateSettings,
  onClearCache,
  onReloadModels,
  onStartBatchJob,
  onStartTraining,
  onDismissError,
  onGoToAnnotate,
}) => {
  const [runName, setRunName] = useState('indian_adas_rfdetr_nano');
  const [epochs, setEpochs] = useState(15);
  const [batchSize, setBatchSize] = useState(2);
  const [gradAccumSteps, setGradAccumSteps] = useState(4);
  const [learningRate, setLearningRate] = useState(0.0001);
  const [resolution, setResolution] = useState(384);
  const [exportOnnxAfterTrain, setExportOnnxAfterTrain] = useState(true);
  const [onlyReviewed, setOnlyReviewed] = useState(true);

  const counts = useMemo(() => {
    const unlabeled = images.filter((i) => i.status === 'unlabeled').length;
    const labeled = images.filter((i) => i.boxes.length > 0);
    const reviewed = images.filter((i) => i.status === 'reviewed' && i.boxes.length > 0);
    const trainEligible = onlyReviewed ? reviewed : labeled;
    const trainBoxes = trainEligible.reduce((s, i) => s + i.boxes.length, 0);
    return {
      total: images.length,
      unlabeled,
      labeledCount: labeled.length,
      reviewedCount: reviewed.length,
      trainEligibleCount: trainEligible.length,
      trainBoxes,
    };
  }, [images, onlyReviewed]);

  const backendOnline = Boolean(modelStatus?.backendOnline);
  const latestRun = trainingRuns[0] ?? null;

  return (
    <div className="flex-1 overflow-y-auto bg-[#1A1A1A] p-6">
      <div className="max-w-[1360px] mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#333333] pb-4">
          <div>
            <h1 className="text-xl font-semibold text-[#FFFFFF] tracking-tight">
              Open-Source Local AI Pipeline &amp; Custom Training
            </h1>
            <p className="text-xs text-[#B5B5B5] mt-1">
              Zero paid APIs. Runs RF-DETR Nano (Apache-2.0), optional SAM 2.1 Hiera Tiny, OpenCV,
              ONNX Runtime, PyTorch, and Celery + Redis locally on your workstation.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onRefreshStatus}
              disabled={isCheckingStatus}
              className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isCheckingStatus ? 'animate-spin' : ''}`} />
              <span>Refresh Status</span>
            </button>
            <button
              type="button"
              onClick={onGoToAnnotate}
              className="px-3.5 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors whitespace-nowrap"
            >
              Open Annotation Canvas
            </button>
          </div>
        </div>

        {/* Error banner */}
        {aiError && (
          <div className="px-4 py-3 bg-[#3B1212] border border-[#7F1D1D] rounded-md flex items-center justify-between gap-4 text-xs text-[#FECACA]">
            <span>{aiError}</span>
            <button
              type="button"
              onClick={onDismissError}
              className="text-[#FCA5A5] hover:text-white underline whitespace-nowrap shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}

        {/* Offline / Model Loading Notice */}
        {modelStatus && !modelStatus.backendOnline && (
          <div className="bg-[#222222] border border-[#EE6F0C]/60 rounded-md p-4 space-y-2">
            <p className="text-sm font-semibold text-[#FFFFFF]">
              Local FastAPI AI Server Not Connected ({modelStatus.backendUrl || 'http://127.0.0.1:8001'})
            </p>
            <p className="text-xs text-[#B5B5B5] leading-relaxed">
              RoadLabel ADAS never fakes detection results when models are offline. Start the local
              Python backend in VS Code using <span className="font-mono text-[#E6E6E6]">.\start-windows.ps1</span>{' '}
              or <span className="font-mono text-[#E6E6E6]">uvicorn app.main:app --app-dir backend --port 8001</span>,
              then click Refresh Status. Full RTX 2050 4GB setup steps are in{' '}
              <span className="font-mono text-[#E6E6E6]">backend/README_WINDOWS.md</span>.
            </p>
          </div>
        )}

        {/* 4-Column Hardware & Engine Status Strip */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-[#222222] border border-[#333333] rounded-md p-4 space-y-1.5">
            <div className="flex items-center justify-between text-xs text-[#B5B5B5]">
              <span>Primary Detector</span>
              <Cpu className="w-3.5 h-3.5 text-[#EE6F0C]" />
            </div>
            <p className="text-sm font-semibold text-[#FFFFFF] truncate">
              {modelStatus?.detectorModel ?? 'Checking...'}
            </p>
            <p className="text-[11px] font-mono text-[#B5B5B5]">
              {!backendOnline
                ? 'Backend offline'
                : modelStatus?.detectorLoading
                  ? 'Loading model weights...'
                  : modelStatus?.detectorReady
                    ? `Ready · ${modelStatus.activeRuntime}`
                    : modelStatus?.detectorInstalled
                      ? `Installed · ${modelStatus.activeRuntime}`
                      : 'Not installed (pip install rfdetr)'}
            </p>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-4 space-y-1.5">
            <div className="flex items-center justify-between text-xs text-[#B5B5B5]">
              <span>Compute &amp; ONNX</span>
              <Zap className="w-3.5 h-3.5 text-[#F59A1B]" />
            </div>
            <p className="text-sm font-semibold text-[#FFFFFF] truncate">
              {modelStatus?.gpuName
                ? `${modelStatus.gpuName}${modelStatus.gpuVramGb ? ` (${modelStatus.gpuVramGb} GB)` : ''}`
                : backendOnline
                  ? `CPU (${modelStatus?.device.toUpperCase()})`
                  : 'Offline'}
            </p>
            <p className="text-[11px] font-mono text-[#B5B5B5] truncate">
              {modelStatus?.onnxAvailable
                ? `ONNX ready (${modelStatus.onnxProviders[0] || 'CPU'})`
                : 'ONNX not exported yet (PyTorch active)'}
            </p>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-4 space-y-1.5">
            <div className="flex items-center justify-between text-xs text-[#B5B5B5]">
              <span>Optional SAM 2 Refiner</span>
              <Layers className="w-3.5 h-3.5 text-[#38BDF8]" />
            </div>
            <p className="text-sm font-semibold text-[#FFFFFF] truncate">
              {modelStatus?.sam2Installed ? 'SAM 2.1 Hiera Tiny' : 'Not Installed (Optional)'}
            </p>
            <p className="text-[11px] font-mono text-[#B5B5B5]">
              {modelStatus?.sam2Installed
                ? `Apache-2.0 · ${modelStatus.sam2Ready ? 'Loaded' : 'Lazy VRAM-safe'}`
                : 'Install facebookresearch/sam2 to enable'}
            </p>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-4 space-y-1.5">
            <div className="flex items-center justify-between text-xs text-[#B5B5B5]">
              <span>Queue &amp; Cache</span>
              <Database className="w-3.5 h-3.5 text-[#22C55E]" />
            </div>
            <p className="text-sm font-semibold text-[#FFFFFF]">
              {modelStatus?.queueBackend === 'celery_redis'
                ? `Celery + Redis (${modelStatus.celeryWorkersOnline} worker)`
                : `Local ThreadPool (${aiSettings.maxParallelJobs} workers)`}
            </p>
            <p className="text-[11px] font-mono text-[#B5B5B5] tabular-nums">
              Cache: {modelStatus?.cacheEntries ?? 0} predictions ({modelStatus?.cacheBackend ?? 'sqlite_disk'})
            </p>
          </div>
        </div>

        {/* Main 2-Column Configuration & Batch Runner */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left 5 cols: Inference, Runtime & Cache Controls */}
          <section className="lg:col-span-5 bg-[#222222] border border-[#333333] rounded-md p-5 space-y-4">
            <div className="flex items-center justify-between border-b border-[#333333] pb-3">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-[#EE6F0C]" />
                <h2 className="text-sm font-semibold text-[#FFFFFF]">
                  Inference &amp; Concurrency Settings
                </h2>
              </div>
              <span className="text-[11px] font-mono text-[#B5B5B5]">RTX 2050 4GB Safe</span>
            </div>

            <div className="space-y-3.5 text-xs">
              <div>
                <div className="flex items-center justify-between mb-1">
                  <label className="text-[#E6E6E6]">Confidence Threshold</label>
                  <span className="font-mono tabular-nums text-[#F59A1B]">
                    {Math.round(aiSettings.confidenceThreshold * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={aiSettings.confidenceThreshold}
                  onChange={(e) =>
                    onUpdateSettings({ confidenceThreshold: parseFloat(e.target.value) })
                  }
                  className="w-full accent-[#EE6F0C]"
                />
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-[#B5B5B5] mb-1">Execution Runtime</label>
                  <select
                    value={aiSettings.runtime}
                    onChange={(e) =>
                      onUpdateSettings({ runtime: e.target.value as AiRuntimeMode })
                    }
                    className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2.5 py-1.5 text-xs text-[#FFFFFF] focus:outline-none focus:border-[#EE6F0C]"
                  >
                    <option value="auto">Auto (ONNX → PyTorch)</option>
                    <option value="onnx">ONNX Runtime</option>
                    <option value="pytorch">PyTorch (FP16 / CPU)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-[#B5B5B5] mb-1">Parallel Batch Workers</label>
                  <select
                    value={aiSettings.maxParallelJobs}
                    onChange={(e) =>
                      onUpdateSettings({ maxParallelJobs: Number(e.target.value) })
                    }
                    className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2.5 py-1.5 text-xs font-mono text-[#FFFFFF] focus:outline-none focus:border-[#EE6F0C]"
                  >
                    {[1, 2, 3, 4, 6, 8].map((n) => (
                      <option key={n} value={n}>
                        {n} {n === 1 ? 'worker' : 'workers'}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="space-y-2 pt-1 border-t border-[#2E2E2E]">
                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={aiSettings.enhanceLowLight}
                    onChange={(e) => onUpdateSettings({ enhanceLowLight: e.target.checked })}
                    className="mt-0.5 accent-[#EE6F0C]"
                  />
                  <span>
                    <span className="text-[#E6E6E6] font-medium block">
                      OpenCV Low-Light CLAHE Preprocessing
                    </span>
                    <span className="text-[11px] text-[#888888]">
                      Boosts local contrast on night flyovers and heavy monsoon dashcam frames.
                    </span>
                  </span>
                </label>

                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={aiSettings.useSam2Refine}
                    disabled={!modelStatus?.sam2Installed}
                    onChange={(e) => onUpdateSettings({ useSam2Refine: e.target.checked })}
                    className="mt-0.5 accent-[#EE6F0C] disabled:opacity-40"
                  />
                  <span>
                    <span className="text-[#E6E6E6] font-medium block">
                      Auto-Refine Detections with SAM 2.1 Hiera Tiny
                    </span>
                    <span className="text-[11px] text-[#888888]">
                      {modelStatus?.sam2Installed
                        ? 'Tightens RF-DETR boxes using mask contours and unloads VRAM after each frame.'
                        : 'Optional — install facebookresearch/sam2 in backend/.venv to unlock.'}
                    </span>
                  </span>
                </label>

                <label className="flex items-start gap-2.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={aiSettings.bypassCache}
                    onChange={(e) => onUpdateSettings({ bypassCache: e.target.checked })}
                    className="mt-0.5 accent-[#EE6F0C]"
                  />
                  <span>
                    <span className="text-[#E6E6E6] font-medium block">
                      Bypass SHA-256 Prediction Cache
                    </span>
                    <span className="text-[11px] text-[#888888]">
                      Force fresh neural inference instead of reusing cached detections.
                    </span>
                  </span>
                </label>
              </div>

              <div className="flex items-center gap-2 pt-2 border-t border-[#2E2E2E]">
                <button
                  type="button"
                  onClick={onClearCache}
                  disabled={!backendOnline}
                  className="flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#E6E6E6] bg-[#1A1A1A] hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors disabled:opacity-40"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Clear Cache ({modelStatus?.cacheEntries ?? 0})</span>
                </button>
                <button
                  type="button"
                  onClick={onReloadModels}
                  disabled={!backendOnline}
                  className="flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#E6E6E6] bg-[#1A1A1A] hover:bg-[#2C2C2C] border border-[#4A4A4A] rounded transition-colors disabled:opacity-40"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>Reload Weights</span>
                </button>
              </div>
            </div>
          </section>

          {/* Right 7 cols: Async Batch Detection Queue + Class Coverage */}
          <div className="lg:col-span-7 space-y-5">
            <section className="bg-[#222222] border border-[#333333] rounded-md p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#333333] pb-3">
                <div>
                  <h2 className="text-sm font-semibold text-[#FFFFFF]">
                    Asynchronous Batch Pre-Annotation
                  </h2>
                  <p className="text-xs text-[#B5B5B5] mt-0.5">
                    Process multiple road frames concurrently via Celery + Redis or local thread
                    pool with automatic prediction caching.
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => onStartBatchJob('unlabeled')}
                    disabled={!backendOnline || isSubmittingBatch || counts.unlabeled === 0}
                    className="flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-40 rounded transition-colors whitespace-nowrap"
                  >
                    <Play className="w-3.5 h-3.5" />
                    <span>
                      {isSubmittingBatch
                        ? 'Submitting...'
                        : `Detect Unlabeled (${counts.unlabeled})`}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onStartBatchJob('all')}
                    disabled={!backendOnline || isSubmittingBatch || counts.total === 0}
                    className="px-3 py-2 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] disabled:opacity-40 rounded transition-colors whitespace-nowrap"
                  >
                    Re-run All ({counts.total})
                  </button>
                </div>
              </div>

              {activeBatchJob ? (
                <div className="space-y-3">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono text-[#E6E6E6]">
                      Job {activeBatchJob.jobId.slice(0, 8)} ·{' '}
                      <span className="capitalize text-[#F59A1B]">{activeBatchJob.status.replace('_', ' ')}</span>{' '}
                      · {activeBatchJob.queueBackend === 'celery_redis' ? 'Celery + Redis' : `${activeBatchJob.maxWorkers}x Local Workers`}
                    </span>
                    <span className="font-mono tabular-nums text-[#FFFFFF]">
                      {activeBatchJob.completed + activeBatchJob.failed} / {activeBatchJob.total} ({activeBatchJob.progressPct.toFixed(0)}%)
                    </span>
                  </div>

                  <div className="h-2.5 w-full bg-[#1A1A1A] border border-[#333333] rounded-sm overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-[#F59A1B] to-[#FF6F00] transition-all duration-300"
                      style={{ width: `${activeBatchJob.progressPct}%` }}
                    />
                  </div>

                  <div className="max-h-44 overflow-y-auto divide-y divide-[#2C2C2C] bg-[#1A1A1A] border border-[#333333] rounded">
                    {activeBatchJob.results.map((item) => (
                      <div
                        key={item.imageId}
                        className="px-3 py-2 flex items-center justify-between gap-3 text-xs"
                      >
                        <span className="text-[#E6E6E6] truncate">{item.filename}</span>
                        <div className="flex items-center gap-3 font-mono tabular-nums shrink-0 text-[11px]">
                          {item.status === 'completed' ? (
                            <>
                              <span className="text-[#22C55E]">{item.boxes.length} boxes</span>
                              <span className="text-[#B5B5B5]">
                                {item.cached ? 'cached' : `${item.inferenceMs.toFixed(0)} ms`}
                              </span>
                            </>
                          ) : item.status === 'failed' ? (
                            <span className="text-[#F43F5E] truncate max-w-[220px]">
                              {item.error || 'Failed'}
                            </span>
                          ) : (
                            <span className="text-[#F59A1B] capitalize">{item.status}</span>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="text-xs text-[#888888] bg-[#1A1A1A] border border-[#333333] rounded p-4">
                  No batch detection job running. Click <span className="text-[#E6E6E6]">Detect Unlabeled</span>{' '}
                  to run RF-DETR Nano asynchronously across your queue and merge detections directly
                  into your IndexedDB frames.
                </p>
              )}
            </section>

            {/* 10-Class Indian ADAS Coverage Breakdown */}
            <section className="bg-[#222222] border border-[#333333] rounded-md p-5 space-y-3">
              <div className="flex items-baseline justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#FFFFFF]">
                    10-Class Indian ADAS Detection Coverage
                  </h2>
                  <p className="text-xs text-[#B5B5B5] mt-0.5">
                    {modelStatus?.weightsMode === 'custom_10class'
                      ? 'Custom fine-tuned 10-class Indian ADAS RF-DETR Nano weights active across all classes.'
                      : 'Pretrained COCO RF-DETR Nano maps 7/10 classes out of the box. Fine-tune below to detect auto-rickshaw, pothole, and speed breaker natively.'}
                  </p>
                </div>
                <span className="text-xs font-mono text-[#F59A1B] whitespace-nowrap">
                  {modelStatus?.nativeClasses.length ?? 7} / 10 Native
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                {ADAS_CLASSES.map((cls) => {
                  const isNative = modelStatus
                    ? modelStatus.nativeClasses.includes(cls.id)
                    : !['auto-rickshaw', 'pothole', 'speed breaker'].includes(cls.id);
                  return (
                    <div
                      key={cls.id}
                      className="bg-[#1A1A1A] border border-[#333333] rounded px-2.5 py-2 space-y-1"
                    >
                      <div className="flex items-center gap-1.5">
                        <span
                          className="w-2.5 h-2.5 rounded-[2px] shrink-0"
                          style={{ backgroundColor: cls.color }}
                        />
                        <span className="text-[11px] text-[#E6E6E6] truncate">{cls.label}</span>
                      </div>
                      <p
                        className={`text-[10px] font-mono ${
                          isNative ? 'text-[#22C55E]' : 'text-[#F59A1B]'
                        }`}
                      >
                        {isNative ? 'Active' : 'Needs fine-tune'}
                      </p>
                    </div>
                  );
                })}
              </div>
            </section>
          </div>
        </div>

        {/* Custom 10-Class RF-DETR Nano Fine-Tuning Section */}
        <section className="bg-[#222222] border border-[#333333] rounded-md p-5 space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#333333] pb-3">
            <div>
              <h2 className="text-base font-semibold text-[#FFFFFF]">
                Custom RF-DETR Nano Fine-Tuning (Reviewed Indian Road Dataset)
              </h2>
              <p className="text-xs text-[#B5B5B5] mt-1 max-w-3xl">
                Exports your labeled Indian road scenes into a local 10-class COCO dataset, trains
                RF-DETR Nano locally using PyTorch (defaults tuned for NVIDIA RTX 2050 4GB VRAM:
                384px, batch 2, grad-accum 4), exports ONNX, and hot-reloads the detector.
              </p>
            </div>
            <button
              type="button"
              onClick={() =>
                onStartTraining({
                  runName,
                  epochs,
                  batchSize,
                  gradAccumSteps,
                  learningRate,
                  resolution,
                  exportOnnxAfterTrain,
                  onlyReviewed,
                })
              }
              disabled={
                !backendOnline ||
                isStartingTraining ||
                counts.trainEligibleCount < 2 ||
                latestRun?.status === 'running' ||
                latestRun?.status === 'preparing'
              }
              className="flex items-center gap-2 px-4 py-2 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-40 rounded transition-colors whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              <span>
                {isStartingTraining
                  ? 'Preparing Dataset...'
                  : `Train RF-DETR Nano (${counts.trainEligibleCount} frames / ${counts.trainBoxes} boxes)`}
              </span>
            </button>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
            <div className="col-span-2">
              <label className="block text-[#B5B5B5] mb-1">Run Name</label>
              <input
                type="text"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2.5 py-1.5 text-xs font-mono text-[#FFFFFF] focus:outline-none focus:border-[#EE6F0C]"
              />
            </div>
            <div>
              <label className="block text-[#B5B5B5] mb-1">Epochs</label>
              <input
                type="number"
                min={1}
                max={150}
                value={epochs}
                onChange={(e) => setEpochs(Math.max(1, Number(e.target.value)))}
                className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2.5 py-1.5 text-xs font-mono tabular-nums text-[#FFFFFF]"
              />
            </div>
            <div>
              <label className="block text-[#B5B5B5] mb-1">Batch / Grad Accum</label>
              <div className="grid grid-cols-2 gap-1.5">
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={batchSize}
                  onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value)))}
                  title="Micro batch size (2 recommended for 4GB VRAM)"
                  className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2 py-1.5 text-xs font-mono tabular-nums text-[#FFFFFF]"
                />
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={gradAccumSteps}
                  onChange={(e) => setGradAccumSteps(Math.max(1, Number(e.target.value)))}
                  title="Gradient accumulation steps"
                  className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2 py-1.5 text-xs font-mono tabular-nums text-[#FFFFFF]"
                />
              </div>
            </div>
            <div>
              <label className="block text-[#B5B5B5] mb-1">Resolution (px)</label>
              <select
                value={resolution}
                onChange={(e) => setResolution(Number(e.target.value))}
                className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2.5 py-1.5 text-xs font-mono text-[#FFFFFF]"
              >
                <option value={320}>320 (Ultra-low VRAM)</option>
                <option value={384}>384 (RTX 2050 4GB)</option>
                <option value={448}>448 (Balanced)</option>
                <option value={560}>560 (High Detail)</option>
              </select>
            </div>
            <div>
              <label className="block text-[#B5B5B5] mb-1">Learning Rate</label>
              <input
                type="number"
                step={0.00005}
                value={learningRate}
                onChange={(e) => setLearningRate(Number(e.target.value) || 0.0001)}
                className="w-full bg-[#1A1A1A] border border-[#4A4A4A] rounded px-2.5 py-1.5 text-xs font-mono tabular-nums text-[#FFFFFF]"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-6 text-xs text-[#E6E6E6]">
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={onlyReviewed}
                onChange={(e) => setOnlyReviewed(e.target.checked)}
                className="accent-[#EE6F0C]"
              />
              <span>
                Use human-reviewed frames only ({counts.reviewedCount} reviewed vs {counts.labeledCount} total labeled)
              </span>
            </label>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={exportOnnxAfterTrain}
                onChange={(e) => setExportOnnxAfterTrain(e.target.checked)}
                className="accent-[#EE6F0C]"
              />
              <span>Automatically export trained model to ONNX Runtime</span>
            </label>
          </div>

          {latestRun && (
            <div className="bg-[#1A1A1A] border border-[#333333] rounded-md p-4 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-mono text-[#FFFFFF]">
                  {latestRun.runName} ({latestRun.runId}) ·{' '}
                  <span
                    className={
                      latestRun.status === 'completed'
                        ? 'text-[#22C55E]'
                        : latestRun.status === 'failed'
                          ? 'text-[#F43F5E]'
                          : 'text-[#F59A1B]'
                    }
                  >
                    {latestRun.status.toUpperCase()}
                  </span>
                </span>
                <span className="font-mono tabular-nums text-[#B5B5B5]">
                  Epoch {latestRun.currentEpoch}/{latestRun.epochs} · {latestRun.trainImages} train / {latestRun.valImages} val · {latestRun.device}
                </span>
              </div>

              {latestRun.error && (
                <p className="text-xs text-[#FCA5A5] font-mono">{latestRun.error}</p>
              )}

              {latestRun.logsTail.length > 0 && (
                <pre className="text-[11px] font-mono text-[#B5B5B5] bg-[#141414] border border-[#2C2C2C] rounded p-3 max-h-44 overflow-y-auto whitespace-pre-wrap">
                  {latestRun.logsTail.join('\n')}
                </pre>
              )}
            </div>
          )}
        </section>

        {/* Verified Open-Source Licenses Table */}
        <section className="bg-[#222222] border border-[#333333] rounded-md overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#333333]">
            <h2 className="text-sm font-semibold text-[#FFFFFF]">
              Verified Open-Source Stack &amp; License Compliance
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#1C1C1C] text-[#B5B5B5] border-b border-[#333333]">
                <tr>
                  <th className="px-5 py-2.5 font-medium">Component</th>
                  <th className="px-5 py-2.5 font-medium">Repository</th>
                  <th className="px-5 py-2.5 font-medium">License</th>
                  <th className="px-5 py-2.5 font-medium">Pipeline Role</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#2C2C2C]">
                {LICENSE_AUDIT.map((row) => (
                  <tr key={row.name}>
                    <td className="px-5 py-2.5 text-[#FFFFFF] font-medium">{row.name}</td>
                    <td className="px-5 py-2.5 font-mono text-[#B5B5B5]">{row.repo}</td>
                    <td className="px-5 py-2.5 font-mono text-[#22C55E]">{row.license}</td>
                    <td className="px-5 py-2.5 text-[#B5B5B5]">{row.role}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
