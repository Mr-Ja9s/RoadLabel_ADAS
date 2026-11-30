import {
  AiInferenceSettings,
  AiModelStatus,
  BatchJobStatus,
  BoundingBox,
  DetectApiResponse,
  RoadImageRecord,
  TrainingRunStatus,
} from '../types';
import { prepareImageForInference } from './imageUtils';

/**
 * Resolves optional direct FastAPI backend URL for Static Site deployments
 * (where server.ts is not running). When unset (default), all requests go
 * through the same-origin Express proxy at `/api/ai/*`, which forwards to
 * server-side `AI_BACKEND_URL`.
 */
function resolveDirectBackendBase(): string | null {
  const raw = (import.meta.env.VITE_AI_BACKEND_URL as string | undefined)?.trim();
  if (!raw) return null;
  const cleaned = raw.replace(/\/+$/, '');
  try {
    const parsed = new URL(cleaned);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    return parsed.origin + parsed.pathname.replace(/\/+$/, '');
  } catch {
    return null;
  }
}

const DIRECT_BACKEND_BASE = resolveDirectBackendBase();

function buildEndpoint(proxyPath: string, directPath: string): string {
  if (DIRECT_BACKEND_BASE) {
    return `${DIRECT_BACKEND_BASE}${directPath}`;
  }
  return proxyPath;
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit = {},
  timeoutMs = 120000
): Promise<Response> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...init,
      signal: controller.signal,
    });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(
        'AI backend request timed out. If deployed on Render, the service may be waking from cold start or downloading RF-DETR weights on first run — please retry in a few seconds.'
      );
    }
    throw new Error(
      `Unable to reach the RoadLabel AI backend (${DIRECT_BACKEND_BASE ?? 'same-origin /api/ai proxy'}). Check that the FastAPI service is running and AI_BACKEND_URL / CORS_ORIGINS are configured.`
    );
  } finally {
    window.clearTimeout(timer);
  }
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const msg =
      payload && typeof payload === 'object' && 'detail' in payload
        ? String((payload as { detail: unknown }).detail)
        : payload && typeof payload === 'object' && 'error' in payload
          ? String((payload as { error: unknown }).error)
          : `Request failed with HTTP ${response.status}.`;
    throw new Error(msg);
  }
  return payload as T;
}

function buildOfflineStatus(reason: string): AiModelStatus {
  return {
    ok: false,
    backendOnline: false,
    backendUrl: DIRECT_BACKEND_BASE ?? '/api/ai',
    detectorModel: 'RF-DETR Nano (Offline)',
    detectorLicense: 'Apache-2.0 (Code & Weights)',
    detectorReady: false,
    detectorLoading: false,
    detectorInstalled: false,
    detectorError: reason,
    weightsMode: 'coco_pretrained',
    customWeightsPath: null,
    onnxAvailable: false,
    onnxModelPath: null,
    onnxProviders: [],
    activeRuntime: 'offline',
    device: 'offline',
    gpuName: null,
    gpuVramGb: null,
    fp16Enabled: false,
    sam2Installed: false,
    sam2Ready: false,
    sam2ModelId: 'facebook/sam2.1-hiera-tiny',
    sam2License: 'Apache-2.0',
    sam2Error: null,
    redisConnected: false,
    celeryWorkersOnline: 0,
    queueBackend: 'local_threadpool',
    maxParallelJobs: 2,
    cacheBackend: 'sqlite_disk',
    cacheEntries: 0,
    nativeClasses: [
      'pedestrian',
      'car',
      'two-wheeler',
      'bus/truck',
      'animal',
      'traffic sign',
      'traffic light',
    ],
    customFinetuneClasses: ['auto-rickshaw', 'pothole', 'speed breaker'],
  };
}

export async function fetchAiModelStatus(): Promise<AiModelStatus> {
  const url = buildEndpoint('/api/ai/status', '/models/status');
  try {
    const resp = await fetchWithTimeout(url, { method: 'GET' }, 15000);
    const data = await parseJsonOrThrow<AiModelStatus>(resp);
    if (DIRECT_BACKEND_BASE) {
      return {
        ...data,
        backendOnline: true,
        backendUrl: DIRECT_BACKEND_BASE,
      };
    }
    return data;
  } catch (err: unknown) {
    const reason =
      err instanceof Error
        ? err.message
        : 'FastAPI AI backend is currently unreachable.';
    return buildOfflineStatus(reason);
  }
}

export async function detectImageLocal(
  image: RoadImageRecord,
  settings: AiInferenceSettings
): Promise<DetectApiResponse> {
  const { base64, mimeType } = await prepareImageForInference(image.blob);
  const url = buildEndpoint('/api/ai/detect', '/detect');
  const resp = await fetchWithTimeout(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageId: image.id,
        imageBase64: base64,
        mimeType,
        confidenceThreshold: settings.confidenceThreshold,
        runtime: settings.runtime,
        useSam2Refine: settings.useSam2Refine,
        enhanceLowLight: settings.enhanceLowLight,
        bypassCache: settings.bypassCache,
      }),
    },
    180000
  );
  return parseJsonOrThrow<DetectApiResponse>(resp);
}

/**
 * Multipart form-data detection helper backed by FastAPI `POST /detect/upload`.
 * Useful when sending raw image files directly without base64 encoding.
 */
export async function detectImageUpload(
  file: File | Blob,
  settings: AiInferenceSettings,
  filename = 'road_scene.jpg'
): Promise<DetectApiResponse> {
  const form = new FormData();
  form.append('file', file, filename);
  form.append('confidenceThreshold', String(settings.confidenceThreshold));
  form.append('runtime', settings.runtime);
  form.append('useSam2Refine', String(settings.useSam2Refine));
  form.append('enhanceLowLight', String(settings.enhanceLowLight));
  form.append('bypassCache', String(settings.bypassCache));

  const url = buildEndpoint('/api/ai/detect/upload', '/detect/upload');
  const resp = await fetchWithTimeout(
    url,
    {
      method: 'POST',
      body: form,
    },
    180000
  );
  return parseJsonOrThrow<DetectApiResponse>(resp);
}

export interface Sam2RefinedBoxResponse {
  boxes: Array<{
    id?: string;
    x: number;
    y: number;
    width: number;
    height: number;
    maskScore: number;
    polygon: number[][];
  }>;
  model: string;
  device: string;
  inferenceMs: number;
}

export async function refineBoxesWithSam2(
  image: RoadImageRecord,
  boxes: BoundingBox[]
): Promise<Sam2RefinedBoxResponse> {
  const { base64 } = await prepareImageForInference(image.blob);
  const url = buildEndpoint('/api/ai/refine-sam2', '/refine/sam2');
  const resp = await fetchWithTimeout(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        imageBase64: base64,
        boxes: boxes.map((b) => ({
          id: b.id,
          x: b.x,
          y: b.y,
          width: b.width,
          height: b.height,
        })),
      }),
    },
    180000
  );
  return parseJsonOrThrow<Sam2RefinedBoxResponse>(resp);
}

export async function submitBatchDetectionJob(
  images: RoadImageRecord[],
  settings: AiInferenceSettings
): Promise<BatchJobStatus> {
  const items = [];
  for (const img of images) {
    const { base64 } = await prepareImageForInference(img.blob);
    items.push({
      imageId: img.id,
      filename: img.filename,
      imageBase64: base64,
    });
  }

  const url = buildEndpoint('/api/ai/jobs/batch', '/jobs/batch');
  const resp = await fetchWithTimeout(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        items,
        confidenceThreshold: settings.confidenceThreshold,
        runtime: settings.runtime,
        useSam2Refine: settings.useSam2Refine,
        enhanceLowLight: settings.enhanceLowLight,
        bypassCache: settings.bypassCache,
        maxWorkers: settings.maxParallelJobs,
      }),
    },
    60000
  );
  return parseJsonOrThrow<BatchJobStatus>(resp);
}

export async function fetchBatchJobStatus(jobId: string): Promise<BatchJobStatus> {
  const encoded = encodeURIComponent(jobId);
  const url = buildEndpoint(`/api/ai/jobs/${encoded}`, `/jobs/${encoded}`);
  const resp = await fetchWithTimeout(url, { method: 'GET' }, 15000);
  return parseJsonOrThrow<BatchJobStatus>(resp);
}

export async function clearAiPredictionCache(): Promise<{ ok: boolean; clearedEntries: number }> {
  const url = buildEndpoint('/api/ai/cache/clear', '/cache/clear');
  const resp = await fetchWithTimeout(url, { method: 'POST' }, 15000);
  return parseJsonOrThrow<{ ok: boolean; clearedEntries: number }>(resp);
}

export async function reloadAiModels(): Promise<{ ok: boolean }> {
  const url = buildEndpoint('/api/ai/models/reload', '/models/reload');
  const resp = await fetchWithTimeout(url, { method: 'POST' }, 30000);
  return parseJsonOrThrow<{ ok: boolean }>(resp);
}

export interface StartCustomTrainingPayload {
  runName: string;
  epochs: number;
  batchSize: number;
  gradAccumSteps: number;
  learningRate: number;
  resolution: number;
  exportOnnxAfterTrain: boolean;
  images: RoadImageRecord[];
}

export async function startCustomTraining(
  payload: StartCustomTrainingPayload
): Promise<TrainingRunStatus> {
  const encodedImages = [];
  for (const img of payload.images) {
    if (img.boxes.length === 0) continue;
    const { base64 } = await prepareImageForInference(img.blob);
    encodedImages.push({
      filename: img.filename,
      width: img.width,
      height: img.height,
      imageBase64: base64,
      boxes: img.boxes.map((b) => ({
        classId: b.classId,
        x: b.x,
        y: b.y,
        width: b.width,
        height: b.height,
      })),
    });
  }

  const url = buildEndpoint('/api/ai/train/start', '/train/start');
  const resp = await fetchWithTimeout(
    url,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        runName: payload.runName,
        epochs: payload.epochs,
        batchSize: payload.batchSize,
        gradAccumSteps: payload.gradAccumSteps,
        learningRate: payload.learningRate,
        resolution: payload.resolution,
        exportOnnxAfterTrain: payload.exportOnnxAfterTrain,
        images: encodedImages,
      }),
    },
    180000
  );
  return parseJsonOrThrow<TrainingRunStatus>(resp);
}

export async function fetchTrainingRuns(): Promise<TrainingRunStatus[]> {
  const url = buildEndpoint('/api/ai/train/runs', '/train/runs');
  const resp = await fetchWithTimeout(url, { method: 'GET' }, 15000);
  return parseJsonOrThrow<TrainingRunStatus[]>(resp);
}

export async function fetchTrainingRun(runId: string): Promise<TrainingRunStatus> {
  const encoded = encodeURIComponent(runId);
  const url = buildEndpoint(`/api/ai/train/${encoded}`, `/train/${encoded}`);
  const resp = await fetchWithTimeout(url, { method: 'GET' }, 15000);
  return parseJsonOrThrow<TrainingRunStatus>(resp);
}
