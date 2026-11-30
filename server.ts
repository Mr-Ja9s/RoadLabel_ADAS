import 'dotenv/config';
import express, { Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

const IS_PRODUCTION = process.env.NODE_ENV === 'production';

function resolveBackendBaseUrl(): string {
  const fallback = 'http://127.0.0.1:8001';
  const raw = (process.env.AI_BACKEND_URL || fallback).trim().replace(/\/+$/, '');
  if (!raw) return fallback;

  // Render Blueprint `fromService` with `property: hostport` injects `service-name:10000`
  // without a scheme. Normalize safe host[:port] strings to http:// for internal routing.
  const candidate = /^[a-zA-Z0-9.-]+(?::\d{1,5})?$/.test(raw) ? `http://${raw}` : raw;

  try {
    const parsed = new URL(candidate);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return fallback;
    }
    return parsed.origin + parsed.pathname.replace(/\/+$/, '');
  } catch {
    return fallback;
  }
}

const AI_BACKEND_URL = resolveBackendBaseUrl();
const SAFE_JOB_ID_RE = /^[a-f0-9-]{8,64}$/;
const SAFE_RUN_ID_RE = /^[a-f0-9]{8,32}$/;

function buildOfflineHint(): string {
  if (IS_PRODUCTION) {
    return `AI backend is unreachable at ${AI_BACKEND_URL}. Verify that the FastAPI service is running, AI_BACKEND_URL is configured correctly, and wait a few seconds if the Render service is waking from cold start.`;
  }
  return `Local open-source AI backend is unreachable at ${AI_BACKEND_URL}. Start FastAPI (uvicorn app.main:app --app-dir backend --port 8001) or run start-windows.ps1.`;
}

async function proxyToAiBackend(
  backendPath: string,
  options: { method: 'GET' | 'POST'; body?: unknown; timeoutMs?: number },
  res: Response
): Promise<void> {
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs ?? 120000;
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${AI_BACKEND_URL}${backendPath}`, {
      method: options.method,
      headers: options.body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      signal: controller.signal,
    });

    const text = await response.text();
    let parsed: unknown = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      parsed = { error: text || `AI backend returned HTTP ${response.status}` };
    }

    if (!response.ok) {
      const detail =
        parsed && typeof parsed === 'object' && 'detail' in parsed
          ? String((parsed as { detail: unknown }).detail)
          : parsed && typeof parsed === 'object' && 'error' in parsed
            ? String((parsed as { error: unknown }).error)
            : `AI backend failed with HTTP ${response.status}.`;
      res.status(response.status).json({ error: detail });
      return;
    }

    res.status(response.status).json(parsed);
  } catch (err: unknown) {
    const isAbort = err instanceof Error && err.name === 'AbortError';
    const message = isAbort
      ? 'AI backend timed out while running model inference. Check model download, Render cold start, or GPU/CPU load.'
      : buildOfflineHint();
    res.status(503).json({
      error: message,
      backendOffline: true,
      backendUrl: AI_BACKEND_URL,
    });
  } finally {
    clearTimeout(timer);
  }
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '120mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      ok: true,
      aiPipeline: 'open-source-rfdetr',
      aiBackendUrl: AI_BACKEND_URL,
    });
  });

  app.get('/api/ai/health', async (_req: Request, res: Response) => {
    await proxyToAiBackend('/health', { method: 'GET', timeoutMs: IS_PRODUCTION ? 10000 : 4000 }, res);
  });

  // Forward multipart/form-data image uploads directly to FastAPI POST /detect/upload
  app.post('/api/ai/detect/upload', async (req: Request, res: Response) => {
    const contentType = req.headers['content-type'];
    if (!contentType || !contentType.includes('multipart/form-data')) {
      res.status(400).json({ error: 'Expected multipart/form-data payload.' });
      return;
    }

    const chunks: Buffer[] = [];
    let totalBytes = 0;
    const maxBytes = 25 * 1024 * 1024;
    try {
      for await (const chunk of req) {
        const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
        totalBytes += buf.length;
        if (totalBytes > maxBytes) {
          res.status(413).json({ error: 'Uploaded multipart payload exceeds 25 MB limit.' });
          return;
        }
        chunks.push(buf);
      }
    } catch {
      res.status(400).json({ error: 'Failed to read upload stream.' });
      return;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 180000);
    try {
      const response = await fetch(`${AI_BACKEND_URL}/detect/upload`, {
        method: 'POST',
        headers: { 'Content-Type': contentType },
        body: Buffer.concat(chunks),
        signal: controller.signal,
      });
      const text = await response.text();
      let parsed: unknown = null;
      try {
        parsed = text ? JSON.parse(text) : null;
      } catch {
        parsed = { error: text || `AI backend returned HTTP ${response.status}` };
      }
      if (!response.ok) {
        const detail =
          parsed && typeof parsed === 'object' && 'detail' in parsed
            ? String((parsed as { detail: unknown }).detail)
            : `AI backend failed with HTTP ${response.status}.`;
        res.status(response.status).json({ error: detail });
        return;
      }
      res.status(response.status).json(parsed);
    } catch (err: unknown) {
      const isAbort = err instanceof Error && err.name === 'AbortError';
      res.status(503).json({
        error: isAbort
          ? 'AI backend timed out during multipart detection.'
          : buildOfflineHint(),
        backendOffline: true,
        backendUrl: AI_BACKEND_URL,
      });
    } finally {
      clearTimeout(timer);
    }
  });

  // Model & runtime telemetry from FastAPI server
  app.get('/api/ai/status', async (_req: Request, res: Response) => {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), IS_PRODUCTION ? 10000 : 4000);
    try {
      const response = await fetch(`${AI_BACKEND_URL}/models/status`, {
        signal: controller.signal,
      });
      const data = await response.json().catch(() => null);
      if (!response.ok || !data || typeof data.detectorModel !== 'string') {
        throw new Error(`Unexpected response from ${AI_BACKEND_URL}/models/status`);
      }
      res.status(200).json({
        ...data,
        backendOnline: true,
        backendUrl: AI_BACKEND_URL,
      });
    } catch {
      res.status(200).json({
        ok: false,
        backendOnline: false,
        backendUrl: AI_BACKEND_URL,
        detectorModel: 'RF-DETR Nano (Offline)',
        detectorLicense: 'Apache-2.0 (Code & Weights)',
        detectorReady: false,
        detectorLoading: false,
        detectorInstalled: false,
        detectorError: buildOfflineHint(),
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
      });
    } finally {
      clearTimeout(timer);
    }
  });

  // Primary local RF-DETR Nano detection route (+ backward-compatible /api/pre-annotate alias)
  const handleDetectProxy = async (req: Request, res: Response) => {
    const {
      imageBase64,
      mimeType,
      confidenceThreshold,
      runtime,
      useSam2Refine,
      enhanceLowLight,
      bypassCache,
      imageId,
    } = req.body ?? {};

    if (typeof imageBase64 !== 'string' || !imageBase64.trim()) {
      res.status(400).json({ error: 'Missing imageBase64 payload.' });
      return;
    }

    await proxyToAiBackend(
      '/detect',
      {
        method: 'POST',
        body: {
          imageBase64,
          mimeType: typeof mimeType === 'string' ? mimeType : 'image/jpeg',
          confidenceThreshold:
            typeof confidenceThreshold === 'number' && Number.isFinite(confidenceThreshold)
              ? Math.max(0.05, Math.min(0.95, confidenceThreshold))
              : 0.35,
          runtime:
            runtime === 'onnx' || runtime === 'pytorch' || runtime === 'auto' ? runtime : 'auto',
          useSam2Refine: Boolean(useSam2Refine),
          enhanceLowLight: Boolean(enhanceLowLight),
          bypassCache: Boolean(bypassCache),
          imageId: typeof imageId === 'string' ? imageId.slice(0, 128) : undefined,
        },
        timeoutMs: 180000,
      },
      res
    );
  };

  app.post('/api/ai/detect', handleDetectProxy);
  app.post('/api/pre-annotate', handleDetectProxy);

  // Optional SAM 2.1 annotation refinement
  app.post('/api/ai/refine-sam2', async (req: Request, res: Response) => {
    const { imageBase64, boxes } = req.body ?? {};
    if (typeof imageBase64 !== 'string' || !Array.isArray(boxes) || boxes.length === 0) {
      res.status(400).json({ error: 'Missing imageBase64 or boxes array for SAM 2 refinement.' });
      return;
    }
    await proxyToAiBackend(
      '/refine/sam2',
      { method: 'POST', body: { imageBase64, boxes }, timeoutMs: 180000 },
      res
    );
  });

  // Async batch detection jobs (Celery + Redis or bounded local thread pool)
  app.post('/api/ai/jobs/batch', async (req: Request, res: Response) => {
    await proxyToAiBackend('/jobs/batch', { method: 'POST', body: req.body, timeoutMs: 60000 }, res);
  });

  app.get('/api/ai/jobs/:jobId', async (req: Request, res: Response) => {
    const jobId = String(req.params.jobId || '');
    if (!SAFE_JOB_ID_RE.test(jobId)) {
      res.status(400).json({ error: 'Invalid job identifier format.' });
      return;
    }
    await proxyToAiBackend(`/jobs/${encodeURIComponent(jobId)}`, { method: 'GET', timeoutMs: 15000 }, res);
  });

  // Cache & model reload controls
  app.post('/api/ai/cache/clear', async (_req: Request, res: Response) => {
    await proxyToAiBackend('/cache/clear', { method: 'POST', timeoutMs: 10000 }, res);
  });

  app.post('/api/ai/models/reload', async (_req: Request, res: Response) => {
    await proxyToAiBackend('/models/reload', { method: 'POST', timeoutMs: 20000 }, res);
  });

  // Custom RF-DETR Nano 10-class training endpoints
  app.post('/api/ai/train/start', async (req: Request, res: Response) => {
    await proxyToAiBackend('/train/start', { method: 'POST', body: req.body, timeoutMs: 120000 }, res);
  });

  app.get('/api/ai/train/runs', async (_req: Request, res: Response) => {
    await proxyToAiBackend('/train/runs', { method: 'GET', timeoutMs: 10000 }, res);
  });

  app.get('/api/ai/train/:runId', async (req: Request, res: Response) => {
    const runId = String(req.params.runId || '');
    if (!SAFE_RUN_ID_RE.test(runId)) {
      res.status(400).json({ error: 'Invalid training run identifier format.' });
      return;
    }
    await proxyToAiBackend(`/train/${encodeURIComponent(runId)}`, { method: 'GET', timeoutMs: 15000 }, res);
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(
      `RoadLabel ADAS web server listening on http://0.0.0.0:${PORT} (AI backend proxy -> ${AI_BACKEND_URL})`
    );
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
