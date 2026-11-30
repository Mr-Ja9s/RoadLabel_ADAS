import 'dotenv/config';
import express, { Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type, ThinkingLevel } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const ALLOWED_CLASSES = [
  'pedestrian',
  'car',
  'two-wheeler',
  'auto-rickshaw',
  'bus/truck',
  'animal',
  'traffic sign',
  'traffic light',
  'pothole',
  'speed breaker',
] as const;

type ADAClass = (typeof ALLOWED_CLASSES)[number];

const CLASS_ALIAS_MAP: Record<string, ADAClass> = {
  pedestrian: 'pedestrian',
  person: 'pedestrian',
  walker: 'pedestrian',
  human: 'pedestrian',
  car: 'car',
  sedan: 'car',
  suv: 'car',
  hatchback: 'car',
  van: 'car',
  taxi: 'car',
  'two-wheeler': 'two-wheeler',
  'two wheeler': 'two-wheeler',
  twowheeler: 'two-wheeler',
  motorcycle: 'two-wheeler',
  motorbike: 'two-wheeler',
  scooter: 'two-wheeler',
  bike: 'two-wheeler',
  bicycle: 'two-wheeler',
  moped: 'two-wheeler',
  'auto-rickshaw': 'auto-rickshaw',
  'auto rickshaw': 'auto-rickshaw',
  autorickshaw: 'auto-rickshaw',
  auto: 'auto-rickshaw',
  rickshaw: 'auto-rickshaw',
  tuk: 'auto-rickshaw',
  'tuk-tuk': 'auto-rickshaw',
  'bus/truck': 'bus/truck',
  bus: 'bus/truck',
  truck: 'bus/truck',
  lorry: 'bus/truck',
  tempo: 'bus/truck',
  'heavy vehicle': 'bus/truck',
  animal: 'animal',
  cow: 'animal',
  cattle: 'animal',
  dog: 'animal',
  goat: 'animal',
  buffalo: 'animal',
  'traffic sign': 'traffic sign',
  'traffic-sign': 'traffic sign',
  'road sign': 'traffic sign',
  sign: 'traffic sign',
  signboard: 'traffic sign',
  'traffic light': 'traffic light',
  'traffic-light': 'traffic light',
  'traffic signal': 'traffic light',
  signal: 'traffic light',
  pothole: 'pothole',
  'pot hole': 'pothole',
  'road damage': 'pothole',
  'speed breaker': 'speed breaker',
  'speed-breaker': 'speed breaker',
  'speed bump': 'speed breaker',
  'speed-bump': 'speed breaker',
  bump: 'speed breaker',
  rumble: 'speed breaker',
};

function normalizeClass(raw: unknown): ADAClass | null {
  if (typeof raw !== 'string') return null;
  const key = raw.trim().toLowerCase();
  if ((ALLOWED_CLASSES as readonly string[]).includes(key)) {
    return key as ADAClass;
  }
  if (CLASS_ALIAS_MAP[key]) {
    return CLASS_ALIAS_MAP[key];
  }
  for (const [alias, canonical] of Object.entries(CLASS_ALIAS_MAP)) {
    if (key.includes(alias)) return canonical;
  }
  return null;
}

interface RawBox {
  class?: unknown;
  label?: unknown;
  x?: unknown;
  y?: unknown;
  width?: unknown;
  height?: unknown;
  confidence?: unknown;
}

interface SanitizedBox {
  class: ADAClass;
  x: number;
  y: number;
  width: number;
  height: number;
  confidence: number;
}

function sanitizeBoxes(parsed: unknown): SanitizedBox[] {
  const arr: RawBox[] = Array.isArray(parsed)
    ? parsed
    : parsed && typeof parsed === 'object' && Array.isArray((parsed as { boxes?: unknown }).boxes)
      ? ((parsed as { boxes: RawBox[] }).boxes)
      : [];

  if (!arr.length) return [];

  // Detect if model accidentally returned 0..1000 scale instead of 0..1
  let maxCoord = 0;
  for (const item of arr) {
    const nums = [Number(item.x), Number(item.y), Number(item.width), Number(item.height)].filter(
      (n) => Number.isFinite(n)
    );
    for (const n of nums) {
      if (n > maxCoord) maxCoord = n;
    }
  }
  const scale = maxCoord > 1.5 ? 1000 : 1;

  const result: SanitizedBox[] = [];
  for (const item of arr) {
    const cls = normalizeClass(item.class ?? item.label);
    if (!cls) continue;

    let x = Number(item.x) / scale;
    let y = Number(item.y) / scale;
    let width = Number(item.width) / scale;
    let height = Number(item.height) / scale;

    if (![x, y, width, height].every((v) => Number.isFinite(v))) continue;

    // Clamp to [0, 1]
    x = Math.max(0, Math.min(0.995, x));
    y = Math.max(0, Math.min(0.995, y));
    width = Math.max(0, Math.min(1 - x, width));
    height = Math.max(0, Math.min(1 - y, height));

    if (width < 0.008 || height < 0.008) continue;

    const rawConf = Number(item.confidence);
    const confidence = Number.isFinite(rawConf)
      ? Math.max(0.1, Math.min(1, rawConf > 1 ? rawConf / 100 : rawConf))
      : 0.85;

    result.push({
      class: cls,
      x: Number(x.toFixed(5)),
      y: Number(y.toFixed(5)),
      width: Number(width.toFixed(5)),
      height: Number(height.toFixed(5)),
      confidence: Number(confidence.toFixed(3)),
    });
  }

  return result;
}

function extractJsonSafely(text: string): unknown {
  const trimmed = text.trim();
  if (!trimmed) throw new Error('Empty response from Gemini model.');

  // Direct parse attempt
  try {
    return JSON.parse(trimmed);
  } catch {
    // Strip markdown fences if present
    const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
    if (fenceMatch?.[1]) {
      return JSON.parse(fenceMatch[1].trim());
    }
    // Extract outermost JSON object or array
    const firstBrace = trimmed.indexOf('{');
    const firstBracket = trimmed.indexOf('[');
    const start =
      firstBrace === -1
        ? firstBracket
        : firstBracket === -1
          ? firstBrace
          : Math.min(firstBrace, firstBracket);
    if (start !== -1) {
      const lastBrace = trimmed.lastIndexOf('}');
      const lastBracket = trimmed.lastIndexOf(']');
      const end = Math.max(lastBrace, lastBracket);
      if (end > start) {
        return JSON.parse(trimmed.slice(start, end + 1));
      }
    }
    throw new Error('Model returned malformed JSON that could not be parsed.');
  }
}

async function callGeminiWithRetry<T>(fn: () => Promise<T>, maxAttempts = 3): Promise<T> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err: unknown) {
      lastError = err;
      const status = (err as { status?: number })?.status;
      const isRetryable = status === 429 || status === 500 || status === 503 || status === 504;
      if (!isRetryable || attempt === maxAttempts) {
        throw err;
      }
      const delayMs = 600 * Math.pow(2, attempt - 1);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  throw lastError;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true });
  });

  app.post('/api/pre-annotate', async (req: Request, res: Response) => {
    try {
      const apiKey = process.env.GEMINI_API_KEY;
      if (!apiKey) {
        res.status(503).json({
          error:
            'GEMINI_API_KEY is not configured on the server. Please add it in Settings > Secrets.',
        });
        return;
      }

      const { imageBase64, mimeType, guidelinesSummary } = req.body ?? {};
      if (typeof imageBase64 !== 'string' || !imageBase64.trim()) {
        res.status(400).json({ error: 'Missing imageBase64 payload.' });
        return;
      }

      const safeMime =
        typeof mimeType === 'string' && /^image\/(jpeg|jpg|png|webp)$/i.test(mimeType)
          ? mimeType === 'image/jpg'
            ? 'image/jpeg'
            : mimeType
          : 'image/jpeg';

      // Strip data URL prefix if accidentally sent
      const pureBase64 = imageBase64.includes(',')
        ? imageBase64.slice(imageBase64.indexOf(',') + 1)
        : imageBase64;

      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      const prompt = [
        'You are an automotive ADAS perception annotator labeling Indian road scenes.',
        'Detect every clearly visible object belonging ONLY to these 10 exact classes:',
        ALLOWED_CLASSES.join(', '),
        '',
        'Coordinate format rules (CRITICAL):',
        '- Return normalized floating-point coordinates strictly between 0.0 and 1.0 relative to full image width and height.',
        '- x = normalized left edge of the box (0.0 is left image border, 1.0 is right image border).',
        '- y = normalized top edge of the box (0.0 is top image border, 1.0 is bottom image border).',
        '- width = normalized box width (0.0 to 1.0).',
        '- height = normalized box height (0.0 to 1.0).',
        '- Keep boxes tight around the visible object boundary.',
        '- Include rider + motorcycle/scooter together as a single "two-wheeler" box.',
        '- Label Indian 3-wheeled green/yellow or black/yellow autorickshaws as "auto-rickshaw".',
        '- Label cows, dogs, cattle, or goats on/near the road as "animal".',
        '- Label road surface potholes as "pothole" and speed bumps / speed humps as "speed breaker".',
        '- Do not invent objects that are not clearly visible. Do not label ego-vehicle hood or windshield reflections.',
        typeof guidelinesSummary === 'string' && guidelinesSummary.trim()
          ? `\nAdditional team guidelines:\n${guidelinesSummary.trim().slice(0, 600)}`
          : '',
      ].join('\n');

      const response = await callGeminiWithRetry(() =>
        ai.models.generateContent({
          model: 'gemini-4-hydrogen',
          contents: {
            parts: [
              {
                inlineData: {
                  mimeType: safeMime,
                  data: pureBase64,
                },
              },
              { text: prompt },
            ],
          },
          config: {
            thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                boxes: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      class: {
                        type: Type.STRING,
                        description:
                          'Exact class name: pedestrian, car, two-wheeler, auto-rickshaw, bus/truck, animal, traffic sign, traffic light, pothole, or speed breaker.',
                      },
                      x: {
                        type: Type.NUMBER,
                        description: 'Normalized left edge (0.0 to 1.0).',
                      },
                      y: {
                        type: Type.NUMBER,
                        description: 'Normalized top edge (0.0 to 1.0).',
                      },
                      width: {
                        type: Type.NUMBER,
                        description: 'Normalized width (0.0 to 1.0).',
                      },
                      height: {
                        type: Type.NUMBER,
                        description: 'Normalized height (0.0 to 1.0).',
                      },
                      confidence: {
                        type: Type.NUMBER,
                        description: 'Detection confidence between 0.0 and 1.0.',
                      },
                    },
                    required: ['class', 'x', 'y', 'width', 'height'],
                  },
                },
              },
              required: ['boxes'],
            },
          },
        })
      );

      const rawText = response.text ?? '';
      let parsed: unknown;
      try {
        parsed = extractJsonSafely(rawText);
      } catch (parseErr: unknown) {
        res.status(502).json({
          error:
            parseErr instanceof Error
              ? `Invalid JSON from Gemini: ${parseErr.message}`
              : 'Invalid JSON returned by Gemini.',
          rawPreview: rawText.slice(0, 240),
        });
        return;
      }

      const boxes = sanitizeBoxes(parsed);
      res.json({
        boxes,
        model: 'gemini-4-hydrogen',
      });
    } catch (err: unknown) {
      const status = (err as { status?: number })?.status;
      const message = err instanceof Error ? err.message : 'Unexpected server error calling Gemini.';

      if (status === 400 || status === 403 || message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED')) {
        res.status(403).json({
          error:
            'Gemini API authentication failed. Please verify your API key in Settings > Secrets.',
        });
        return;
      }
      if (status === 429 || message.includes('RESOURCE_EXHAUSTED')) {
        res.status(429).json({
          error:
            'Gemini API rate limit or quota exceeded. Please wait a moment and retry, or check your API quota in Settings > Secrets.',
        });
        return;
      }

      res.status(500).json({
        error: `Gemini pre-annotation failed: ${message}`,
      });
    }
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
    console.log(`RoadLabel ADAS server listening on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
