import { RoadImageRecord, WeatherCondition } from '../types';

const MAX_STORED_EDGE = 2400;
const THUMB_WIDTH = 220;

export function generateId(prefix = 'id'): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function loadImageElement(blob: Blob): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode image file. Ensure it is a valid JPG or PNG.'));
    };
    img.src = url;
  });
}

function canvasToBlob(canvas: HTMLCanvasElement, mimeType: string, quality: number): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error('Canvas encoding failed.'));
      },
      mimeType,
      quality
    );
  });
}

/**
 * Safely processes uploaded JPG/PNG files, downscaling extreme resolutions (>2400px)
 * so large camera images never crash browser memory or IndexedDB, while generating
 * a compact sidebar thumbnail.
 */
export async function processImageBlob(
  rawBlob: Blob,
  filename: string,
  initialMetadata?: { latitude: string; longitude: string; condition: WeatherCondition }
): Promise<RoadImageRecord> {
  const img = await loadImageElement(rawBlob);
  const origW = img.naturalWidth || img.width;
  const origH = img.naturalHeight || img.height;

  if (!origW || !origH) {
    throw new Error(`Invalid image dimensions for "${filename}".`);
  }

  let storedBlob = rawBlob;
  let storedW = origW;
  let storedH = origH;
  const mimeType = rawBlob.type === 'image/png' ? 'image/png' : 'image/jpeg';

  const longestEdge = Math.max(origW, origH);
  if (longestEdge > MAX_STORED_EDGE || rawBlob.size > 8 * 1024 * 1024) {
    const ratio = Math.min(1, MAX_STORED_EDGE / longestEdge);
    storedW = Math.round(origW * ratio);
    storedH = Math.round(origH * ratio);
    const resizeCanvas = document.createElement('canvas');
    resizeCanvas.width = storedW;
    resizeCanvas.height = storedH;
    const ctx = resizeCanvas.getContext('2d');
    if (ctx) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, storedW, storedH);
      storedBlob = await canvasToBlob(resizeCanvas, 'image/jpeg', 0.9);
    }
  }

  // Generate lightweight thumbnail for sidebar
  const thumbRatio = Math.min(1, THUMB_WIDTH / storedW);
  const thumbW = Math.max(1, Math.round(storedW * thumbRatio));
  const thumbH = Math.max(1, Math.round(storedH * thumbRatio));
  const thumbCanvas = document.createElement('canvas');
  thumbCanvas.width = thumbW;
  thumbCanvas.height = thumbH;
  const tCtx = thumbCanvas.getContext('2d');
  let thumbnailDataUrl = '';
  if (tCtx) {
    tCtx.drawImage(img, 0, 0, thumbW, thumbH);
    thumbnailDataUrl = thumbCanvas.toDataURL('image/jpeg', 0.72);
  }

  const now = Date.now();
  return {
    id: generateId('img'),
    filename,
    width: storedW,
    height: storedH,
    mimeType: storedBlob.type || mimeType,
    blob: storedBlob,
    thumbnailDataUrl,
    status: 'unlabeled',
    boxes: [],
    metadata: initialMetadata ?? {
      latitude: '',
      longitude: '',
      condition: 'day',
    },
    timeSpentSec: 0,
    usedGemini: false,
    deletedAiCount: 0,
    qaSelected: false,
    qaPass2Boxes: [],
    qaCompleted: false,
    createdAt: now,
    updatedAt: now,
  };
}

const MAX_INFERENCE_EDGE = 1280;

/**
 * Downscales & JPEG-compresses an image before sending to the local FastAPI AI backend
 * (RF-DETR Nano + optional SAM 2) so even very large camera captures transfer swiftly.
 * Normalized [0..1] coordinates map back identically to the stored image.
 */
export async function prepareImageForInference(blob: Blob): Promise<{ base64: string; mimeType: string }> {
  const img = await loadImageElement(blob);
  const w = img.naturalWidth || img.width;
  const h = img.naturalHeight || img.height;
  const longest = Math.max(w, h);
  const ratio = Math.min(1, MAX_INFERENCE_EDGE / longest);
  const outW = Math.max(1, Math.round(w * ratio));
  const outH = Math.max(1, Math.round(h * ratio));

  const canvas = document.createElement('canvas');
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Browser canvas unavailable for image compression.');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, outW, outH);

  const dataUrl = canvas.toDataURL('image/jpeg', 0.88);
  const commaIdx = dataUrl.indexOf(',');
  return {
    base64: commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl,
    mimeType: 'image/jpeg',
  };
}

export interface SampleSceneDef {
  id: string;
  url: string;
  filename: string;
  title: string;
  city: string;
  highlights: string;
  latitude: string;
  longitude: string;
  condition: WeatherCondition;
  starterDefault?: boolean;
}

export const SAMPLE_SCENES: readonly SampleSceneDef[] = [
  {
    id: 'blr_day',
    url: '/src/assets/images/indian_road_day_junction_1796054205695.jpg',
    filename: 'blr_sarjapur_junction_day.jpg',
    title: 'Sarjapur Road Junction',
    city: 'Bengaluru',
    highlights: 'Auto-rickshaw · Two-wheelers · Speed breaker · Signals',
    latitude: '12.9116',
    longitude: '77.6474',
    condition: 'day',
    starterDefault: true,
  },
  {
    id: 'mum_rain',
    url: '/src/assets/images/indian_road_monsoon_rain_1796054207586.jpg',
    filename: 'mum_arterial_monsoon_rain.jpg',
    title: 'Monsoon Arterial Pothole',
    city: 'Mumbai',
    highlights: 'Pothole · Truck · Scooter · Wet asphalt signs',
    latitude: '19.1136',
    longitude: '72.8697',
    condition: 'rain',
    starterDefault: true,
  },
  {
    id: 'jpr_cattle',
    url: '/src/assets/images/indian_road_jaipur_cattle_crossing_1796055921292.jpg',
    filename: 'jpr_state_highway_cattle.jpg',
    title: 'Highway Cattle Crossing',
    city: 'Jaipur',
    highlights: 'Animals · Speed breaker · Truck · Warning sign',
    latitude: '26.9124',
    longitude: '75.7873',
    condition: 'day',
    starterDefault: true,
  },
  {
    id: 'mum_night',
    url: '/src/assets/images/indian_road_mumbai_night_flyover_1796055923734.jpg',
    filename: 'mum_bandra_flyover_night.jpg',
    title: 'Bandra–Dadar Flyover',
    city: 'Mumbai',
    highlights: 'Taxis · Auto-rickshaw · Traffic lights · Pedestrian',
    latitude: '19.0178',
    longitude: '72.8478',
    condition: 'night',
    starterDefault: true,
  },
  {
    id: 'del_highway',
    url: '/src/assets/images/indian_road_delhi_highway_1796055918567.jpg',
    filename: 'del_nh44_expressway_day.jpg',
    title: 'NH-44 Multi-Lane Highway',
    city: 'Delhi NCR',
    highlights: 'Bus · Cargo truck · Dense cars · Overhead signs',
    latitude: '28.8386',
    longitude: '77.1318',
    condition: 'day',
  },
  {
    id: 'che_market',
    url: '/src/assets/images/indian_road_chennai_market_1796055920146.jpg',
    filename: 'che_tnagar_market_day.jpg',
    title: 'T. Nagar Market Corridor',
    city: 'Chennai',
    highlights: 'Crossing pedestrians · Autos · Speed breaker · Signs',
    latitude: '13.0418',
    longitude: '80.2341',
    condition: 'day',
  },
  {
    id: 'kol_rain',
    url: '/src/assets/images/indian_road_kolkata_rain_dusk_1796055921006.jpg',
    filename: 'kol_dusk_rain_junction.jpg',
    title: 'Wet Dusk Intersection',
    city: 'Kolkata',
    highlights: 'Potholes · Red signal · Yellow taxi · Bus · Pedestrians',
    latitude: '22.5726',
    longitude: '88.3639',
    condition: 'rain',
  },
  {
    id: 'pnq_night',
    url: '/src/assets/images/indian_road_night_urban_1796054208793.jpg',
    filename: 'pnq_city_corridor_night.jpg',
    title: 'Urban Night Corridor',
    city: 'Pune',
    highlights: 'Stray animal · Auto-rickshaw · Night signals · Car',
    latitude: '18.5204',
    longitude: '73.8567',
    condition: 'night',
  },
] as const;

export async function loadSingleSampleScene(scene: SampleSceneDef): Promise<RoadImageRecord> {
  const resp = await fetch(scene.url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch sample scene ${scene.filename}`);
  }
  const blob = await resp.blob();
  return processImageBlob(blob, scene.filename, {
    latitude: scene.latitude,
    longitude: scene.longitude,
    condition: scene.condition,
  });
}

export async function loadSampleRoadScenes(
  options?: { onlyStarter?: boolean; excludeFilenames?: Set<string> }
): Promise<RoadImageRecord[]> {
  const targetList = SAMPLE_SCENES.filter((s) => {
    if (options?.onlyStarter && !s.starterDefault) return false;
    if (options?.excludeFilenames?.has(s.filename)) return false;
    return true;
  });

  const results: RoadImageRecord[] = [];
  const baseTs = Date.now();
  for (let i = 0; i < targetList.length; i++) {
    const record = await loadSingleSampleScene(targetList[i]);
    record.createdAt = baseTs + i;
    results.push(record);
  }
  return results;
}
