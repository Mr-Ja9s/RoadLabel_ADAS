export type ADAClassId =
  | 'pedestrian'
  | 'car'
  | 'two-wheeler'
  | 'auto-rickshaw'
  | 'bus/truck'
  | 'animal'
  | 'traffic sign'
  | 'traffic light'
  | 'pothole'
  | 'speed breaker';

export interface ClassDefinition {
  id: ADAClassId;
  index: number;
  shortcut: string;
  label: string;
  color: string;
  textColor: string;
}

export const ADAS_CLASSES: readonly ClassDefinition[] = [
  { id: 'pedestrian', index: 0, shortcut: '1', label: 'Pedestrian', color: '#FF4D6D', textColor: '#FFFFFF' },
  { id: 'car', index: 1, shortcut: '2', label: 'Car', color: '#38BDF8', textColor: '#1A1A1A' },
  { id: 'two-wheeler', index: 2, shortcut: '3', label: 'Two-Wheeler', color: '#FACC15', textColor: '#1A1A1A' },
  { id: 'auto-rickshaw', index: 3, shortcut: '4', label: 'Auto-Rickshaw', color: '#22C55E', textColor: '#1A1A1A' },
  { id: 'bus/truck', index: 4, shortcut: '5', label: 'Bus / Truck', color: '#FB923C', textColor: '#1A1A1A' },
  { id: 'animal', index: 5, shortcut: '6', label: 'Animal', color: '#C084FC', textColor: '#1A1A1A' },
  { id: 'traffic sign', index: 6, shortcut: '7', label: 'Traffic Sign', color: '#2DD4BF', textColor: '#1A1A1A' },
  { id: 'traffic light', index: 7, shortcut: '8', label: 'Traffic Light', color: '#F472B6', textColor: '#1A1A1A' },
  { id: 'pothole', index: 8, shortcut: '9', label: 'Pothole', color: '#818CF8', textColor: '#FFFFFF' },
  { id: 'speed breaker', index: 9, shortcut: '0', label: 'Speed Breaker', color: '#E2E8F0', textColor: '#1A1A1A' },
] as const;

export const CLASS_BY_ID: Record<ADAClassId, ClassDefinition> = ADAS_CLASSES.reduce(
  (acc, cls) => {
    acc[cls.id] = cls;
    return acc;
  },
  {} as Record<ADAClassId, ClassDefinition>
);

export const CLASS_BY_SHORTCUT: Record<string, ClassDefinition> = ADAS_CLASSES.reduce(
  (acc, cls) => {
    acc[cls.shortcut] = cls;
    return acc;
  },
  {} as Record<string, ClassDefinition>
);

export type BoxOrigin = 'ai' | 'human';
export type BoxReviewStatus = 'ai' | 'human-reviewed' | 'human';
export type AIOutcome = 'pending' | 'accepted' | 'edited';

export interface BoundingBox {
  id: string;
  classId: ADAClassId;
  /** Normalized [0..1] top-left X */
  x: number;
  /** Normalized [0..1] top-left Y */
  y: number;
  /** Normalized [0..1] width */
  width: number;
  /** Normalized [0..1] height */
  height: number;
  origin: BoxOrigin;
  reviewStatus: BoxReviewStatus;
  aiOutcome?: AIOutcome;
  confidence?: number;
  createdAt: number;
  updatedAt: number;
}

export interface QABox {
  id: string;
  classId: ADAClassId;
  x: number;
  y: number;
  width: number;
  height: number;
}

export type WeatherCondition = 'day' | 'night' | 'rain';
export type ImageStatus = 'unlabeled' | 'auto-labeled' | 'reviewed';

export interface ImageMetadata {
  latitude: string;
  longitude: string;
  condition: WeatherCondition;
}

export interface RoadImageRecord {
  id: string;
  filename: string;
  width: number;
  height: number;
  mimeType: string;
  blob: Blob;
  thumbnailDataUrl: string;
  status: ImageStatus;
  boxes: BoundingBox[];
  metadata: ImageMetadata;
  timeSpentSec: number;
  usedGemini: boolean;
  deletedAiCount: number;
  qaSelected: boolean;
  qaPass2Boxes: QABox[];
  qaCompleted: boolean;
  qaCompletedAt?: number;
  createdAt: number;
  updatedAt: number;
}

export interface GuidelinesData {
  boxTightness: string;
  occlusion: string;
  truncation: string;
  smallObjects: string;
  whatToSkip: string;
  sidebarSummary: string;
  updatedAt: number;
}

export const DEFAULT_GUIDELINES: GuidelinesData = {
  boxTightness:
    'Draw bounding boxes flush to the outermost visible pixels of each object (within 2-3 px tolerance). Include side mirrors, exhausts, and cargo racks for vehicles; exclude cast road shadows and ground reflections.',
  occlusion:
    'Label partially occluded objects if at least 25% of the object remains identifiable. Bound only the visible portion—do not extrapolate hidden wheels or limbs behind occluding vehicles. For two-wheelers, enclose rider, pillion, and bike in a single unified box.',
  truncation:
    'Objects cut off by the image border must be labeled tight against the frame edge whenever the class is unambiguous. Do not extend boxes outside normalized [0, 1] bounds.',
  smallObjects:
    'Annotate distant vehicles, pedestrians, and signals down to 16×16 px when class identity is clear. Label potholes and speed breakers when they fall within the forward drivable corridor (~60 m ahead).',
  whatToSkip:
    'Skip ego-vehicle hood, windshield wipers, dashboard reflections, commercial shop billboards (not road signs), parked vehicles far off the carriageway behind barriers, and blurred distant figures whose class cannot be verified.',
  sidebarSummary:
    '• Tight 2px fit; exclude road shadows.\n• Rider + bike = single two-wheeler box.\n• Visible portion only if >25% visible.\n• Label road potholes & speed breakers ahead.\n• Skip ego hood, reflections, shop boards.',
  updatedAt: Date.now(),
};

export type ActiveTab = 'home' | 'annotate' | 'qa' | 'dashboard' | 'guidelines' | 'export';

export function formatDuration(totalSeconds: number): string {
  const sec = Math.max(0, Math.round(totalSeconds));
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  if (mins === 0) return `${rem}s`;
  return `${mins}m ${String(rem).padStart(2, '0')}s`;
}

export function formatTimerMMSS(totalSeconds: number): string {
  const sec = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${String(mins).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}
