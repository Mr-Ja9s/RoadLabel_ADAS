import { ADAClassId, ADAS_CLASSES, BoundingBox, QABox, RoadImageRecord } from '../types';

export interface BoxRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export function computeIoU(a: BoxRect, b: BoxRect): number {
  const ax2 = a.x + a.width;
  const ay2 = a.y + a.height;
  const bx2 = b.x + b.width;
  const by2 = b.y + b.height;

  const ix1 = Math.max(a.x, b.x);
  const iy1 = Math.max(a.y, b.y);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);

  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const intersection = iw * ih;
  if (intersection <= 0) return 0;

  const union = a.width * a.height + b.width * b.height - intersection;
  if (union <= 0) return 0;
  return intersection / union;
}

export interface QAMatchItem {
  id: string;
  imageId: string;
  filename: string;
  classId: ADAClassId;
  type: 'match' | 'missed_in_pass2' | 'extra_in_pass2';
  iou: number;
  flagged: boolean;
  pass1Box?: BoundingBox;
  pass2Box?: QABox;
}

export interface ImageQAEvaluation {
  imageId: string;
  filename: string;
  meanIoU: number;
  totalItems: number;
  matchedCount: number;
  flaggedCount: number;
  items: QAMatchItem[];
}

export interface ClassIoURow {
  classId: ADAClassId;
  pass1Count: number;
  pass2Count: number;
  matchedCount: number;
  flaggedCount: number;
  meanIoU: number | null;
}

export interface DatasetQAReport {
  completedImages: number;
  selectedImages: number;
  averageIoU: number | null;
  totalEvaluatedItems: number;
  totalFlagged: number;
  perClass: ClassIoURow[];
  perImage: ImageQAEvaluation[];
  flaggedItems: QAMatchItem[];
}

export const QA_IOU_THRESHOLD = 0.8;

/**
 * Greedy per-class IoU matcher between Pass 1 (primary labels) and Pass 2 (blind QA labels).
 */
export function evaluateImageQA(image: RoadImageRecord): ImageQAEvaluation {
  const items: QAMatchItem[] = [];
  let matchedCount = 0;

  for (const cls of ADAS_CLASSES) {
    const p1List = image.boxes.filter((b) => b.classId === cls.id);
    const p2List = image.qaPass2Boxes.filter((b) => b.classId === cls.id);

    if (!p1List.length && !p2List.length) continue;

    // Build all candidate pairs with IoU > 0
    const candidates: { i: number; j: number; iou: number }[] = [];
    for (let i = 0; i < p1List.length; i++) {
      for (let j = 0; j < p2List.length; j++) {
        const iou = computeIoU(p1List[i], p2List[j]);
        if (iou > 0) {
          candidates.push({ i, j, iou });
        }
      }
    }

    // Sort descending by IoU for greedy matching
    candidates.sort((a, b) => b.iou - a.iou);

    const matchedP1 = new Set<number>();
    const matchedP2 = new Set<number>();

    for (const c of candidates) {
      if (matchedP1.has(c.i) || matchedP2.has(c.j)) continue;
      matchedP1.add(c.i);
      matchedP2.add(c.j);
      matchedCount++;
      items.push({
        id: `${image.id}_${p1List[c.i].id}_${p2List[c.j].id}`,
        imageId: image.id,
        filename: image.filename,
        classId: cls.id,
        type: 'match',
        iou: c.iou,
        flagged: c.iou < QA_IOU_THRESHOLD,
        pass1Box: p1List[c.i],
        pass2Box: p2List[c.j],
      });
    }

    // Unmatched Pass 1 boxes (missed during Pass 2)
    for (let i = 0; i < p1List.length; i++) {
      if (matchedP1.has(i)) continue;
      items.push({
        id: `${image.id}_p1_${p1List[i].id}`,
        imageId: image.id,
        filename: image.filename,
        classId: cls.id,
        type: 'missed_in_pass2',
        iou: 0,
        flagged: true,
        pass1Box: p1List[i],
      });
    }

    // Unmatched Pass 2 boxes (added only in Pass 2)
    for (let j = 0; j < p2List.length; j++) {
      if (matchedP2.has(j)) continue;
      items.push({
        id: `${image.id}_p2_${p2List[j].id}`,
        imageId: image.id,
        filename: image.filename,
        classId: cls.id,
        type: 'extra_in_pass2',
        iou: 0,
        flagged: true,
        pass2Box: p2List[j],
      });
    }
  }

  const totalItems = items.length;
  const meanIoU =
    totalItems > 0 ? items.reduce((sum, it) => sum + it.iou, 0) / totalItems : 1;
  const flaggedCount = items.filter((it) => it.flagged).length;

  return {
    imageId: image.id,
    filename: image.filename,
    meanIoU,
    totalItems,
    matchedCount,
    flaggedCount,
    items,
  };
}

export function computeDatasetQAReport(images: RoadImageRecord[]): DatasetQAReport {
  const selected = images.filter((img) => img.qaSelected);
  const completed = selected.filter((img) => img.qaCompleted);

  const perImage = completed.map(evaluateImageQA);
  const allItems = perImage.flatMap((ev) => ev.items);
  const flaggedItems = allItems.filter((it) => it.flagged).sort((a, b) => a.iou - b.iou);

  const perClass: ClassIoURow[] = ADAS_CLASSES.map((cls) => {
    const clsItems = allItems.filter((it) => it.classId === cls.id);
    const pass1Count = completed.reduce(
      (sum, img) => sum + img.boxes.filter((b) => b.classId === cls.id).length,
      0
    );
    const pass2Count = completed.reduce(
      (sum, img) => sum + img.qaPass2Boxes.filter((b) => b.classId === cls.id).length,
      0
    );
    const matchedCount = clsItems.filter((it) => it.type === 'match').length;
    const flaggedCount = clsItems.filter((it) => it.flagged).length;
    const meanIoU =
      clsItems.length > 0
        ? clsItems.reduce((sum, it) => sum + it.iou, 0) / clsItems.length
        : null;

    return {
      classId: cls.id,
      pass1Count,
      pass2Count,
      matchedCount,
      flaggedCount,
      meanIoU,
    };
  });

  const averageIoU =
    allItems.length > 0
      ? allItems.reduce((sum, it) => sum + it.iou, 0) / allItems.length
      : null;

  return {
    completedImages: completed.length,
    selectedImages: selected.length,
    averageIoU,
    totalEvaluatedItems: allItems.length,
    totalFlagged: flaggedItems.length,
    perClass,
    perImage,
    flaggedItems,
  };
}
