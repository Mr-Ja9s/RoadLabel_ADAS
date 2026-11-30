import JSZip from 'jszip';
import { ADAS_CLASSES, CLASS_BY_ID, RoadImageRecord } from '../types';
import { evaluateImageQA } from './iou';

function triggerDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function getFileStem(filename: string): string {
  const idx = filename.lastIndexOf('.');
  const raw = idx > 0 ? filename.slice(0, idx) : filename;
  return raw.replace(/[^a-zA-Z0-9_-]/g, '_');
}

function csvEscape(value: string | number | boolean | null | undefined): string {
  const str = value === null || value === undefined ? '' : String(value);
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function buildYoloLines(image: RoadImageRecord): string[] {
  return image.boxes.map((box) => {
    const classIdx = CLASS_BY_ID[box.classId].index;
    const cx = Math.min(1, Math.max(0, box.x + box.width / 2));
    const cy = Math.min(1, Math.max(0, box.y + box.height / 2));
    const w = Math.min(1, Math.max(0, box.width));
    const h = Math.min(1, Math.max(0, box.height));
    return `${classIdx} ${cx.toFixed(6)} ${cy.toFixed(6)} ${w.toFixed(6)} ${h.toFixed(6)}`;
  });
}

export async function exportYoloZip(images: RoadImageRecord[]): Promise<void> {
  const zip = new JSZip();

  // classes.txt in root
  const classesTxt = ADAS_CLASSES.map((c) => c.id).join('\n') + '\n';
  zip.file('classes.txt', classesTxt);

  // dataset.yaml for convenience in Ultralytics / YOLOv8 pipelines
  const yamlLines = [
    '# RoadLabel ADAS YOLO Dataset Manifest',
    'path: .',
    'train: images',
    'val: images',
    'names:',
    ...ADAS_CLASSES.map((c) => `  ${c.index}: ${c.id}`),
    '',
  ];
  zip.file('dataset.yaml', yamlLines.join('\n'));

  // labels/<stem>.txt
  const labelsFolder = zip.folder('labels');
  const usedStems = new Map<string, number>();

  for (const img of images) {
    let stem = getFileStem(img.filename);
    const count = usedStems.get(stem) ?? 0;
    usedStems.set(stem, count + 1);
    if (count > 0) stem = `${stem}_${count}`;

    const content = buildYoloLines(img).join('\n');
    labelsFolder?.file(`${stem}.txt`, content ? `${content}\n` : '');
  }

  // Include metadata CSV inside the zip for traceability
  zip.file('metadata_summary.csv', buildCsvSummaryString(images));

  const zipBlob = await zip.generateAsync({ type: 'blob' });
  triggerDownload(zipBlob, `roadlabel_adas_yolo_${new Date().toISOString().slice(0, 10)}.zip`);
}

export function buildCocoObject(images: RoadImageRecord[]) {
  const categories = ADAS_CLASSES.map((c) => ({
    id: c.index + 1,
    name: c.id,
    supercategory:
      c.id === 'pothole' || c.id === 'speed breaker'
        ? 'road_hazard'
        : c.id === 'traffic sign' || c.id === 'traffic light'
          ? 'infrastructure'
          : 'road_user',
  }));

  const cocoImages: Array<Record<string, unknown>> = [];
  const cocoAnnotations: Array<Record<string, unknown>> = [];
  let annId = 1;

  images.forEach((img, idx) => {
    const imageId = idx + 1;
    const qaEval = img.qaCompleted ? evaluateImageQA(img) : null;

    cocoImages.push({
      id: imageId,
      file_name: img.filename,
      width: img.width,
      height: img.height,
      status: img.status,
      metadata: {
        latitude: img.metadata.latitude ? Number(img.metadata.latitude) : null,
        longitude: img.metadata.longitude ? Number(img.metadata.longitude) : null,
        weather_time_of_day: img.metadata.condition,
      },
      labeling_time_sec: Math.round(img.timeSpentSec),
      auto_assisted: img.usedGemini,
      qa_mean_iou: qaEval ? Number(qaEval.meanIoU.toFixed(4)) : null,
    });

    for (const box of img.boxes) {
      const px = Number((box.x * img.width).toFixed(2));
      const py = Number((box.y * img.height).toFixed(2));
      const pw = Number((box.width * img.width).toFixed(2));
      const ph = Number((box.height * img.height).toFixed(2));
      cocoAnnotations.push({
        id: annId++,
        image_id: imageId,
        category_id: CLASS_BY_ID[box.classId].index + 1,
        bbox: [px, py, pw, ph],
        area: Number((pw * ph).toFixed(2)),
        iscrowd: 0,
        origin: box.origin,
        review_status: box.reviewStatus,
      });
    }
  });

  return {
    info: {
      description: 'RoadLabel ADAS — Indian Road Scene Training Dataset',
      version: '1.0',
      year: new Date().getFullYear(),
      date_created: new Date().toISOString(),
    },
    licenses: [],
    categories,
    images: cocoImages,
    annotations: cocoAnnotations,
  };
}

export function exportCocoJson(images: RoadImageRecord[]): void {
  const coco = buildCocoObject(images);
  const blob = new Blob([JSON.stringify(coco, null, 2)], { type: 'application/json' });
  triggerDownload(blob, `roadlabel_adas_coco_${new Date().toISOString().slice(0, 10)}.json`);
}

export function buildCsvSummaryString(images: RoadImageRecord[]): string {
  const headers = [
    'filename',
    'width',
    'height',
    'status',
    'latitude',
    'longitude',
    'weather_time_of_day',
    'total_boxes',
    'labeling_time_sec',
    'auto_assisted',
    'ai_accepted',
    'ai_edited',
    'ai_pending',
    'ai_deleted',
    'qa_completed',
    'qa_mean_iou',
    ...ADAS_CLASSES.map((c) => `count_${c.id.replace(/[\s/]+/g, '_')}`),
  ];

  const rows = images.map((img) => {
    const aiAccepted = img.boxes.filter((b) => b.origin === 'ai' && b.aiOutcome === 'accepted').length;
    const aiEdited = img.boxes.filter((b) => b.origin === 'ai' && b.aiOutcome === 'edited').length;
    const aiPending = img.boxes.filter((b) => b.origin === 'ai' && b.reviewStatus === 'ai').length;
    const qaEval = img.qaCompleted ? evaluateImageQA(img) : null;

    const classCounts = ADAS_CLASSES.map(
      (cls) => img.boxes.filter((b) => b.classId === cls.id).length
    );

    return [
      img.filename,
      img.width,
      img.height,
      img.status,
      img.metadata.latitude,
      img.metadata.longitude,
      img.metadata.condition,
      img.boxes.length,
      Math.round(img.timeSpentSec),
      img.usedGemini,
      aiAccepted,
      aiEdited,
      aiPending,
      img.deletedAiCount,
      img.qaCompleted,
      qaEval ? qaEval.meanIoU.toFixed(4) : '',
      ...classCounts,
    ]
      .map(csvEscape)
      .join(',');
  });

  return [headers.join(','), ...rows].join('\n') + '\n';
}

export function exportCsvSummary(images: RoadImageRecord[]): void {
  const csv = buildCsvSummaryString(images);
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  triggerDownload(blob, `roadlabel_adas_summary_${new Date().toISOString().slice(0, 10)}.csv`);
}
