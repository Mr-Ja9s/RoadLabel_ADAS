import React, { useMemo, useState } from 'react';
import { RoadImageRecord } from '../types';
import {
  buildCocoObject,
  buildCsvSummaryString,
  buildYoloLines,
  exportCocoJson,
  exportCsvSummary,
  exportYoloZip,
} from '../utils/exporters';
import { Download, FileArchive, FileJson, FileSpreadsheet } from 'lucide-react';

interface ExportViewProps {
  images: RoadImageRecord[];
}

export const ExportView: React.FC<ExportViewProps> = ({ images }) => {
  const [previewTab, setPreviewTab] = useState<'yolo' | 'coco' | 'csv'>('yolo');
  const [exportingYolo, setExportingYolo] = useState(false);

  const summary = useMemo(() => {
    const totalBoxes = images.reduce((s, i) => s + i.boxes.length, 0);
    const labeledImages = images.filter((i) => i.boxes.length > 0).length;
    const withGps = images.filter(
      (i) => i.metadata.latitude.trim() !== '' && i.metadata.longitude.trim() !== ''
    ).length;
    const reviewed = images.filter((i) => i.status === 'reviewed').length;
    return { totalBoxes, labeledImages, withGps, reviewed };
  }, [images]);

  const previewText = useMemo(() => {
    if (images.length === 0) return 'Import and annotate at least one image to preview export output.';

    if (previewTab === 'yolo') {
      const sampleImg = images.find((i) => i.boxes.length > 0) ?? images[0];
      const lines = buildYoloLines(sampleImg);
      return [
        `# File: labels/${sampleImg.filename.replace(/\.[^.]+$/, '')}.txt`,
        `# Format: <class_id> <x_center> <y_center> <width> <height>`,
        '',
        ...(lines.length ? lines : ['# (No boxes on this frame yet)']),
      ].join('\n');
    }

    if (previewTab === 'coco') {
      const coco = buildCocoObject(images.slice(0, 2));
      return JSON.stringify(coco, null, 2).slice(0, 3200);
    }

    return buildCsvSummaryString(images).slice(0, 3200);
  }, [images, previewTab]);

  const handleYoloDownload = async () => {
    setExportingYolo(true);
    try {
      await exportYoloZip(images);
    } finally {
      setExportingYolo(false);
    }
  };

  return (
    <div className="flex-1 overflow-y-auto bg-[#1A1A1A] p-6">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header */}
        <div className="border-b border-[#333333] pb-4">
          <h1 className="text-xl font-semibold text-[#FFFFFF] tracking-tight">
            Export ADAS Training Dataset
          </h1>
          <p className="text-xs text-[#B5B5B5] mt-1">
            Package bounding boxes, human-review provenance, GPS coordinates, and weather/time-of-day
            metadata for model training pipelines.
          </p>
        </div>

        {/* Dataset Readiness Strip */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="bg-[#222222] border border-[#333333] rounded-md p-4">
            <p className="text-xs text-[#B5B5B5]">Images in Export</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1">
              {images.length}
            </p>
          </div>
          <div className="bg-[#222222] border border-[#333333] rounded-md p-4">
            <p className="text-xs text-[#B5B5B5]">Annotated Frames</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1">
              {summary.labeledImages}
            </p>
          </div>
          <div className="bg-[#222222] border border-[#333333] rounded-md p-4">
            <p className="text-xs text-[#B5B5B5]">Total Labels</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1">
              {summary.totalBoxes}
            </p>
          </div>
          <div className="bg-[#222222] border border-[#333333] rounded-md p-4">
            <p className="text-xs text-[#B5B5B5]">Frames with GPS</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1">
              {summary.withGps}
            </p>
          </div>
        </div>

        {/* 3 Export Format Cards */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="bg-[#222222] border border-[#333333] rounded-md p-5 flex flex-col justify-between">
            <div>
              <FileArchive className="w-5 h-5 text-[#EE6F0C] mb-3" />
              <h2 className="text-sm font-semibold text-[#FFFFFF]">YOLO TXT Archive (.zip)</h2>
              <p className="text-xs text-[#B5B5B5] mt-1.5 leading-relaxed">
                Normalized center-format label files per image packaged with{' '}
                <span className="font-mono text-[#E6E6E6]">classes.txt</span>,{' '}
                <span className="font-mono text-[#E6E6E6]">dataset.yaml</span>, and metadata CSV.
              </p>
            </div>
            <button
              type="button"
              onClick={handleYoloDownload}
              disabled={images.length === 0 || exportingYolo}
              className="mt-5 w-full flex items-center justify-center gap-2 py-2 px-4 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] disabled:opacity-40 rounded transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{exportingYolo ? 'Bundling ZIP...' : 'Download YOLO ZIP'}</span>
            </button>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-5 flex flex-col justify-between">
            <div>
              <FileJson className="w-5 h-5 text-[#EE6F0C] mb-3" />
              <h2 className="text-sm font-semibold text-[#FFFFFF]">COCO JSON (.json)</h2>
              <p className="text-xs text-[#B5B5B5] mt-1.5 leading-relaxed">
                Standard COCO 1.0 object detection schema with pixel coordinates, 10 ADAS
                categories, GPS lat/lon, weather/time-of-day, and AI/Human review flags.
              </p>
            </div>
            <button
              type="button"
              onClick={() => exportCocoJson(images)}
              disabled={images.length === 0}
              className="mt-5 w-full flex items-center justify-center gap-2 py-2 px-4 text-xs font-semibold text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] disabled:opacity-40 rounded transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download COCO JSON</span>
            </button>
          </div>

          <div className="bg-[#222222] border border-[#333333] rounded-md p-5 flex flex-col justify-between">
            <div>
              <FileSpreadsheet className="w-5 h-5 text-[#EE6F0C] mb-3" />
              <h2 className="text-sm font-semibold text-[#FFFFFF]">CSV Summary (.csv)</h2>
              <p className="text-xs text-[#B5B5B5] mt-1.5 leading-relaxed">
                Tabular dataset report per frame including coordinates, day/night/rain condition,
                per-class counts, active labeling duration, AI acceptance stats, and QA IoU.
              </p>
            </div>
            <button
              type="button"
              onClick={() => exportCsvSummary(images)}
              disabled={images.length === 0}
              className="mt-5 w-full flex items-center justify-center gap-2 py-2 px-4 text-xs font-semibold text-[#E6E6E6] bg-transparent hover:bg-[#2C2C2C] border border-[#4A4A4A] disabled:opacity-40 rounded transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download CSV Summary</span>
            </button>
          </div>
        </div>

        {/* Live Output Preview */}
        <section className="bg-[#222222] border border-[#333333] rounded-md overflow-hidden">
          <div className="px-4 py-2.5 border-b border-[#333333] flex items-center justify-between gap-4">
            <span className="text-xs font-semibold text-[#FFFFFF]">Export Payload Preview</span>
            <div className="flex items-center gap-1 bg-[#1A1A1A] p-0.5 rounded border border-[#333333]">
              {(
                [
                  { id: 'yolo', label: 'YOLO TXT' },
                  { id: 'coco', label: 'COCO JSON' },
                  { id: 'csv', label: 'CSV' },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setPreviewTab(tab.id)}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors ${
                    previewTab === tab.id
                      ? 'bg-[#333333] text-[#FFFFFF]'
                      : 'text-[#B5B5B5] hover:text-[#FFFFFF]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>
          <pre className="p-4 text-[11px] font-mono leading-relaxed text-[#E6E6E6] overflow-x-auto max-h-72 bg-[#161616]">
            {previewText}
          </pre>
        </section>
      </div>
    </div>
  );
};
