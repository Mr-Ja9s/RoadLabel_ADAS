import React, { useMemo } from 'react';
import { ADAS_CLASSES, ActiveTab, RoadImageRecord } from '../types';
import { SAMPLE_SCENES, SampleSceneDef } from '../utils/imageUtils';
import { DatasetQAReport } from '../utils/iou';
import { Adas3DScene } from './Adas3DScene';
import { ArrowRight, Upload } from 'lucide-react';

interface HomeViewProps {
  images: RoadImageRecord[];
  qaReport: DatasetQAReport;
  onNavigate: (tab: ActiveTab) => void;
  onTriggerUpload: () => void;
  onOpenSampleScene: (scene: SampleSceneDef) => void;
}

export const HomeView: React.FC<HomeViewProps> = ({
  images,
  qaReport,
  onNavigate,
  onTriggerUpload,
  onOpenSampleScene,
}) => {
  const stats = useMemo(() => {
    const totalBoxes = images.reduce((sum, img) => sum + img.boxes.length, 0);
    const reviewed = images.filter((img) => img.status === 'reviewed').length;
    return {
      totalImages: images.length,
      totalBoxes,
      reviewed,
    };
  }, [images]);

  const scrollTo3D = () => {
    document.getElementById('perception-3d-section')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="flex-1 overflow-y-auto bg-[#1A1A1A] text-[#FFFFFF]">
      {/* Announcement Banner: exact #F59A1B -> #FF6F00 orange gradient */}
      <div className="bg-linear-to-r from-[#F59A1B] to-[#FF6F00] text-[#1A1A1A] px-6 py-2.5">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-3 text-xs">
          <p className="font-medium">
            100% open-source Indian road ADAS workstation powered by local RF-DETR Nano, optional
            SAM 2 refinement, ONNX Runtime, blind 10% IoU QA, and IndexedDB persistence.
          </p>
          <button
            type="button"
            onClick={() => onNavigate('annotate')}
            className="font-semibold underline underline-offset-2 hover:opacity-80 whitespace-nowrap shrink-0"
          >
            Open Annotation Canvas &rarr;
          </button>
        </div>
      </div>

      {/* Main Content Container */}
      <div className="max-w-7xl mx-auto px-6 py-12 space-y-20">
        {/* SECTION 1: HERO (2-column asymmetric split, items-stretch) */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
          <div className="lg:col-span-6 flex flex-col justify-between py-2">
            <div>
              <p className="text-xs font-mono text-[#F59A1B] tracking-wide mb-3">
                RoadLabel ADAS · Indian Perception Ground Truth
              </p>
              <h1
                className="font-bold tracking-tight text-[#FFFFFF] leading-[1.1]"
                style={{ fontSize: 'clamp(2.25rem, 3.8vw, 3.4rem)' }}
              >
                Ground-Truth Annotation Built for Indian Road Complexity
              </h1>
              <p className="text-[15px] text-[#B5B5B5] leading-relaxed mt-5 max-w-[58ch]">
                Create training-ready ADAS bounding box datasets across auto-rickshaws,
                two-wheelers, stray cattle, waterlogged potholes, and urban junctions. Pre-label
                frames locally with RF-DETR Nano (Apache-2.0) and optional SAM 2, fine-tune custom
                weights on reviewed frames, audit 10% blind QA passes, and export to YOLO, COCO, or
                CSV.
              </p>
            </div>

            <div className="mt-8 space-y-5">
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => onNavigate('annotate')}
                  className="flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors whitespace-nowrap"
                >
                  <span>Launch Annotation Studio</span>
                  <ArrowRight className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={scrollTo3D}
                  className="px-5 py-2.5 text-sm font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
                >
                  Inspect 3D Perception Model
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs text-[#B5B5B5]">
                <span>10 Fixed ADAS Classes</span>
                <span className="text-[#4A4A4A]" aria-hidden="true">
                  ·
                </span>
                <span>Local RF-DETR Nano + SAM 2</span>
                <span className="text-[#4A4A4A]" aria-hidden="true">
                  ·
                </span>
                <span>Blind IoU QA (&ge; 0.80)</span>
                <span className="text-[#4A4A4A]" aria-hidden="true">
                  ·
                </span>
                <span>100% Browser IndexedDB</span>
              </div>
            </div>
          </div>

          <div className="lg:col-span-6">
            <div className="h-full bg-[#222222] border border-[#333333] rounded-md overflow-hidden">
              <img
                src="/src/assets/images/hero_adas_vehicle_3d_1796063037348.jpg"
                alt="3D studio render of an ADAS test vehicle with roof-mounted LiDAR sensor rig projecting calibration arcs"
                referrerPolicy="no-referrer"
                className="w-full h-full object-cover min-h-75"
              />
            </div>
          </div>
        </section>

        {/* SECTION 2: LIVE WORKSPACE METRICS STRIP (full-width 4-col bar below hero) */}
        <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">Frames in Local Workspace</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1.5">
              {stats.totalImages}
            </p>
            <p className="text-xs text-[#888888] mt-1 font-mono tabular-nums">
              {stats.reviewed} human-reviewed
            </p>
          </div>
          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">Annotated Bounding Boxes</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1.5">
              {stats.totalBoxes}
            </p>
            <p className="text-xs text-[#888888] mt-1">Stored locally in IndexedDB</p>
          </div>
          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">Fixed Object Classes</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1.5">
              10
            </p>
            <p className="text-xs text-[#888888] mt-1">Keyboard mapped 1–9 and 0</p>
          </div>
          <div className="bg-[#222222] border border-[#333333] rounded-md p-5">
            <p className="text-xs text-[#B5B5B5]">QA Mean IoU</p>
            <p className="text-2xl font-mono font-semibold tabular-nums text-[#FFFFFF] mt-1.5">
              {qaReport.averageIoU !== null ? qaReport.averageIoU.toFixed(3) : '0.80 min'}
            </p>
            <p className="text-xs text-[#888888] mt-1">
              {qaReport.completedImages > 0
                ? `${qaReport.completedImages} blind QA pass(es) audited`
                : '10% blind second-pass target'}
            </p>
          </div>
        </section>

        {/* SECTION 3: INTERACTIVE 3D PERCEPTION SCENE (THREE.JS / WEBGL) */}
        <section id="perception-3d-section" className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold text-[#FFFFFF] tracking-tight">
                Interactive 3D Indian Road Perception Rig
              </h2>
              <p className="text-sm text-[#B5B5B5] mt-1 max-w-2xl">
                Inspect how our 10-class ADAS taxonomy maps onto a multi-lane Indian road corridor
                from the ego-vehicle sensor rig. Orbit freely, switch camera angles, or toggle 3D
                detection cuboids and LiDAR range pulses.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('annotate')}
              className="px-4 py-2 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
            >
              Label 2D Dashcam Frames
            </button>
          </div>

          <Adas3DScene />
        </section>

        {/* SECTION 4: ASYMMETRIC BENTO ARCHITECTURE & 3D VISUALS */}
        <section className="space-y-5">
          <div>
            <h2 className="text-2xl font-semibold text-[#FFFFFF] tracking-tight">
              End-to-End Human-in-the-Loop Workflow
            </h2>
            <p className="text-sm text-[#B5B5B5] mt-1">
              Designed for high-throughput perception teams verifying AI proposals against strict
              Indian road labeling guidelines.
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
            {/* Bento Card 1 (7 cols): 3D Indian Road Diorama + 10-Class Taxonomy */}
            <article className="lg:col-span-7 bg-[#222222] border border-[#333333] rounded-md overflow-hidden flex flex-col">
              <div className="aspect-video bg-[#1A1A1A] overflow-hidden border-b border-[#333333]">
                <img
                  src="/src/assets/images/pipeline_indian_road_3d_1796063039544.jpg"
                  alt="Isometric 3D Indian urban road diorama showing auto-rickshaw, two-wheeler, car, pedestrian, and speed breaker in luminous bounding cuboids"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="p-6 flex-1 flex flex-col justify-between gap-5">
                <div>
                  <h3 className="text-base font-semibold text-[#FFFFFF]">
                    01. Local RF-DETR Nano Detection &amp; 10-Class Indian Taxonomy
                  </h3>
                  <p className="text-xs text-[#B5B5B5] leading-relaxed mt-1.5">
                    Run zero-cost local inference via FastAPI, OpenCV, and ONNX Runtime / PyTorch
                    with confidence scores, optional SAM 2.1 mask tightening, and prediction
                    caching. Verify or reclassify boxes with single-keystroke shortcuts (`1–9` and
                    `0`), then fine-tune RF-DETR Nano on your reviewed Indian road scenes.
                  </p>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-3 border-t border-[#333333]">
                  {ADAS_CLASSES.map((cls) => (
                    <div key={cls.id} className="flex items-center gap-2 text-[11px]">
                      <span
                        className="w-2.5 h-2.5 rounded-xs shrink-0"
                        style={{ backgroundColor: cls.color }}
                      />
                      <span className="text-[#E6E6E6] truncate">{cls.label}</span>
                    </div>
                  ))}
                </div>
              </div>
            </article>

            {/* Bento Card 2 (5 cols): 3D IoU Spatial Calibration Visual */}
            <article className="lg:col-span-5 bg-[#222222] border border-[#333333] rounded-md overflow-hidden flex flex-col">
              <div className="aspect-video bg-[#1A1A1A] overflow-hidden border-b border-[#333333]">
                <img
                  src="/src/assets/images/qa_iou_geometry_3d_1796063039445.jpg"
                  alt="3D visualization of two overlapping geometric bounding cuboids demonstrating Intersection-over-Union alignment"
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="p-6 flex-1 flex flex-col justify-between gap-4">
                <div>
                  <h3 className="text-base font-semibold text-[#FFFFFF]">
                    02. Double-Blind 10% QA &amp; Greedy IoU Audit
                  </h3>
                  <p className="text-xs text-[#B5B5B5] leading-relaxed mt-1.5">
                    Randomly sample 10% of labeled frames for a blind second pass with first-pass
                    boxes hidden. RoadLabel computes greedy per-class Intersection over Union,
                    builds a per-class IoU table, and flags every box below 0.80 for one-click
                    correction.
                  </p>
                </div>

                <div className="pt-3 border-t border-[#333333] flex items-center justify-between text-xs">
                  <span className="text-[#B5B5B5]">Consistency Gate: IoU &ge; 0.80</span>
                  <button
                    type="button"
                    onClick={() => onNavigate('qa')}
                    className="text-[#F59A1B] font-medium hover:underline whitespace-nowrap"
                  >
                    Open QA Review &rarr;
                  </button>
                </div>
              </div>
            </article>
          </div>

          {/* 3-Part Hairline-Divided Engineering Specifications Row */}
          <div className="grid grid-cols-1 md:grid-cols-3 bg-[#222222] border border-[#333333] rounded-md divide-y md:divide-y-0 md:divide-x divide-[#333333]">
            <div className="p-5 space-y-1.5">
              <h3 className="text-sm font-semibold text-[#FFFFFF]">
                03. Auto-Assisted Velocity Telemetry
              </h3>
              <p className="text-xs text-[#B5B5B5] leading-relaxed">
                Tracks active labeling seconds per frame and compares auto-assisted speed against
                fully manual annotation alongside exact AI accepted, edited, and deleted ratios.
              </p>
            </div>
            <div className="p-5 space-y-1.5">
              <h3 className="text-sm font-semibold text-[#FFFFFF]">
                04. Geo-Spatial &amp; Weather Tagging
              </h3>
              <p className="text-xs text-[#B5B5B5] leading-relaxed">
                Record GPS latitude/longitude and day, night, or monsoon rain conditions on every
                frame so downstream model evaluations slice cleanly by geography and visibility.
              </p>
            </div>
            <div className="p-5 space-y-1.5">
              <h3 className="text-sm font-semibold text-[#FFFFFF]">
                05. Training-Ready Dataset Exports
              </h3>
              <p className="text-xs text-[#B5B5B5] leading-relaxed">
                Package normalized YOLO `.txt` labels with `classes.txt` and `dataset.yaml` in a
                ZIP archive, download compliant COCO JSON, or export a full CSV telemetry summary.
              </p>
            </div>
          </div>
        </section>

        {/* SECTION 5: BUILT-IN INDIAN ROAD SAMPLE DATASET GALLERY */}
        <section className="space-y-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold text-[#FFFFFF] tracking-tight">
                Included Indian Road Dashcam Scenes
              </h2>
              <p className="text-sm text-[#B5B5B5] mt-1">
                Click any daytime, monsoon rain, or nighttime frame below to open it directly on the
                annotation canvas.
              </p>
            </div>
            <button
              type="button"
              onClick={onTriggerUpload}
              className="flex items-center gap-2 px-4 py-2 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Upload Your Own Frames</span>
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {SAMPLE_SCENES.map((scene) => (
              <button
                key={scene.id}
                type="button"
                onClick={() => onOpenSampleScene(scene)}
                className="group text-left bg-[#222222] border border-[#333333] hover:border-[#EE6F0C] rounded-md overflow-hidden transition-colors flex flex-col"
              >
                <div className="aspect-video bg-[#1A1A1A] overflow-hidden">
                  <img
                    src={scene.url}
                    alt={`${scene.title} in ${scene.city}`}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-200"
                  />
                </div>
                <div className="p-3.5 flex-1 flex flex-col justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-semibold text-[#FFFFFF] group-hover:text-[#F59A1B] transition-colors truncate">
                      {scene.title}
                    </h3>
                    <p className="text-[11px] text-[#B5B5B5] mt-0.5 capitalize">
                      {scene.city} · {scene.condition}
                    </p>
                  </div>
                  <p className="text-[11px] text-[#888888] leading-snug">{scene.highlights}</p>
                </div>
              </button>
            ))}
          </div>
        </section>

        {/* SECTION 6: CONVERSION CALLOUT */}
        <section className="bg-[#222222] border border-[#333333] rounded-md p-8 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="max-w-xl">
            <h2 className="text-xl font-semibold text-[#FFFFFF]">
              Ready to build your Indian ADAS training split?
            </h2>
            <p className="text-xs text-[#B5B5B5] mt-1.5 leading-relaxed">
              Four sample scenes are already loaded in your local browser IndexedDB. Open the
              annotation canvas to run local RF-DETR Nano detection or upload your own JPG/PNG fleet
              captures.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => onNavigate('annotate')}
              className="px-5 py-2.5 text-xs font-semibold text-[#1A1A1A] bg-[#EE6F0C] hover:bg-[#FF7F1A] rounded transition-colors whitespace-nowrap"
            >
              Start Labeling Now
            </button>
            <button
              type="button"
              onClick={() => onNavigate('guidelines')}
              className="px-4 py-2.5 text-xs font-medium text-[#E6E6E6] bg-transparent hover:bg-[#2A2A2A] border border-[#4A4A4A] rounded transition-colors whitespace-nowrap"
            >
              Read Guidelines
            </button>
          </div>
        </section>

        {/* QUIET FOOTER */}
        <footer className="border-t border-[#333333] pt-6 pb-4 flex flex-wrap items-center justify-between gap-4 text-xs text-[#888888]">
          <div className="flex items-center gap-3">
            <span className="font-semibold text-[#E6E6E6]">RoadLabel ADAS</span>
            <span className="text-[#4A4A4A]" aria-hidden="true">
              ·
            </span>
            <span>Local-first IndexedDB ADAS Annotation Workstation</span>
          </div>
          <div className="flex flex-wrap items-center gap-5 text-[#B5B5B5]">
            <button
              type="button"
              onClick={() => onNavigate('annotate')}
              className="hover:text-[#FFFFFF] transition-colors"
            >
              Annotate
            </button>
            <button
              type="button"
              onClick={() => onNavigate('qa')}
              className="hover:text-[#FFFFFF] transition-colors"
            >
              QA Review
            </button>
            <button
              type="button"
              onClick={() => onNavigate('dashboard')}
              className="hover:text-[#FFFFFF] transition-colors"
            >
              Dashboard
            </button>
            <button
              type="button"
              onClick={() => onNavigate('guidelines')}
              className="hover:text-[#FFFFFF] transition-colors"
            >
              Guidelines
            </button>
            <button
              type="button"
              onClick={() => onNavigate('export')}
              className="hover:text-[#FFFFFF] transition-colors"
            >
              Export
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
};
