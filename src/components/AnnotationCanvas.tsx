import React, { useEffect, useRef, useState, useCallback } from 'react';
import { ADAClassId, BoxReviewStatus, CLASS_BY_ID } from '../types';
import { Maximize2, ZoomIn, ZoomOut, Hand, MousePointer2, Crosshair } from 'lucide-react';

export interface CanvasBox {
  id: string;
  classId: ADAClassId;
  x: number;
  y: number;
  width: number;
  height: number;
  reviewStatus?: BoxReviewStatus;
  confidence?: number;
  refinedBySam2?: boolean;
  polygon?: number[][];
  badgeText?: string;
  dashed?: boolean;
  dimmed?: boolean;
  highlighted?: boolean;
}

type ToolMode = 'draw' | 'select' | 'pan';
type HandleId = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';

interface AnnotationCanvasProps {
  imageBlob: Blob | null;
  imageWidth: number;
  imageHeight: number;
  boxes: CanvasBox[];
  overlayBoxes?: CanvasBox[];
  selectedBoxId: string | null;
  activeClassId: ADAClassId;
  readOnly?: boolean;
  isPreAnnotating?: boolean;
  preAnnotateLabel?: string;
  showLabels?: boolean;
  onSelectBox?: (id: string | null) => void;
  onCreateBox?: (rect: { x: number; y: number; width: number; height: number; classId: ADAClassId }) => void;
  onUpdateBox?: (id: string, rect: { x: number; y: number; width: number; height: number }) => void;
  emptyState?: React.ReactNode;
}

const MIN_NORM_SIZE = 0.006;
const HANDLE_RADIUS = 6;

const HANDLE_CURSORS: Record<HandleId, string> = {
  nw: 'nwse-resize',
  se: 'nwse-resize',
  ne: 'nesw-resize',
  sw: 'nesw-resize',
  n: 'ns-resize',
  s: 'ns-resize',
  e: 'ew-resize',
  w: 'ew-resize',
};

function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '');
  const num = parseInt(clean, 16);
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

export const AnnotationCanvas: React.FC<AnnotationCanvasProps> = ({
  imageBlob,
  imageWidth,
  imageHeight,
  boxes,
  overlayBoxes,
  selectedBoxId,
  activeClassId,
  readOnly = false,
  isPreAnnotating = false,
  preAnnotateLabel = 'Running Local RF-DETR Nano Inference',
  showLabels = true,
  onSelectBox,
  onCreateBox,
  onUpdateBox,
  emptyState,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const [containerSize, setContainerSize] = useState({ width: 800, height: 540 });
  const [imageReady, setImageReady] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [tool, setTool] = useState<ToolMode>('draw');
  const [spacePressed, setSpacePressed] = useState(false);
  const [cursorStyle, setCursorStyle] = useState('crosshair');
  const [mouseNorm, setMouseNorm] = useState<{ x: number; y: number } | null>(null);
  const [hoveredBoxId, setHoveredBoxId] = useState<string | null>(null);

  // Active drag interaction state stored in ref for 60fps smooth canvas updates
  const dragRef = useRef<
    | null
    | {
        mode: 'pan';
        startClientX: number;
        startClientY: number;
        origPanX: number;
        origPanY: number;
      }
    | {
        mode: 'draw';
        startNormX: number;
        startNormY: number;
        currNormX: number;
        currNormY: number;
      }
    | {
        mode: 'move';
        boxId: string;
        startNormX: number;
        startNormY: number;
        origX: number;
        origY: number;
        origW: number;
        origH: number;
        currX: number;
        currY: number;
        moved: boolean;
      }
    | {
        mode: 'resize';
        boxId: string;
        handle: HandleId;
        origX: number;
        origY: number;
        origW: number;
        origH: number;
        currX: number;
        currY: number;
        currW: number;
        currH: number;
        moved: boolean;
      }
  >(null);

  const [renderTick, setRenderTick] = useState(0);
  const triggerRedraw = useCallback(() => setRenderTick((t) => (t + 1) % 100000), []);

  // Load image from blob
  useEffect(() => {
    if (!imageBlob) {
      imgRef.current = null;
      setImageReady(false);
      return;
    }
    setImageReady(false);
    const url = URL.createObjectURL(imageBlob);
    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      setImageReady(true);
      setZoom(1);
      setPan({ x: 0, y: 0 });
    };
    img.onerror = () => {
      imgRef.current = null;
      setImageReady(false);
    };
    img.src = url;
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [imageBlob]);

  // Observe container dimensions
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const obs = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          setContainerSize({ width: Math.floor(width), height: Math.floor(height) });
        }
      }
    });
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  // Spacebar temporary pan mode
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.code === 'Space' &&
        !(e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement)
      ) {
        e.preventDefault();
        setSpacePressed(true);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') setSpacePressed(false);
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, []);

  // Compute image layout rectangle inside canvas viewport
  const getImageViewport = useCallback(() => {
    const pad = 20;
    const availW = Math.max(100, containerSize.width - pad * 2);
    const availH = Math.max(100, containerSize.height - pad * 2);
    const natW = imgRef.current?.naturalWidth || imageWidth || 1280;
    const natH = imgRef.current?.naturalHeight || imageHeight || 720;

    const baseScale = Math.min(availW / natW, availH / natH);
    const dispW = natW * baseScale * zoom;
    const dispH = natH * baseScale * zoom;
    const offsetX = (containerSize.width - dispW) / 2 + pan.x;
    const offsetY = (containerSize.height - dispH) / 2 + pan.y;

    return { offsetX, offsetY, dispW, dispH, natW, natH };
  }, [containerSize, imageWidth, imageHeight, zoom, pan]);

  const screenToNorm = useCallback(
    (canvasX: number, canvasY: number) => {
      const { offsetX, offsetY, dispW, dispH } = getImageViewport();
      return {
        x: (canvasX - offsetX) / dispW,
        y: (canvasY - offsetY) / dispH,
      };
    },
    [getImageViewport]
  );

  const getHandlesForBox = useCallback(
    (box: { x: number; y: number; width: number; height: number }) => {
      const { offsetX, offsetY, dispW, dispH } = getImageViewport();
      const x1 = offsetX + box.x * dispW;
      const y1 = offsetY + box.y * dispH;
      const x2 = offsetX + (box.x + box.width) * dispW;
      const y2 = offsetY + (box.y + box.height) * dispH;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      return [
        { id: 'nw' as HandleId, x: x1, y: y1 },
        { id: 'n' as HandleId, x: mx, y: y1 },
        { id: 'ne' as HandleId, x: x2, y: y1 },
        { id: 'e' as HandleId, x: x2, y: my },
        { id: 'se' as HandleId, x: x2, y: y2 },
        { id: 's' as HandleId, x: mx, y: y2 },
        { id: 'sw' as HandleId, x: x1, y: y2 },
        { id: 'w' as HandleId, x: x1, y: my },
      ];
    },
    [getImageViewport]
  );

  const hitTestHandle = useCallback(
    (canvasX: number, canvasY: number): HandleId | null => {
      if (readOnly || !selectedBoxId) return null;
      const box = boxes.find((b) => b.id === selectedBoxId);
      if (!box) return null;
      const handles = getHandlesForBox(box);
      for (const h of handles) {
        if (Math.hypot(canvasX - h.x, canvasY - h.y) <= HANDLE_RADIUS + 4) {
          return h.id;
        }
      }
      return null;
    },
    [boxes, selectedBoxId, getHandlesForBox, readOnly]
  );

  const hitTestBox = useCallback(
    (normX: number, normY: number): CanvasBox | null => {
      // Pick smallest box containing pointer so nested objects are selectable
      let best: CanvasBox | null = null;
      let bestArea = Infinity;
      for (const b of boxes) {
        if (
          normX >= b.x &&
          normX <= b.x + b.width &&
          normY >= b.y &&
          normY <= b.y + b.height
        ) {
          const area = b.width * b.height;
          if (area < bestArea) {
            bestArea = area;
            best = b;
          }
        }
      }
      return best;
    },
    [boxes]
  );

  // Main high-DPI canvas draw function
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const { width, height } = containerSize;
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background field with subtle technical dot grid
    ctx.fillStyle = '#1A1A1A';
    ctx.fillRect(0, 0, width, height);

    ctx.fillStyle = '#2E2E2E';
    const gridSpacing = 28;
    for (let gx = 14; gx < width; gx += gridSpacing) {
      for (let gy = 14; gy < height; gy += gridSpacing) {
        ctx.fillRect(gx, gy, 1, 1);
      }
    }

    const img = imgRef.current;
    if (!img || !imageReady) return;

    const { offsetX, offsetY, dispW, dispH } = getImageViewport();

    // Subtle crisp frame around image
    ctx.strokeStyle = '#3A3A3A';
    ctx.lineWidth = 1;
    ctx.strokeRect(offsetX - 0.5, offsetY - 0.5, dispW + 1, dispH + 1);

    // Draw road scene image
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, offsetX, offsetY, dispW, dispH);

    // Helper to draw a single bounding box
    const drawBox = (box: CanvasBox, isSelected: boolean, isHovered: boolean) => {
      const cls = CLASS_BY_ID[box.classId];
      const drag = dragRef.current;

      let bx = box.x;
      let by = box.y;
      let bw = box.width;
      let bh = box.height;

      if (drag && (drag.mode === 'move' || drag.mode === 'resize') && drag.boxId === box.id) {
        bx = drag.currX;
        by = drag.currY;
        if (drag.mode === 'resize') {
          bw = drag.currW;
          bh = drag.currH;
        }
      }

      const x = offsetX + bx * dispW;
      const y = offsetY + by * dispH;
      const w = bw * dispW;
      const h = bh * dispH;

      ctx.save();
      if (box.dimmed) {
        ctx.globalAlpha = 0.28;
      }

      // Fill tint
      const fillAlpha = box.highlighted ? 0.24 : isSelected ? 0.18 : isHovered ? 0.12 : 0.05;
      ctx.fillStyle = hexToRgba(cls.color, fillAlpha);
      ctx.fillRect(x, y, w, h);

      // Stroke
      const isAiUnreviewed = box.reviewStatus === 'ai';
      ctx.strokeStyle = cls.color;
      ctx.lineWidth = box.highlighted ? 3 : isSelected ? 2.5 : 1.75;
      if (box.dashed || isAiUnreviewed) {
        ctx.setLineDash([6, 4]);
      } else {
        ctx.setLineDash([]);
      }
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);

      // Subtle corner ticks on selected or highlighted box for mission-control precision
      if (isSelected || box.highlighted) {
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 1;
        ctx.strokeRect(x - 1.5, y - 1.5, w + 3, h + 3);
      }

      // Optional SAM 2 segmentation mask contour overlay
      if (box.polygon && box.polygon.length >= 3) {
        ctx.beginPath();
        box.polygon.forEach((pt, idx) => {
          const px = offsetX + pt[0] * dispW;
          const py = offsetY + pt[1] * dispH;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.fillStyle = hexToRgba(cls.color, isSelected ? 0.22 : 0.11);
        ctx.fill();
        ctx.strokeStyle = hexToRgba(cls.color, 0.85);
        ctx.lineWidth = 1.25;
        ctx.stroke();
      }

      // Compact rectangular label tag with provenance + confidence score
      if (showLabels) {
        const suffix =
          box.badgeText ??
          (box.reviewStatus === 'ai'
            ? 'AI'
            : box.reviewStatus === 'human-reviewed'
              ? 'HR'
              : box.reviewStatus === 'human'
                ? 'H'
                : '');
        const confText =
          typeof box.confidence === 'number' && Number.isFinite(box.confidence)
            ? ` ${Math.round(box.confidence * 100)}%`
            : '';
        const samTag = box.refinedBySam2 ? ' · SAM2' : '';
        const labelText = suffix
          ? `${cls.label} · ${suffix}${confText}${samTag}`
          : `${cls.label}${confText}`;
        ctx.font = '600 11px "JetBrains Mono", monospace';
        const metrics = ctx.measureText(labelText);
        const tagPadX = 6;
        const tagH = 18;
        const tagW = metrics.width + tagPadX * 2;
        const tagX = Math.max(offsetX, Math.min(offsetX + dispW - tagW, x));
        const tagY = y - tagH >= offsetY ? y - tagH : y + 1;

        ctx.fillStyle = cls.color;
        ctx.fillRect(tagX, tagY, tagW, tagH);

        ctx.fillStyle = cls.textColor;
        ctx.textBaseline = 'middle';
        ctx.fillText(labelText, tagX + tagPadX, tagY + tagH / 2 + 0.5);
      }

      // Draw 8 resize handles if selected and editable
      if (isSelected && !readOnly) {
        const handles = [
          { hx: x, hy: y },
          { hx: x + w / 2, hy: y },
          { hx: x + w, hy: y },
          { hx: x + w, hy: y + h / 2 },
          { hx: x + w, hy: y + h },
          { hx: x + w / 2, hy: y + h },
          { hx: x, hy: y + h },
          { hx: x, hy: y + h / 2 },
        ];
        for (const pt of handles) {
          ctx.fillStyle = '#1A1A1A';
          ctx.fillRect(pt.hx - 4, pt.hy - 4, 8, 8);
          ctx.strokeStyle = cls.color;
          ctx.lineWidth = 1.75;
          ctx.strokeRect(pt.hx - 4, pt.hy - 4, 8, 8);
        }
      }

      ctx.restore();
    };

    // Render non-selected boxes first, then selected box on top
    for (const b of boxes) {
      if (b.id !== selectedBoxId) {
        drawBox(b, false, b.id === hoveredBoxId);
      }
    }
    if (overlayBoxes) {
      for (const ob of overlayBoxes) {
        drawBox(ob, false, false);
      }
    }
    const selected = boxes.find((b) => b.id === selectedBoxId);
    if (selected) {
      drawBox(selected, true, selected.id === hoveredBoxId);
    }

    // Active drawing box preview
    const drag = dragRef.current;
    if (drag && drag.mode === 'draw') {
      const cls = CLASS_BY_ID[activeClassId];
      const rx = Math.min(drag.startNormX, drag.currNormX);
      const ry = Math.min(drag.startNormY, drag.currNormY);
      const rw = Math.abs(drag.currNormX - drag.startNormX);
      const rh = Math.abs(drag.currNormY - drag.startNormY);

      const x = offsetX + rx * dispW;
      const y = offsetY + ry * dispH;
      const w = rw * dispW;
      const h = rh * dispH;

      ctx.fillStyle = hexToRgba(cls.color, 0.16);
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = cls.color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);

      const pxW = Math.round(rw * (img.naturalWidth || imageWidth));
      const pxH = Math.round(rh * (img.naturalHeight || imageHeight));
      const previewLabel = `${cls.label}  ${pxW}×${pxH}`;
      ctx.font = '600 11px "JetBrains Mono", monospace';
      const tw = ctx.measureText(previewLabel).width + 12;
      ctx.fillStyle = cls.color;
      ctx.fillRect(x, Math.max(offsetY, y - 19), tw, 18);
      ctx.fillStyle = cls.textColor;
      ctx.textBaseline = 'middle';
      ctx.fillText(previewLabel, x + 6, Math.max(offsetY, y - 19) + 9.5);
    }

    // Precision crosshair when in draw mode over image
    if (
      !readOnly &&
      tool === 'draw' &&
      !spacePressed &&
      mouseNorm &&
      mouseNorm.x >= 0 &&
      mouseNorm.x <= 1 &&
      mouseNorm.y >= 0 &&
      mouseNorm.y <= 1 &&
      (!drag || drag.mode === 'draw')
    ) {
      const cx = offsetX + mouseNorm.x * dispW;
      const cy = offsetY + mouseNorm.y * dispH;
      ctx.save();
      ctx.strokeStyle = 'rgba(241, 245, 249, 0.25)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(cx, offsetY);
      ctx.lineTo(cx, offsetY + dispH);
      ctx.moveTo(offsetX, cy);
      ctx.lineTo(offsetX + dispW, cy);
      ctx.stroke();
      ctx.restore();
    }
  }, [
    containerSize,
    imageReady,
    boxes,
    overlayBoxes,
    selectedBoxId,
    hoveredBoxId,
    activeClassId,
    showLabels,
    tool,
    spacePressed,
    mouseNorm,
    readOnly,
    getImageViewport,
    imageWidth,
    imageHeight,
    renderTick,
  ]);

  const getCanvasPoint = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return {
      cx: e.clientX - rect.left,
      cy: e.clientY - rect.top,
    };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!imageReady) return;
    const { cx, cy } = getCanvasPoint(e);

    // Middle click, pan tool, or spacebar => pan
    if (e.button === 1 || tool === 'pan' || spacePressed) {
      e.preventDefault();
      dragRef.current = {
        mode: 'pan',
        startClientX: e.clientX,
        startClientY: e.clientY,
        origPanX: pan.x,
        origPanY: pan.y,
      };
      setCursorStyle('grabbing');
      return;
    }

    if (e.button !== 0) return;

    // 1. Check resize handles on selected box
    const handle = hitTestHandle(cx, cy);
    if (handle && selectedBoxId && !readOnly) {
      const box = boxes.find((b) => b.id === selectedBoxId);
      if (box) {
        dragRef.current = {
          mode: 'resize',
          boxId: box.id,
          handle,
          origX: box.x,
          origY: box.y,
          origW: box.width,
          origH: box.height,
          currX: box.x,
          currY: box.y,
          currW: box.width,
          currH: box.height,
          moved: false,
        };
        return;
      }
    }

    const norm = screenToNorm(cx, cy);
    const inImage = norm.x >= 0 && norm.x <= 1 && norm.y >= 0 && norm.y <= 1;

    // 2. Check existing box hit (unless Shift is held to force drawing nested box)
    if (!e.shiftKey) {
      const hit = hitTestBox(norm.x, norm.y);
      if (hit) {
        onSelectBox?.(hit.id);
        if (!readOnly) {
          dragRef.current = {
            mode: 'move',
            boxId: hit.id,
            startNormX: norm.x,
            startNormY: norm.y,
            origX: hit.x,
            origY: hit.y,
            origW: hit.width,
            origH: hit.height,
            currX: hit.x,
            currY: hit.y,
            moved: false,
          };
          setCursorStyle('move');
        }
        return;
      }
    }

    // 3. Clicked empty space -> deselect, and start drawing if draw tool active
    onSelectBox?.(null);
    if (!readOnly && tool === 'draw' && inImage) {
      const clampedX = Math.max(0, Math.min(1, norm.x));
      const clampedY = Math.max(0, Math.min(1, norm.y));
      dragRef.current = {
        mode: 'draw',
        startNormX: clampedX,
        startNormY: clampedY,
        currNormX: clampedX,
        currNormY: clampedY,
      };
      triggerRedraw();
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!imageReady) return;
    const { cx, cy } = getCanvasPoint(e);
    const norm = screenToNorm(cx, cy);
    setMouseNorm(norm);

    const drag = dragRef.current;
    if (drag) {
      if (drag.mode === 'pan') {
        setPan({
          x: drag.origPanX + (e.clientX - drag.startClientX),
          y: drag.origPanY + (e.clientY - drag.startClientY),
        });
        return;
      }

      if (drag.mode === 'draw') {
        drag.currNormX = Math.max(0, Math.min(1, norm.x));
        drag.currNormY = Math.max(0, Math.min(1, norm.y));
        triggerRedraw();
        return;
      }

      if (drag.mode === 'move') {
        const dx = norm.x - drag.startNormX;
        const dy = norm.y - drag.startNormY;
        if (Math.abs(dx) > 0.001 || Math.abs(dy) > 0.001) drag.moved = true;
        drag.currX = Math.max(0, Math.min(1 - drag.origW, drag.origX + dx));
        drag.currY = Math.max(0, Math.min(1 - drag.origH, drag.origY + dy));
        triggerRedraw();
        return;
      }

      if (drag.mode === 'resize') {
        const clampedX = Math.max(0, Math.min(1, norm.x));
        const clampedY = Math.max(0, Math.min(1, norm.y));
        let x1 = drag.origX;
        let y1 = drag.origY;
        let x2 = drag.origX + drag.origW;
        let y2 = drag.origY + drag.origH;

        if (drag.handle.includes('w')) x1 = Math.min(x2 - MIN_NORM_SIZE, clampedX);
        if (drag.handle.includes('e')) x2 = Math.max(x1 + MIN_NORM_SIZE, clampedX);
        if (drag.handle.includes('n')) y1 = Math.min(y2 - MIN_NORM_SIZE, clampedY);
        if (drag.handle.includes('s')) y2 = Math.max(y1 + MIN_NORM_SIZE, clampedY);

        drag.currX = x1;
        drag.currY = y1;
        drag.currW = x2 - x1;
        drag.currH = y2 - y1;
        drag.moved = true;
        triggerRedraw();
        return;
      }
    }

    // Hover cursors
    if (tool === 'pan' || spacePressed) {
      setCursorStyle('grab');
      setHoveredBoxId(null);
      return;
    }

    const handle = hitTestHandle(cx, cy);
    if (handle) {
      setCursorStyle(HANDLE_CURSORS[handle]);
      return;
    }

    const hit = hitTestBox(norm.x, norm.y);
    setHoveredBoxId(hit?.id ?? null);
    if (hit && !readOnly) {
      setCursorStyle(hit.id === selectedBoxId ? 'move' : 'pointer');
    } else if (tool === 'draw' && !readOnly) {
      setCursorStyle('crosshair');
    } else {
      setCursorStyle('default');
    }
  };

  const finishDrag = useCallback(() => {
    const drag = dragRef.current;
    if (!drag) return;
    dragRef.current = null;

    if (drag.mode === 'draw' && onCreateBox) {
      const x = Math.min(drag.startNormX, drag.currNormX);
      const y = Math.min(drag.startNormY, drag.currNormY);
      const width = Math.abs(drag.currNormX - drag.startNormX);
      const height = Math.abs(drag.currNormY - drag.startNormY);
      if (width >= MIN_NORM_SIZE && height >= MIN_NORM_SIZE) {
        onCreateBox({
          x: Number(x.toFixed(5)),
          y: Number(y.toFixed(5)),
          width: Number(width.toFixed(5)),
          height: Number(height.toFixed(5)),
          classId: activeClassId,
        });
      }
    } else if (drag.mode === 'move' && drag.moved && onUpdateBox) {
      onUpdateBox(drag.boxId, {
        x: Number(drag.currX.toFixed(5)),
        y: Number(drag.currY.toFixed(5)),
        width: drag.origW,
        height: drag.origH,
      });
    } else if (drag.mode === 'resize' && drag.moved && onUpdateBox) {
      onUpdateBox(drag.boxId, {
        x: Number(drag.currX.toFixed(5)),
        y: Number(drag.currY.toFixed(5)),
        width: Number(drag.currW.toFixed(5)),
        height: Number(drag.currH.toFixed(5)),
      });
    }

    setCursorStyle(tool === 'pan' || spacePressed ? 'grab' : tool === 'draw' && !readOnly ? 'crosshair' : 'default');
    triggerRedraw();
  }, [activeClassId, onCreateBox, onUpdateBox, readOnly, spacePressed, tool, triggerRedraw]);

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!imageReady) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    const nextZoom = Math.max(0.5, Math.min(6, zoom * factor));
    const rect = canvasRef.current!.getBoundingClientRect();
    const cx = e.clientX - rect.left - containerSize.width / 2;
    const cy = e.clientY - rect.top - containerSize.height / 2;
    const scaleRatio = nextZoom / zoom;
    setPan({
      x: cx - (cx - pan.x) * scaleRatio,
      y: cy - (cy - pan.y) * scaleRatio,
    });
    setZoom(nextZoom);
  };

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const clampedCursorX = mouseNorm ? Math.max(0, Math.min(1, mouseNorm.x)) : null;
  const clampedCursorY = mouseNorm ? Math.max(0, Math.min(1, mouseNorm.y)) : null;

  return (
    <div ref={containerRef} className="relative flex-1 w-full h-full overflow-hidden bg-[#1A1A1A] select-none">
      {!imageBlob && emptyState ? (
        <div className="absolute inset-0 flex items-center justify-center p-6">{emptyState}</div>
      ) : (
        <>
          <canvas
            ref={canvasRef}
            className="block w-full h-full"
            style={{ cursor: cursorStyle }}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={finishDrag}
            onMouseLeave={() => {
              setMouseNorm(null);
              if (dragRef.current) finishDrag();
            }}
            onWheel={handleWheel}
          />

          {/* Compact Canvas Controls HUD (top-right inside stage) */}
          <div className="absolute top-3 right-3 flex items-center gap-1 bg-[#222222]/95 border border-[#4A4A4A] rounded-md p-1">
            {!readOnly && (
              <>
                <button
                  type="button"
                  onClick={() => setTool('draw')}
                  title="Draw / Edit Mode (Shift+Drag to draw inside existing box)"
                  className={`flex items-center gap-1.5 px-2 py-1 text-xs rounded transition-colors whitespace-nowrap shrink-0 ${
                    tool === 'draw'
                      ? 'bg-[#EE6F0C] text-[#1A1A1A] font-semibold'
                      : 'text-[#B5B5B5] hover:text-[#FFFFFF] hover:bg-[#2F2F2F]'
                  }`}
                >
                  <Crosshair className="w-3.5 h-3.5" />
                  <span>Draw</span>
                </button>
                <button
                  type="button"
                  onClick={() => setTool('select')}
                  title="Select & Move Mode"
                  className={`flex items-center gap-1.5 px-2 py-1 text-xs rounded transition-colors whitespace-nowrap shrink-0 ${
                    tool === 'select'
                      ? 'bg-[#EE6F0C] text-[#1A1A1A] font-semibold'
                      : 'text-[#B5B5B5] hover:text-[#FFFFFF] hover:bg-[#2F2F2F]'
                  }`}
                >
                  <MousePointer2 className="w-3.5 h-3.5" />
                  <span>Select</span>
                </button>
              </>
            )}
            <button
              type="button"
              onClick={() => setTool('pan')}
              title="Pan Canvas (or hold Space)"
              className={`flex items-center gap-1.5 px-2 py-1 text-xs rounded transition-colors whitespace-nowrap shrink-0 ${
                tool === 'pan' || spacePressed
                  ? 'bg-[#EE6F0C] text-[#1A1A1A] font-semibold'
                  : 'text-[#B5B5B5] hover:text-[#FFFFFF] hover:bg-[#2F2F2F]'
              }`}
            >
              <Hand className="w-3.5 h-3.5" />
              <span>Pan</span>
            </button>
            <div className="w-px h-4 bg-[#3A3A3A] mx-0.5" />
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.5, z / 1.25))}
              title="Zoom Out"
              className="p-1 text-[#B5B5B5] hover:text-[#FFFFFF] hover:bg-[#2F2F2F] rounded transition-colors"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <span className="px-1.5 text-[11px] font-mono tabular-nums text-[#E6E6E6] min-w-[44px] text-center">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(6, z * 1.25))}
              title="Zoom In"
              className="p-1 text-[#B5B5B5] hover:text-[#FFFFFF] hover:bg-[#2F2F2F] rounded transition-colors"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={resetView}
              title="Fit to Viewport"
              className="p-1 text-[#B5B5B5] hover:text-[#FFFFFF] hover:bg-[#2F2F2F] rounded transition-colors"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Coordinate Readout (bottom-left inside stage) */}
          <div className="absolute bottom-3 left-3 flex items-center gap-3 px-2.5 py-1 bg-[#222222]/95 border border-[#3A3A3A] rounded text-[11px] font-mono tabular-nums text-[#B5B5B5] pointer-events-none">
            <span>
              {imageWidth}×{imageHeight}px
            </span>
            <span className="text-[#4A4A4A]" aria-hidden="true">
              /
            </span>
            <span>
              {clampedCursorX !== null && clampedCursorY !== null
                ? `x:${clampedCursorX.toFixed(3)} y:${clampedCursorY.toFixed(3)}`
                : 'x:0.000 y:0.000'}
            </span>
            {!readOnly && (
              <>
                <span className="text-[#4A4A4A] hidden xl:inline" aria-hidden="true">
                  /
                </span>
                <span className="hidden xl:inline text-[#888888]">
                  Shift+Drag nested · Space+Drag pan
                </span>
              </>
            )}
          </div>

          {/* Local Open-Source AI Inference Scanning State */}
          {isPreAnnotating && (
            <div className="absolute inset-0 bg-[#1A1A1A]/65 backdrop-blur-[1px] flex flex-col items-center justify-center pointer-events-auto z-20">
              <div className="absolute inset-0 overflow-hidden pointer-events-none">
                <div className="w-full h-16 bg-gradient-to-b from-transparent via-[#F59A1B]/30 to-[#FF6F00]/25 border-b border-[#FF6F00] animate-adas-scan" />
              </div>
              <div className="bg-[#222222] border border-[#4A4A4A] rounded-md px-5 py-3.5 flex items-center gap-3.5">
                <div className="w-4 h-4 border-2 border-[#EE6F0C] border-t-transparent rounded-full animate-spin shrink-0" />
                <div>
                  <p className="text-sm font-medium text-[#FFFFFF]">{preAnnotateLabel}</p>
                  <p className="text-xs text-[#B5B5B5]">
                    OpenCV preprocessing + local open-source neural inference...
                  </p>
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
