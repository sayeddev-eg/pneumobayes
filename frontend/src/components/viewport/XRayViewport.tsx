import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  Contrast,
  Eye,
  Layers,
  MoveHorizontal,
  RefreshCw,
  SlidersHorizontal,
  Upload,
  ZoomIn,
} from "lucide-react";
import type { AnalyzeResponse } from "../../types/diagnosis";

interface XRayViewportProps {
  scan: AnalyzeResponse | null;
  isLoading: boolean;
  onUploadFile: (file: File) => void;
}

type ViewportMode = "compare" | "overlay" | "original";

export const XRayViewport: React.FC<XRayViewportProps> = ({
  scan,
  isLoading,
  onUploadFile,
}) => {
  const [viewMode, setViewMode] = useState<ViewportMode>("compare");
  const [splitPct, setSplitPct] = useState<number>(52);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);
  const [isDragOverFile, setIsDragOverFile] = useState<boolean>(false);
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(68);
  const [invertFilter, setInvertFilter] = useState<boolean>(false);
  const [highContrast, setHighContrast] = useState<boolean>(false);
  const [zoomLevel, setZoomLevel] = useState<number>(1);
  const stageRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!scan) return;
    setZoomLevel(1);
    setSplitPct(52);
    const pE0 = scan.p_h_given_e0 ?? scan.calibrated_prior;
    setHeatmapOpacity(pE0 < 0.25 ? 35 : 70);
  }, [scan?.scan_id, scan?.p_h_given_e0, scan?.calibrated_prior]);

  const filterString = [
    invertFilter ? "invert(1)" : "",
    highContrast ? "contrast(1.3) brightness(1.04)" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const updateSplitFromClientX = (clientX: number) => {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(4, Math.min(96, pct)));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (viewMode !== "compare" || !scan) return;
    setIsDraggingSplit(true);
    e.currentTarget.setPointerCapture(e.pointerId);
    updateSplitFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDraggingSplit || viewMode !== "compare") return;
    updateSplitFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (isDraggingSplit) {
      setIsDraggingSplit(false);
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOverFile(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onUploadFile(file);
  };

  const cycleZoom = () => {
    setZoomLevel((z) => (z === 1 ? 1.25 : z === 1.25 ? 1.5 : 1));
  };

  return (
    <section
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragOverFile(true);
      }}
      onDragLeave={() => setIsDragOverFile(false)}
      onDrop={handleDrop}
      className={`glass-card relative flex flex-col w-full rounded-2xl overflow-hidden select-none transition-colors ${
        isDragOverFile ? "ring-2 ring-[#38BDF8]" : ""
      }`}
    >
      {/* Top Studio Header */}
      <div className="px-5 py-3.5 border-b border-[#3E4F69]/70 flex items-center justify-between gap-3 flex-wrap shrink-0">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="text-[13.5px] font-semibold text-[#F1F5F9]">
              Chest Radiograph Studio
            </span>
            {scan && (
              <span className="px-2 py-0.5 rounded-full text-[10.5px] font-mono bg-[#1F2A3B] text-[#7DD3FC] border border-[#38BDF8]/35 tabular-nums">
                {scan.latency_ms.toFixed(0)} ms
              </span>
            )}
          </div>
          <div className="text-[11px] font-mono text-[#9FB0C7] truncate mt-0.5">
            {scan
              ? `${scan.filename} • ${scan.dimensions[0]}×${scan.dimensions[1]} px • denseblock4`
              : "Select a sample case above or drop a chest X-ray here"}
          </div>
        </div>

        {/* Mode Switcher */}
        <div className="flex items-center gap-1 p-1 rounded-full bg-[#1F2A3B] border border-[#3E4F69]">
          {(
            [
              { id: "compare", label: "Compare", icon: <SlidersHorizontal size={12} /> },
              { id: "overlay", label: "Overlay", icon: <Layers size={12} /> },
              { id: "original", label: "Original", icon: <Eye size={12} /> },
            ] as const
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              disabled={!scan}
              onClick={() => setViewMode(m.id)}
              className={`flex items-center gap-1.5 px-3 py-1 rounded-full text-[11.5px] font-medium transition-all disabled:opacity-40 ${
                viewMode === m.id
                  ? "bg-[#38BDF8] text-[#1E2736] font-semibold"
                  : "text-[#CBD5E1] hover:text-[#F1F5F9]"
              }`}
            >
              {m.icon}
              <span>{m.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Radiograph Stage — Deep Charcoal for Optimal X-Ray Contrast */}
      <div className="relative bg-[#111722] flex items-center justify-center overflow-hidden p-5 pb-16 min-h-[420px]">
        <AnimatePresence>
          {isDragOverFile && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-4 z-30 rounded-2xl border-2 border-dashed border-[#38BDF8] bg-[#1E2736]/85 backdrop-blur-md flex flex-col items-center justify-center gap-2 text-[#7DD3FC]"
            >
              <Upload size={28} />
              <span className="text-sm font-semibold">Drop chest X-ray to analyze</span>
            </motion.div>
          )}
        </AnimatePresence>

        {!scan && !isLoading ? (
          <div className="flex flex-col items-center justify-center text-center max-w-xs p-8 rounded-2xl border border-dashed border-[#3E4F69] bg-[#1F2A3B]/60">
            <div className="w-12 h-12 rounded-2xl bg-[#263245] border border-[#38BDF8]/30 flex items-center justify-center text-[#7DD3FC] mb-3">
              <Upload size={22} />
            </div>
            <p className="text-sm font-semibold text-[#F1F5F9] mb-1">
              No Radiograph Loaded
            </p>
            <p className="text-xs text-[#9FB0C7]">
              Choose a sample scan above or drag and drop a JPEG/PNG chest X-ray.
            </p>
          </div>
        ) : (
          <div
            ref={stageRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            style={{ transform: `scale(${zoomLevel})` }}
            className={`relative aspect-square w-full max-w-[460px] rounded-xl overflow-hidden shadow-2xl shadow-black/50 ring-1 ring-[#3E4F69]/60 transition-transform duration-200 ${
              viewMode === "compare" && scan ? "cursor-ew-resize" : ""
            }`}
          >
            {scan && (
              <>
                <img
                  src={scan.original_b64}
                  alt="Original Chest X-Ray"
                  draggable={false}
                  style={{ filter: filterString || undefined }}
                  className="w-full h-full object-contain select-none"
                />

                {viewMode === "compare" && (
                  <>
                    <div
                      className="absolute inset-0 pointer-events-none"
                      style={{
                        clipPath: `inset(0 ${100 - splitPct}% 0 0)`,
                      }}
                    >
                      <img
                        src={scan.overlay_b64}
                        alt="Grad-CAM Overlay"
                        draggable={false}
                        className="w-full h-full object-contain select-none"
                      />
                    </div>

                    <div
                      className="absolute top-0 bottom-0 w-[2px] bg-[#38BDF8] shadow-[0_0_14px_rgba(56,189,248,0.85)] pointer-events-none"
                      style={{ left: `${splitPct}%` }}
                    >
                      <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-8 h-8 rounded-full bg-[#1E2736] border-2 border-[#38BDF8] text-[#7DD3FC] flex items-center justify-center shadow-lg">
                        <MoveHorizontal size={14} />
                      </div>
                    </div>

                    <span className="absolute top-3 left-3 px-2.5 py-1 rounded-full text-[10.5px] font-mono glass-pill text-[#7DD3FC] pointer-events-none">
                      Grad-CAM
                    </span>
                    <span className="absolute top-3 right-3 px-2.5 py-1 rounded-full text-[10.5px] font-mono glass-pill text-[#F1F5F9] pointer-events-none">
                      Original
                    </span>
                  </>
                )}

                {viewMode === "overlay" && (
                  <img
                    src={scan.heatmap_b64}
                    alt="Grad-CAM Heatmap"
                    draggable={false}
                    style={{ opacity: heatmapOpacity / 100 }}
                    className="absolute inset-0 w-full h-full object-contain pointer-events-none select-none transition-opacity duration-100"
                  />
                )}
              </>
            )}

            <AnimatePresence>
              {isLoading && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="absolute inset-0 z-20 bg-[#1E2736]/65 backdrop-blur-[2px] flex flex-col items-center justify-center"
                >
                  <motion.div
                    initial={{ top: "0%" }}
                    animate={{ top: ["0%", "96%", "0%"] }}
                    transition={{ duration: 1.8, repeat: Infinity, ease: "easeInOut" }}
                    className="absolute left-0 right-0 h-1 bg-gradient-to-r from-transparent via-[#38BDF8] to-transparent shadow-[0_0_20px_rgba(56,189,248,0.9)]"
                  />
                  <div className="glass-pill px-4 py-2 rounded-full flex items-center gap-2 text-xs font-mono text-[#7DD3FC]">
                    <RefreshCw size={14} className="animate-spin" />
                    <span>Running DenseNet121 &amp; Grad-CAM…</span>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        )}

        {/* Floating Bottom Controls Pill */}
        <div className="absolute bottom-3.5 left-1/2 -translate-x-1/2 z-20 glass-pill rounded-full px-3.5 py-1.5 flex items-center gap-3 shadow-lg">
          {viewMode === "overlay" ? (
            <div className="flex items-center gap-2.5 pr-2 border-r border-[#3E4F69]">
              <span className="text-[11px] font-mono text-[#CBD5E1] tabular-nums whitespace-nowrap">
                Opacity {heatmapOpacity}%
              </span>
              <input
                type="range"
                min={0}
                max={100}
                value={heatmapOpacity}
                disabled={!scan}
                onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                className="w-24 sleek-slider disabled:opacity-40"
              />
            </div>
          ) : viewMode === "compare" ? (
            <span className="text-[11px] text-[#CBD5E1] pr-2 border-r border-[#3E4F69] hidden sm:inline">
              Drag across scan to compare
            </span>
          ) : null}

          <button
            type="button"
            disabled={!scan}
            onClick={() => setInvertFilter((v) => !v)}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium transition-colors disabled:opacity-40 ${
              invertFilter
                ? "bg-[#38BDF8] text-[#1E2736] font-semibold"
                : "text-[#CBD5E1] hover:text-[#F1F5F9]"
            }`}
          >
            <RefreshCw size={12} />
            <span>Invert</span>
          </button>

          <button
            type="button"
            disabled={!scan}
            onClick={() => setHighContrast((v) => !v)}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium transition-colors disabled:opacity-40 ${
              highContrast
                ? "bg-[#38BDF8] text-[#1E2736] font-semibold"
                : "text-[#CBD5E1] hover:text-[#F1F5F9]"
            }`}
          >
            <Contrast size={12} />
            <span>Contrast</span>
          </button>

          <button
            type="button"
            disabled={!scan}
            onClick={cycleZoom}
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium tabular-nums transition-colors disabled:opacity-40 ${
              zoomLevel > 1
                ? "bg-[#38BDF8] text-[#1E2736] font-semibold"
                : "text-[#CBD5E1] hover:text-[#F1F5F9]"
            }`}
          >
            <ZoomIn size={12} />
            <span>{zoomLevel === 1 ? "Zoom" : `${Math.round(zoomLevel * 100)}%`}</span>
          </button>
        </div>
      </div>
    </section>
  );
};
