import React, { useEffect, useState } from "react";
import {
  Contrast,
  RefreshCw,
  Upload,
  ZoomIn,
} from "lucide-react";
import type { AnalyzeResponse } from "../../types/diagnosis";

interface XRayViewportProps {
  scan: AnalyzeResponse | null;
  isLoading: boolean;
  onUploadFile: (file: File) => void;
}

type ViewportMode = "original" | "overlay" | "side_by_side";

export const XRayViewport: React.FC<XRayViewportProps> = ({
  scan,
  isLoading,
  onUploadFile,
}) => {
  const [viewMode, setViewMode] = useState<ViewportMode>("overlay");
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(65);
  const [invertFilter, setInvertFilter] = useState<boolean>(false);
  const [highContrast, setHighContrast] = useState<boolean>(false);
  const [zoomLevel, setZoomLevel] = useState<number>(1);

  useEffect(() => {
    if (!scan) return;
    setZoomLevel(1);
    const pE0 = scan.p_h_given_e0 ?? scan.calibrated_prior;
    if (pE0 < 0.25) {
      setHeatmapOpacity(25);
    } else {
      setHeatmapOpacity(65);
    }
  }, [scan?.scan_id, scan?.p_h_given_e0, scan?.calibrated_prior]);

  const filterString = [
    invertFilter ? "invert(1)" : "",
    highContrast ? "contrast(1.35) brightness(1.04)" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) {
      onUploadFile(file);
    }
  };

  const cycleZoom = () => {
    setZoomLevel((z) => (z === 1 ? 1.25 : z === 1.25 ? 1.5 : 1));
  };

  return (
    <section
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDrop}
      className="flex flex-col h-full w-full bg-[#0E131D] border border-[#1E2736] rounded-md select-none overflow-hidden"
    >
      {/* Top Viewport Header with 3 Mini Thumbnail Switchers */}
      <div className="h-14 px-4 bg-[#111722] border-b border-[#1E2736] flex items-center justify-between shrink-0">
        <div>
          <div className="text-[12px] font-semibold tracking-wider uppercase text-[#F0F6FC]">
            DIAGNOSTIC VIEWPORT • CHEST X-RAY (PA)
          </div>
          <div className="text-[11px] font-mono text-[#8B949E] tabular-nums mt-0.5">
            {scan ? (
              <>
                <span>FILE: {scan.filename}</span>
                <span className="mx-1.5">•</span>
                <span>
                  {scan.dimensions[0]}×{scan.dimensions[1]} px
                </span>
                <span className="mx-1.5">•</span>
                <span>{scan.latency_ms.toFixed(0)} ms</span>
              </>
            ) : (
              <span>Awaiting radiograph input</span>
            )}
          </div>
        </div>

        {scan && (
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setViewMode("original")}
              className={`group flex flex-col items-center p-1 rounded border transition-all ${
                viewMode === "original"
                  ? "bg-[#162238] border-[#2563EB]"
                  : "bg-[#090D14] border-[#1E2736] hover:border-[#8B949E]"
              }`}
            >
              <img
                src={scan.original_b64}
                alt="PA View thumb"
                className="w-8 h-7 object-cover rounded-sm"
              />
              <span className="text-[9px] font-mono text-[#C9D1D9] mt-0.5">
                PA View
              </span>
            </button>

            <button
              type="button"
              onClick={() => setViewMode("overlay")}
              className={`group flex flex-col items-center p-1 rounded border transition-all ${
                viewMode === "overlay"
                  ? "bg-[#162238] border-[#2563EB]"
                  : "bg-[#090D14] border-[#1E2736] hover:border-[#8B949E]"
              }`}
            >
              <img
                src={scan.overlay_b64}
                alt="Grad-CAM thumb"
                className="w-8 h-7 object-cover rounded-sm"
              />
              <span className="text-[9px] font-mono text-[#38BDF8] mt-0.5">
                Grad-CAM
              </span>
            </button>

            <button
              type="button"
              onClick={() => setViewMode("side_by_side")}
              className={`group flex flex-col items-center p-1 rounded border transition-all ${
                viewMode === "side_by_side"
                  ? "bg-[#162238] border-[#2563EB]"
                  : "bg-[#090D14] border-[#1E2736] hover:border-[#8B949E]"
              }`}
            >
              <img
                src={scan.heatmap_b64}
                alt="Split thumb"
                className="w-8 h-7 object-cover rounded-sm bg-black"
              />
              <span className="text-[9px] font-mono text-[#C9D1D9] mt-0.5">
                Split
              </span>
            </button>
          </div>
        )}
      </div>

      {/* Main Black X-Ray Canvas */}
      <div className="relative flex-1 bg-[#000000] flex items-center justify-center overflow-hidden p-4">
        {scan && (
          <>
            <span className="absolute top-3 left-4 z-10 font-mono text-[12px] tracking-widest text-[#8B949E]/70 pointer-events-none">
              L / R
            </span>
            <span className="absolute top-3 right-5 z-10 font-mono text-[12px] tracking-widest text-[#8B949E]/70 pointer-events-none">
              L / R
            </span>

            {/* Right Ruler Ticks */}
            <div className="absolute right-2.5 top-1/2 -translate-y-1/2 flex flex-col gap-2.5 pointer-events-none opacity-40">
              {Array.from({ length: 11 }).map((_, idx) => (
                <div
                  key={idx}
                  className={`h-[1px] bg-[#8B949E] ml-auto ${
                    idx % 5 === 0 ? "w-3" : "w-1.5"
                  }`}
                />
              ))}
            </div>
          </>
        )}

        {isLoading ? (
          <div className="flex flex-col items-center gap-2 text-[#8B949E] font-mono text-[12px]">
            <RefreshCw size={20} strokeWidth={1.5} className="animate-spin text-[#38BDF8]" />
            <span>Running DenseNet121 & Grad-CAM...</span>
          </div>
        ) : !scan ? (
          <div className="flex flex-col items-center justify-center text-center max-w-xs p-6 border border-dashed border-[#1E2736] rounded bg-[#090D14]">
            <Upload size={22} strokeWidth={1.5} className="text-[#8B949E] mb-2" />
            <p className="text-[13px] font-medium text-[#E6EDF3] mb-1">
              No Radiograph Loaded
            </p>
            <p className="text-[12px] text-[#8B949E]">
              Select a case from the top bar or drop a Chest X-Ray image here.
            </p>
          </div>
        ) : viewMode === "side_by_side" ? (
          <div className="grid grid-cols-2 gap-4 w-full h-full max-h-[calc(100vh-205px)] items-center justify-items-center">
            <div className="relative flex flex-col items-center justify-center w-full h-full border border-[#1E2736] rounded bg-[#000000] p-2 overflow-hidden">
              <span className="absolute bottom-2 left-2 z-10 px-2 py-0.5 text-[10px] font-mono bg-[#0B0F17]/90 text-[#8B949E] border border-[#1E2736] rounded">
                Native View
              </span>
              <img
                src={scan.original_b64}
                alt="Native Chest X-Ray"
                style={{
                  filter: filterString || undefined,
                  transform: `scale(${zoomLevel})`,
                }}
                className="max-h-full max-w-full object-contain select-none transition-transform duration-150"
              />
            </div>

            <div className="relative flex flex-col items-center justify-center w-full h-full border border-[#1E2736] rounded bg-[#000000] p-2 overflow-hidden">
              <span className="absolute bottom-2 left-2 z-10 px-2 py-0.5 text-[10px] font-mono bg-[#0B0F17]/90 text-[#38BDF8] border border-[#1E2736] rounded tabular-nums">
                Grad-CAM ({heatmapOpacity}%)
              </span>
              <div
                style={{ transform: `scale(${zoomLevel})` }}
                className="relative flex items-center justify-center max-h-full max-w-full aspect-square h-full transition-transform duration-150"
              >
                <img
                  src={scan.original_b64}
                  alt="Base Chest X-Ray"
                  style={{ filter: filterString || undefined }}
                  className="w-full h-full object-contain select-none"
                />
                <img
                  src={scan.heatmap_b64}
                  alt="Grad-CAM Heatmap"
                  style={{ opacity: heatmapOpacity / 100 }}
                  className="absolute inset-0 w-full h-full object-contain pointer-events-none select-none transition-opacity duration-75"
                />
              </div>
            </div>
          </div>
        ) : (
          <div
            style={{ transform: `scale(${zoomLevel})` }}
            className="relative flex items-center justify-center h-full max-h-[calc(100vh-205px)] aspect-square transition-transform duration-150"
          >
            <img
              src={scan.original_b64}
              alt="Chest X-Ray"
              style={{ filter: filterString || undefined }}
              className="w-full h-full object-contain select-none rounded"
            />
            <img
              src={scan.heatmap_b64}
              alt="Grad-CAM Heatmap"
              style={{
                opacity: viewMode === "overlay" ? heatmapOpacity / 100 : 0,
              }}
              className="absolute inset-0 w-full h-full object-contain pointer-events-none select-none rounded transition-opacity duration-75"
            />
          </div>
        )}

        {/* Floating Docked Bottom Control Bar */}
        <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-3 px-3 py-1.5 rounded-md bg-[#0E1420]/95 border border-[#263244]">
          <div className="flex items-center bg-[#080B11] p-0.5 rounded border border-[#1E2736]">
            <button
              type="button"
              disabled={!scan}
              onClick={() => setViewMode("original")}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                viewMode === "original"
                  ? "bg-[#2563EB] text-[#FFFFFF]"
                  : "text-[#8B949E] hover:text-[#E6EDF3]"
              } disabled:opacity-40`}
            >
              Native View
            </button>

            <button
              type="button"
              disabled={!scan}
              onClick={() => setViewMode("overlay")}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                viewMode === "overlay"
                  ? "bg-[#2563EB] text-[#FFFFFF]"
                  : "text-[#8B949E] hover:text-[#E6EDF3]"
              } disabled:opacity-40`}
            >
              Grad-CAM Overlay
            </button>

            <button
              type="button"
              disabled={!scan}
              onClick={() => setViewMode("side_by_side")}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                viewMode === "side_by_side"
                  ? "bg-[#2563EB] text-[#FFFFFF]"
                  : "text-[#8B949E] hover:text-[#E6EDF3]"
              } disabled:opacity-40`}
            >
              Side-by-Side
            </button>
          </div>

          <div className="flex flex-col items-center px-2 border-l border-r border-[#1E2736]">
            <span className="text-[10px] font-mono text-[#C9D1D9] tabular-nums mb-0.5">
              Heatmap Opacity: {heatmapOpacity}%
            </span>
            <input
              type="range"
              min={0}
              max={100}
              value={heatmapOpacity}
              disabled={!scan || viewMode === "original"}
              onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
              className="w-28 h-1 bg-[#1E2736] accent-[#38BDF8] rounded cursor-pointer disabled:opacity-40"
            />
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!scan}
              onClick={() => setInvertFilter((v) => !v)}
              className={`flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium border transition-colors ${
                invertFilter
                  ? "bg-[#2563EB]/25 text-[#38BDF8] border-[#2563EB]"
                  : "bg-[#131B26] text-[#C9D1D9] hover:text-white border-[#263244]"
              } disabled:opacity-40`}
            >
              <RefreshCw size={11} strokeWidth={1.75} />
              <span>Invert</span>
            </button>

            <button
              type="button"
              disabled={!scan}
              onClick={() => setHighContrast((v) => !v)}
              className={`flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium border transition-colors ${
                highContrast
                  ? "bg-[#2563EB]/25 text-[#38BDF8] border-[#2563EB]"
                  : "bg-[#131B26] text-[#C9D1D9] hover:text-white border-[#263244]"
              } disabled:opacity-40`}
            >
              <Contrast size={11} strokeWidth={1.75} />
              <span>Contrast</span>
            </button>

            <button
              type="button"
              disabled={!scan}
              onClick={cycleZoom}
              className={`flex items-center gap-1 px-2.5 py-1 rounded text-[11px] font-medium border transition-colors tabular-nums ${
                zoomLevel > 1
                  ? "bg-[#2563EB]/25 text-[#38BDF8] border-[#2563EB]"
                  : "bg-[#131B26] text-[#C9D1D9] hover:text-white border-[#263244]"
              } disabled:opacity-40`}
            >
              <ZoomIn size={11} strokeWidth={1.75} />
              <span>{zoomLevel === 1 ? "Zoom" : `${Math.round(zoomLevel * 100)}%`}</span>
            </button>
          </div>
        </div>
      </div>
    </section>
  );
};
