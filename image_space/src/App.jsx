import React, { useEffect, useRef, useState, useMemo } from 'react';
import {
  Database, X, Grid, Magnet, Eye, EyeOff,
  ZoomIn, ZoomOut, Maximize2,
  Palette, Info, BookOpen,
  ChevronLeft, ChevronRight, Filter, ChevronDown,
  Clock, SlidersHorizontal
} from 'lucide-react';

const THUMB_SIZE = 64;
const ATLAS_SIZE = 4096;
const SPATIAL_CELL_SIZE = 120;
// Deepest zoom allowed (world-to-screen scale). The zoom readout is relative to
// this, so the limit reads as 100%. Beyond it thumbnails would only get blurrier.
const MAX_ZOOM = 0.8;
// Display names for computed scores, shared by the range sliders and the detail panel.
const SCORE_LABELS = {
  brightness: 'Brightness',
  complexity: 'Complexity',
  edge_density: 'Edge Density',
  outlier_score: 'Uniqueness',
  cluster_confidence: 'Cluster Fit',
};

// BASE_URL is './' (relative) — built dist/ works at any URL without configuration.
const BASE = import.meta.env.BASE_URL;

/* ── Device detection ─────────────────────────── */

// isPhone: actual phones — used for GPU memory / load strategy decisions.
// Only phones skip HD and use MOBILE_PREVIEW_SCALE.
// Tablets (iPad, Android tablets) are NOT phones — they have enough GPU for HD.
const isPhone = (() => {
  // Known phone UA strings (exclude Android tablets)
  if (/iPhone|iPod/i.test(navigator.userAgent)) return true;
  if (/Android(?!.*Tablet|.*Silk)/i.test(navigator.userAgent)) return true;
  // iPadOS 13+ reports as Mac desktop — detect via touch + Mac platform
  if (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1) return false;
  // Fallback: small physical screen + touch (not tablet)
  if (screen.width < 768 && navigator.maxTouchPoints > 1) return true;
  return false;
})();

// isMobile: phones + tablets — used for CPU/throttle/rendering optimizations.
// Covers all touch-first devices regardless of GPU capability.
const isMobile = isPhone
  || /iPad|Android.*Tablet|Silk/i.test(navigator.userAgent)
  || (navigator.maxTouchPoints > 1 && window.innerWidth < 1024);
const MOBILE_MAX_DPR = 1;          // cap pixel ratio on mobile
const MOBILE_ATLAS_SCALE = 0.5;    // downscale 4096→2048 on mobile (4× GPU mem savings)
const MOBILE_CONCURRENCY = 2;      // fewer parallel loads on mobile
const MOBILE_PREVIEW_SCALE = 0.25;

/* ── ImageSpace Logo (Rose Pine Dawn) ─────────── */
const ImageSpaceLogo = ({ size = 40 }) => (
  <svg width={size} height={size} viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
    <rect x="2" y="2" width="36" height="36" rx="4" fill="#f2e9e1" stroke="#286983" strokeWidth="2.5"/>
    <rect x="7" y="7" width="26" height="18" rx="2" fill="#d7827e" stroke="#286983" strokeWidth="1.5"/>
    <circle cx="13" cy="13" r="3" fill="#ea9d34"/>
    <polygon points="11,23 19,14 27,23" fill="#286983"/>
    <polygon points="21,23 27,17 33,23" fill="#56949f"/>
    <rect x="7" y="28" width="10" height="4" rx="1" fill="#286983"/>
    <rect x="19" y="28" width="14" height="4" rx="1" fill="#907aa9"/>
  </svg>
);

/* Live readout (zoom %, FPS) that polls on its own timer, so only this text
   node re-renders instead of the whole App. */
const LiveValue = ({ read, interval = 200 }) => {
  const readRef = useRef(read);
  readRef.current = read;
  const [value, setValue] = useState(() => read());
  useEffect(() => {
    const id = setInterval(() => setValue(readRef.current()), interval);
    return () => clearInterval(id);
  }, [interval]);
  return value;
};

/* ── Detail Panel Thumbnail (proper hooks instead of createRef+setTimeout) ── */
// `res` is the point's current source size; it changes when its atlas is swapped
// between preview and full resolution, which makes the memoised thumb redraw.
const DetailThumb = React.memo(({ point, atlasTextures, displaySize = 128, res, className = 'rounded-xl border border-rp-hlMed mx-auto bg-rp-hlLow' }) => {
  const canvasRef = useRef(null);
  // Backing store in device pixels (capped at 2x) so small thumbs stay sharp on HiDPI.
  const px = Math.round(displaySize * Math.min(2, window.devicePixelRatio || 1));
  useEffect(() => {
    if (!point) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const tex = atlasTextures?.[point.ai];
    if (!tex) return;
    const src = tex.source?.resource;
    if (!src) return;
    ctx.clearRect(0, 0, px, px);
    ctx.drawImage(src, point.drawU, point.drawV, point.drawSize, point.drawSize, 0, 0, px, px);
  }, [point?.ai, point?.drawU, point?.drawV, point?.drawSize, px]);
  return (
    <canvas
      ref={canvasRef}
      width={px}
      height={px}
      className={className}
      style={{ width: displaySize, height: displaySize, imageRendering: 'auto' }}
    />
  );
});

/* ── View Mode Layouts ────────────────────────── */
const LoadPill = ({ progress, msg }) => (
  <div className="bg-rp-surface/90 backdrop-blur-md border border-rp-hlMed rounded-full shadow-rp-lg px-5 py-2 flex items-center gap-3 pointer-events-auto">
    <div className="w-40 h-2 bg-rp-hlMed rounded-full overflow-hidden">
      <div
        className="h-full bg-gradient-to-r from-rp-pine to-rp-foam rounded-full transition-all duration-300 ease-out"
        style={{ width: `${progress}%` }}
      />
    </div>
    <span className="text-xs font-bold text-rp-pine tabular-nums whitespace-nowrap">{msg}</span>
  </div>
);

const VIEW_MODES = {
  tsne: { label: 'UMAP', icon: 'scatter' },
  snap: { label: 'Snap', icon: 'magnet' },
  grid: { label: 'Grid', icon: 'grid' },
  color: { label: 'Color', icon: 'palette' },
  timeline: { label: 'Timeline', icon: 'clock' },
};

function computeLayout(allPoints, mode, visibleSet, thumbSize = THUMB_SIZE, noiseDisplay = 'show') {
  // Reset z-ordering when switching away from t-SNE (grid/color/timeline have flat z)
  if (mode !== 'tsne') {
    for (const p of allPoints) {
      if (p.sprite) p.sprite.zIndex = 0;
    }
  }
  // If visibleSet is provided, only lay out those points and hide the rest.
  const hasFilter = visibleSet && visibleSet.size < allPoints.length;
  const isStableLayout = mode === 'tsne' || mode === 'snap';
  // In stable-layout modes show ALL points in their positions, just dim non-visible
  const points = (hasFilter && !isStableLayout) ? allPoints.filter(p => visibleSet.has(p.id)) : allPoints;
  const n = points.length;

  // Visibility: in stable modes dim non-visible, in other modes hide them.
  // Hide mode always removes raw HDBSCAN noise, even when no other filter is active.
  syncNoiseLayer(noiseDisplay);
  if (hasFilter) {
    for (const p of allPoints) {
      if (noiseDisplay === 'hide' && isNoisePoint(p)) {
        setAlpha(p.sprite, 0);
      } else if (visibleSet.has(p.id)) {
        setAlpha(p.sprite, 1);
        p.sprite.tint = pointTint(p, noiseDisplay);
      } else if (isStableLayout) {
        // Dim but don't hide in stable-layout views
        setAlpha(p.sprite, 0.12);
        p.sprite.tint = 0xcccccc;
      } else {
        setAlpha(p.sprite, 0);
        p.targetX = p.sprite.x;
        p.targetY = p.sprite.y;
      }
    }
  } else {
    for (const p of allPoints) {
      setAlpha(p.sprite, noiseDisplay === 'hide' && isNoisePoint(p) ? 0 : 1);
      p.sprite.tint = pointTint(p, noiseDisplay);
    }
  }

  switch (mode) {
    case 'tsne': {
      for (const p of points) {
        p.targetX = p.tsneX ?? p.originalX;
        p.targetY = p.tsneY ?? p.originalY;
      }
      // Z-depth ordering: images closer to their cluster centroid render on top,
      // creating a "pile of photos" effect in dense regions.
      const cMap = {};
      for (const p of points) {
        const c = p.cluster ?? 0;
        if (c === NOISE_CLUSTER_ID) continue;
        if (!cMap[c]) cMap[c] = { sx: 0, sy: 0, n: 0 };
        cMap[c].sx += p.targetX;
        cMap[c].sy += p.targetY;
        cMap[c].n++;
      }
      for (const c of Object.values(cMap)) {
        c.cx = c.sx / c.n;
        c.cy = c.sy / c.n;
      }
      for (const p of points) {
        const c = cMap[p.cluster ?? 0];
        if (!c) continue;
        const dist = Math.hypot(p.targetX - c.cx, p.targetY - c.cy);
        // Invert: closer to centroid = higher zIndex (rendered on top)
        // Normalize by max distance in cluster to keep values reasonable
        if (!c.maxDist || dist > c.maxDist) c.maxDist = dist;
      }
      for (const p of points) {
        if (!p.sprite) continue;
        const c = cMap[p.cluster ?? 0];
        if (!c) {
          p.sprite.zIndex = -1;
          continue;
        }
        const dist = Math.hypot(p.targetX - c.cx, p.targetY - c.cy);
        const maxD = c.maxDist || 1;
        p.sprite.zIndex = Math.round((1 - dist / maxD) * 1000);
      }
      break;
    }
    case 'snap': {
      // Grid-snapped t-SNE: uses the overlap-removed coordinates (originalX/originalY)
      for (const p of points) {
        p.targetX = p.originalX;
        p.targetY = p.originalY;
      }
      break;
    }
    case 'grid': {
      const cols = Math.ceil(Math.sqrt(n));
      const spacing = thumbSize * 1.4;
      const ox = -(cols * spacing) / 2;
      const oy = -(Math.ceil(n / cols) * spacing) / 2;
      for (let i = 0; i < n; i++) {
        points[i].targetX = ox + (i % cols) * spacing;
        points[i].targetY = oy + Math.floor(i / cols) * spacing;
      }
      break;
    }
    case 'color': {
      // Sort indices by hue then arrange in grid
      const sorted = points
        .map((p, i) => ({ idx: i, hue: p.avgHue ?? 0, sat: p.avgSat ?? 0, lum: p.avgLum ?? 0.5 }))
        .sort((a, b) => a.hue - b.hue || a.lum - b.lum);
      const cols = Math.ceil(Math.sqrt(n));
      const spacing = thumbSize * 1.4;
      const ox = -(cols * spacing) / 2;
      const oy = -(Math.ceil(n / cols) * spacing) / 2;
      for (let i = 0; i < sorted.length; i++) {
        const p = points[sorted[i].idx];
        p.targetX = ox + (i % cols) * spacing;
        p.targetY = oy + Math.floor(i / cols) * spacing;
      }
      break;
    }
    case 'timeline': {
      // Dated images by year, top to bottom; images with no year (timestamp 0)
      // go in a separate block below them.
      const dated = points.filter(p => p.timestamp > 0).sort((a, b) => a.timestamp - b.timestamp);
      const undated = points.filter(p => !(p.timestamp > 0));
      const rowHeight = thumbSize * 1.4;
      const colWidth = thumbSize * 1.4;
      const cols = Math.max(1, Math.ceil(Math.sqrt(n) / 2)); // fewer columns → taller layout
      const ox = -(cols * colWidth) / 2;
      const datedRows = Math.ceil(dated.length / cols);
      const undatedRows = Math.ceil(undated.length / cols);
      const gapRows = datedRows && undatedRows ? Math.max(2, Math.round((datedRows + undatedRows) * 0.03)) : 0;
      const oy = -((datedRows + gapRows + undatedRows) * rowHeight) / 2;
      const place = (list, startRow) => {
        for (let i = 0; i < list.length; i++) {
          list[i].targetX = ox + (i % cols) * colWidth;
          list[i].targetY = oy + (startRow + Math.floor(i / cols)) * rowHeight;
        }
      };
      place(dated, 0);
      place(undated, datedRows + gapRows);
      break;
    }

    default:
      break;
  }
}

/* ── Cluster Constants ────────────────────────── */
const CLUSTER_COLORS = [
  '#286983', '#56949f', '#ea9d34', '#b4637a', '#907aa9',
  '#d7827e', '#569f84', '#9893a5', '#c4a7e7', '#797593',
];
const NOISE_CLUSTER_ID = 65535;
const NOISE_COLOR = '#9893a5';
const NOISE_TINT = 0x9893a5;
const isNoisePoint = (point) => point.cluster === NOISE_CLUSTER_ID;
// Shared duotone ColorMatrixFilter, assigned once PIXI loads (see PixiJS boot).
// It is applied ONCE to the noise layer (a container holding every noise sprite),
// never per sprite: a filter on each of ~27K sprites means ~27K render passes per
// frame and freezes the viewer.
let noiseGreyFilter = null;
let noiseLayer = null;
// When the greyscale filter is available, noise uses a clean white tint and the
// filter supplies the desaturation. Before it loads, fall back to a grey multiply.
const pointTint = (point) => {
  if (!isNoisePoint(point)) return 0xffffff;
  return noiseGreyFilter ? 0xffffff : NOISE_TINT;
};
// Set a sprite's alpha; fully transparent sprites are also marked invisible so the
// renderer skips them instead of drawing them. `alpha === 0` still means hidden.
const setAlpha = (sprite, alpha) => {
  sprite.alpha = alpha;
  sprite.visible = alpha > 0;
};
// Show or hide the whole noise layer. Hidden noise is skipped by the renderer
// entirely instead of being drawn as thousands of fully transparent sprites.
const syncNoiseLayer = (noiseDisplay) => {
  if (noiseLayer) noiseLayer.visible = noiseDisplay !== 'hide';
};

/* ── Clusters ──────────────────────── */
/* Whole-percent share, with '<1%' for small non-zero shares. */
function formatShare(share) {
  return share > 0 && share < 0.005 ? '<1%' : `${Math.round(share * 100)}%`;
}

function computeClusters(points, noiseDisplay = 'show') {
  const clusterMap = {};
  for (let i = 0; i < points.length; i++) {
    const point = points[i];
    if (noiseDisplay === 'hide' && isNoisePoint(point)) continue;
    const cid = point.cluster ?? 0;
    if (!clusterMap[cid]) clusterMap[cid] = { indices: [], sx: 0, sy: 0 };
    clusterMap[cid].indices.push(i);
    clusterMap[cid].sx += (point.tsneX ?? point.originalX);
    clusterMap[cid].sy += (point.tsneY ?? point.originalY);
  }
  return Object.entries(clusterMap)
    .map(([cid, data]) => {
      const id = parseInt(cid);
      const isNoise = id === NOISE_CLUSTER_ID;
      return {
        id,
        isNoise,
        centroid: { x: data.sx / data.indices.length, y: data.sy / data.indices.length },
        count: data.indices.length,
        indices: data.indices,
        color: isNoise ? NOISE_COLOR : CLUSTER_COLORS[id % CLUSTER_COLORS.length],
      };
    })
    .sort((a, b) => {
      if (a.isNoise !== b.isNoise) return a.isNoise ? 1 : -1;
      return b.count - a.count;
    });
}

/* ── Extract Cluster Thumbnails ──────────────── */
function extractClusterThumbs(clusters, points, atlasTextures, thumbSize) {
  for (const cluster of clusters) {
    if (cluster.isNoise) continue;
    const cx = cluster.centroid.x, cy = cluster.centroid.y;
    const reps = cluster.indices
      .map(i => ({ i, d: Math.hypot((points[i].tsneX ?? points[i].originalX) - cx, (points[i].tsneY ?? points[i].originalY) - cy) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 4);
    cluster.thumbnails = [];
    for (const { i: idx } of reps) {
      try {
        const p = points[idx];
        const src = atlasTextures[p.ai]?.source?.resource;
        if (!src) continue;
        const c = document.createElement('canvas');
        c.width = thumbSize; c.height = thumbSize;
        // Use drawU/drawV/drawSize which contain the correct coordinates for the loaded atlas
        const sourceU = p.drawU ?? p.u;
        const sourceV = p.drawV ?? p.v;
        const sourceSize = p.drawSize ?? thumbSize;
        c.getContext('2d').drawImage(src, sourceU, sourceV, sourceSize, sourceSize, 0, 0, thumbSize, thumbSize);
        cluster.thumbnails.push(c.toDataURL('image/jpeg', 0.7));
      } catch (_) { /* skip */ }
    }
  }
}

/* ── Compute Average Color per Image ─────────── */
async function computeAvgColors(points, atlasTextures, thumbSize, onProgress) {
  const canvas = document.createElement('canvas');
  canvas.width = 1;
  canvas.height = 1;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const batch = 8000;
  for (let i = 0; i < points.length; i++) {
    if (i > 0 && i % batch === 0) {
      if (onProgress) onProgress(i);
      await new Promise(r => setTimeout(r, 0));
    }
    const p = points[i];
    const src = atlasTextures[p.ai]?.source?.resource;
    if (!src) { p.avgHue = 0; p.avgSat = 0; p.avgLum = 0.5; continue; }
    try {
      // drawU/drawV/drawSize always match whichever atlas (preview or full) is loaded
      ctx.drawImage(src, p.drawU ?? p.u, p.drawV ?? p.v, p.drawSize ?? thumbSize, p.drawSize ?? thumbSize, 0, 0, 1, 1);
      const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
      const rn = r / 255, gn = g / 255, bn = b / 255;
      const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn);
      let h = 0, s = 0, l = (max + min) / 2;
      if (max !== min) {
        const d = max - min;
        s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
        if (max === rn) h = ((gn - bn) / d + (gn < bn ? 6 : 0)) / 6;
        else if (max === gn) h = ((bn - rn) / d + 2) / 6;
        else h = ((rn - gn) / d + 4) / 6;
      }
      p.avgHue = h; p.avgSat = s; p.avgLum = l;
      p.avgR = r; p.avgG = g; p.avgB = b;
    } catch (_) {
      p.avgHue = 0; p.avgSat = 0; p.avgLum = 0.5;
    }
  }
}

export default function App() {
  const canvasRef = useRef(null);
  const appRef = useRef(null);
  const viewportRef = useRef(null);
  const containerRef = useRef(null);
  const spatialHashRef = useRef({});
  const pointsRef = useRef([]);
  const viewModeRef = useRef('tsne');

  const [loading, setLoading] = useState(true);       // full overlay during boot
  const [loadProgress, setLoadProgress] = useState(0); // 0-100 for current loading phase
  const [loadPhase, setLoadPhase] = useState('boot');  // 'boot' | 'preview' | 'hd' | 'done'
  const [stats, setStats] = useState({ count: 0, fps: 0 });
  const [selectedItem, setSelectedItem] = useState(null);
  const [error, setError] = useState(null);
  const [viewMode, setViewMode] = useState('tsne');
  const [statusMsg, setStatusMsg] = useState('Preparing...');
  const [hotspots, setHotspots] = useState([]);
  const [visibleCount, setVisibleCount] = useState(null); // images passing the current filters (null = all)
  const [showHotspots, setShowHotspots] = useState(true);
  const [activeHotspot, setActiveHotspot] = useState(null);
  const [showStats, setShowStats] = useState(false);
  const [showMethods, setShowMethods] = useState(false);
  const [analysisConfig, setAnalysisConfig] = useState(null);
  const [tooltip, setTooltip] = useState(null);
  const [showDetailPanel, setShowDetailPanel] = useState(false);
  const clipLabelsRef = useRef(null); // metadata-based cluster labels from cluster_labels.json
  const thumbSizeRef = useRef(THUMB_SIZE); // actual thumb size from manifest
  const [hasTimestamps, setHasTimestamps] = useState(false); // whether dataset has time data
  const [timeRange, setTimeRange] = useState(null); // { min, max, current }
  const [timeFilter, setTimeFilter] = useState([0, 1000]); // dual range: [lo, hi] out of 1000
  const timeFilterRef = useRef([0, 1000]);
  const timelineMapRef = useRef(null); // maps x-world-pos to timestamp
  const [metadata, setMetadata] = useState(null);   // { columns: string[], rows: {[col]: string}[] }
  const [csvFilters, setCsvFilters] = useState({});  // { columnName: selectedValue | null }
  const [rangeFilters, setRangeFilters] = useState({}); // { columnName: [min, max] } for continuous columns
  const [showRangePanel, setShowRangePanel] = useState(false); // toggle range slider panel
  // Unclustered images (HDBSCAN noise) are shown by default, so the map never
  // suggests more structure than the clustering found.
  const [noiseDisplay, setNoiseDisplay] = useState('show'); // 'show' | 'hide'
  const noiseDisplayRef = useRef('show');
  const [noiseSupport, setNoiseSupport] = useState({ hasNoise: false, rawCount: 0 });
  const [openFilter, setOpenFilter] = useState(null); // which dropdown is open
  const [filterSearch, setFilterSearch] = useState(''); // search text within open filter dropdown
  const visibleSetRef = useRef(null);                // current Set<id> or null (all visible)
  const atlasFormatRef = useRef('jpg');               // atlas file extension
  const atlasSizeRef = useRef(ATLAS_SIZE);            // atlas pixel dimensions
  const atlasTexturesRef = useRef(null);             // loaded atlas textures array
  const neighborsRef = useRef(null);                  // k-NN data: { k, count, ids: Uint32Array, dists: Float32Array } (interleaved views)
  const minimapRef = useRef(null);                    // minimap canvas element
  const minimapDataRef = useRef(null);                // { minX, minY, rangeX, rangeY, dots: [{nx, ny}] }
  const [minimapReady, setMinimapReady] = useState(false); // triggers minimap draw

  // Open detail-panel item, readable from the PixiJS side (its atlas is kept at full resolution).
  const selectedItemRef = useRef(null);
  selectedItemRef.current = showDetailPanel ? selectedItem : null;

  /* Standalone minimap renderer — runs independently of PixiJS ticker */
  useEffect(() => {
    if (!minimapReady || loading) return;
    const MINIMAP_INTERVAL = isMobile ? 500 : 200; // lower frequency on mobile to reduce CPU pressure
    const interval = setInterval(() => {
      const mc = minimapRef.current;
      const md = minimapDataRef.current;
      const viewport = viewportRef.current;
      if (!mc || !md || !md.dots || md.dots.length === 0) return;
      if (viewModeRef.current !== 'tsne') return;
      const ctx = mc.getContext('2d');
      if (!ctx) return;
      const W = mc.width, H = mc.height;
      ctx.clearRect(0, 0, W, H);
      // Draw dots directly (no offscreen canvas)
      ctx.fillStyle = 'rgba(180, 40, 40, 0.55)';
      const dots = md.dots;
      for (let i = 0; i < dots.length; i++) {
        if (noiseDisplayRef.current === 'hide' && dots[i].isNoise) continue;
        ctx.fillRect(dots[i].nx * (W - 4) + 2, dots[i].ny * (H - 4) + 2, 2, 2);
      }
      // Viewport rectangle
      if (viewport && viewport.screenWidth) {
        try {
          const topLeft = viewport.toWorld(0, 0);
          const botRight = viewport.toWorld(viewport.screenWidth, viewport.screenHeight);
          const rx = ((topLeft.x - md.minX) / md.rangeX) * (W - 4) + 2;
          const ry = ((topLeft.y - md.minY) / md.rangeY) * (H - 4) + 2;
          const rw = ((botRight.x - topLeft.x) / md.rangeX) * (W - 4);
          const rh = ((botRight.y - topLeft.y) / md.rangeY) * (H - 4);
          ctx.strokeStyle = 'rgba(180, 40, 40, 0.9)';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(rx, ry, rw, rh);
        } catch (_) { /* viewport may not be ready */ }
      }
    }, MINIMAP_INTERVAL);
    return () => clearInterval(interval);
  }, [minimapReady, loading]);

  /* ── Compute visible set from hotspot + csvFilters + rangeFilters ── */
  const computeVisibleSet = (hotspotId, filters, hotspotsData, meta, ranges = {}) => {
    let ids = null;

    // Noise display is a presentation policy layered over every other filter.
    if (noiseDisplayRef.current === 'hide') {
      ids = new Set(pointsRef.current.filter(p => !isNoisePoint(p)).map(p => p.id));
    }

    // Hotspot filter
    if (hotspotId !== null && hotspotsData.length > 0) {
      const h = hotspotsData.find(h => h.id === hotspotId);
      if (h) {
        const hotspotSet = new Set(h.indices);
        if (ids === null) {
          ids = hotspotSet;
        } else {
          const intersection = new Set();
          for (const id of ids) {
            if (hotspotSet.has(id)) intersection.add(id);
          }
          ids = intersection;
        }
      }
    }

    // CSV filters — additive (union across all selected values)
    const activeEntries = Object.entries(filters).filter(([, v]) => v && v.size > 0);
    if (activeEntries.length > 0 && meta) {
      const csvSet = new Set();
      for (const [col, vals] of activeEntries) {
        for (let i = 0; i < meta.rows.length; i++) {
          if (vals.has(meta.rows[i][col])) csvSet.add(i);
        }
      }
      if (ids === null) {
        ids = csvSet;
      } else {
        const intersection = new Set();
        for (const id of ids) {
          if (csvSet.has(id)) intersection.add(id);
        }
        ids = intersection;
      }
    }

    // Range filters — use pre-parsed Float32Arrays for fast comparison
    const activeRanges = Object.entries(ranges).filter(([, v]) => v !== null);
    if (activeRanges.length > 0 && meta) {
      const rangeSet = new Set();
      const numCols = meta.numericCols || {};
      for (let i = 0; i < meta.rows.length; i++) {
        let pass = true;
        for (const [col, [min, max]] of activeRanges) {
          const arr = numCols[col];
          const val = arr ? arr[i] : parseFloat(meta.rows[i][col]);
          if (isNaN(val) || val < min || val > max) { pass = false; break; }
        }
        if (pass) rangeSet.add(i);
      }
      if (ids === null) {
        ids = rangeSet;
      } else {
        const intersection = new Set();
        for (const id of ids) {
          if (rangeSet.has(id)) intersection.add(id);
        }
        ids = intersection;
      }
    }

    return ids;
  };

  /* ── Recompute layout with current filters ── */
  const relayout = (mode, visSet) => {
    visibleSetRef.current = visSet;
    setVisibleCount(visSet ? visSet.size : null); // state, so the filter count re-renders by itself

    // Toggle sortableChildren — only needed for t-SNE z-depth ordering.
    // Sorting 50K children per frame is expensive; disable for flat modes.
    const container = containerRef.current;
    if (container) {
      const needsSort = mode === 'tsne';
      if (container.sortableChildren !== needsSort) container.sortableChildren = needsSort;
      // Uncache textures before animation starts (positions will change)
      for (const c of [container, noiseLayer]) {
        if (c?._cacheAsTextureEnabled) {
          c.cacheAsTexture(false);
          c._cacheAsTextureEnabled = false;
        }
      }
    }

    computeLayout(pointsRef.current, mode, visSet, thumbSizeRef.current, noiseDisplayRef.current);

    // Hand only the points that actually have somewhere to go to the animation
    // ticker. A filter or hotspot click in a stable layout moves nothing, so it
    // no longer re-animates the whole collection.
    const app = appRef.current;
    if (app?._movingSet) {
      for (const p of pointsRef.current) {
        if (!p) continue;
        const dx = p.targetX - p.sprite.x;
        const dy = p.targetY - p.sprite.y;
        if (dx * dx + dy * dy > 0.25) {
          app._movingSet.add(p.id);
        } else if (dx !== 0 || dy !== 0) {
          p.sprite.x = p.x = p.targetX;
          p.sprite.y = p.y = p.targetY;
        }
      }
      app._spatialDirty = true; // lets the ticker finish up even when nothing moved
    }

    // Compute timeline mapping
    if (mode === 'timeline') {
      const hasFilter = visSet && visSet.size < pointsRef.current.length;
      const pts = hasFilter ? pointsRef.current.filter(p => visSet.has(p.id)) : pointsRef.current;
      const timestamps = pts.map(p => p.timestamp ?? 0).filter(t => t > 0);
      if (timestamps.length > 0) {
        const minTs = Math.min(...timestamps);
        const maxTs = Math.max(...timestamps);
        // Build a map: sort by targetX and store timestamp
        const sorted = [...pts].sort((a, b) => a.targetX - b.targetX);
        const xMin = sorted[0]?.targetX ?? 0;
        const xMax = sorted[sorted.length - 1]?.targetX ?? 0;
        timelineMapRef.current = { xMin, xMax, minTs, maxTs };
        setTimeRange({ min: minTs, max: maxTs, current: null, undated: pts.length - timestamps.length });
        // Reset time filter slider to full range when data set changes
        setTimeFilter([0, 1000]);
        timeFilterRef.current = [0, 1000];
      }
    } else {
      timelineMapRef.current = null;
      setTimeRange(null);
    }

    setTimeout(() => {
      const vp = viewportRef.current;
      if (vp) {
        // Compute actual content bounds from target positions
        const pts = pointsRef.current;
        let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
        for (const p of pts) {
          if (p.sprite.alpha === 0) continue; // skip hidden
          minX = Math.min(minX, p.targetX);
          maxX = Math.max(maxX, p.targetX);
          minY = Math.min(minY, p.targetY);
          maxY = Math.max(maxY, p.targetY);
        }
        if (minX < Infinity) {
          const pad = thumbSizeRef.current * 2;
          const w = maxX - minX + pad;
          const h = maxY - minY + pad;
          const cx = (minX + maxX) / 2;
          const cy = (minY + maxY) / 2;
          const scaleX = vp.screenWidth / w;
          const scaleY = vp.screenHeight / h;
          let scale = Math.min(scaleX, scaleY);

          vp.setZoom(Math.min(scale, MAX_ZOOM), true);
          vp.moveCenter(cx, cy);
        } else {
          vp.fit();
          vp.moveCenter(0, 0);
        }
      }
    }, 100);
  };

  const changeNoiseDisplay = (mode) => {
    if (mode !== 'show' && mode !== 'hide') return;
    noiseDisplayRef.current = mode;
    setNoiseDisplay(mode);
    setActiveHotspot(null);
    setTooltip(null);
    if (mode === 'hide' && selectedItem && isNoisePoint(pointsRef.current[selectedItem.id])) {
      setSelectedItem(null);
      setShowDetailPanel(false);
    }

    const nextHotspots = computeClusters(pointsRef.current, mode);
    if (atlasTexturesRef.current) {
      extractClusterThumbs(nextHotspots, pointsRef.current, atlasTexturesRef.current, thumbSizeRef.current);
    }
    setHotspots(nextHotspots);
    const visSet = computeVisibleSet(null, csvFilters, nextHotspots, metadata, rangeFilters);
    relayout(viewModeRef.current, visSet);
  };

  const switchView = (mode) => {
    setViewMode(mode);
    viewModeRef.current = mode;
    // Reset time filter when leaving timeline
    if (mode !== 'timeline') {
      setTimeFilter([0, 1000]);
      timeFilterRef.current = [0, 1000];
    }
    // Recompute visible set with current filters (keep hotspot + csv filters active)
    setActiveHotspot(prev => {
      const visSet = computeVisibleSet(prev, csvFilters, hotspots, metadata, rangeFilters);
      relayout(mode, visSet);
      return prev;
    });
  };

  /* ── PixiJS boot ────────────────────────────── */
  useEffect(() => {
    let app = null;
    let isCancelled = false;
    let handleResize = null;
    let handleContextLost = null;
    let handleContextRestored = null;
    let handleWheel = null;
    let pixiRef = null;          // holds PIXI module for cleanup
    let atlasUrls = [];          // tracks loaded atlas URLs for Assets.unload
    const ownedTextures = new Set(); // cropped/scaled atlas textures created here (not Assets-managed)
    let hdTimer = null;          // interval driving on-demand full-resolution loading

    async function start() {
      try {
        setStatusMsg('Loading rendering engine...');
        const [PIXI, { Viewport }] = await Promise.all([
          import('pixi.js'), import('pixi-viewport')
        ]);
        pixiRef = PIXI;
        if (isCancelled) return;

        // Build the shared noise filter now that PIXI is available. Noise sprites
        // reference this single instance. Instead of a plain desaturate (which
        // leaves already black-and-white source images looking normal), map
        // luminance onto a dark-indigo -> light-iris ramp. This renders noise as a
        // uniform single-hue monochrome that stays distinct from full-color
        // clustered images AND from neutral B&W source images.
        if (!noiseGreyFilter) {
          noiseGreyFilter = new PIXI.ColorMatrixFilter();
          const lr = 0.299, lg = 0.587, lb = 0.114; // luminance weights
          const lo = [0.165, 0.153, 0.247];          // shadow tone (dark indigo)
          const hi = [0.769, 0.655, 0.906];          // highlight tone (light iris)
          const d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
          // Row-major 4x5 ColorMatrix: each output channel = luminance*ramp + shadow.
          noiseGreyFilter.matrix = [
            lr * d[0], lg * d[0], lb * d[0], 0, lo[0],
            lr * d[1], lg * d[1], lb * d[1], 0, lo[1],
            lr * d[2], lg * d[2], lb * d[2], 0, lo[2],
            0, 0, 0, 1, 0,
          ];
          noiseGreyFilter.resolution = 'inherit'; // match the canvas so noise stays sharp on HiDPI
        }

        setStatusMsg('Initialising renderer...');
        app = new PIXI.Application();
        await app.init({
          canvas: canvasRef.current,
          antialias: false,
          backgroundColor: 0xfaf4ed,
          resizeTo: window,
          resolution: isMobile ? MOBILE_MAX_DPR : (window.devicePixelRatio || 1),
          autoDensity: true,
          // WebGL everywhere by default (PixiJS's own default; stable, with context-loss
          // recovery). Desktop can opt in to WebGPU for testing with ?renderer=webgpu.
          ...(isMobile
            ? { preference: 'webgl' }
            : (new URLSearchParams(window.location.search).get('renderer') === 'webgpu' && { preference: 'webgpu' })),
        });
        if (isCancelled) { app.destroy(false, { children: true, texture: true }); return; }
        appRef.current = app;

        const viewport = new Viewport({
          screenWidth: window.innerWidth,
          screenHeight: window.innerHeight,
          worldWidth: 20000,
          worldHeight: 20000,
          events: app.renderer.events,
        });
        viewportRef.current = viewport;
        app.stage.addChild(viewport);
        viewport.drag().pinch().wheel().decelerate().clampZoom({ maxScale: MAX_ZOOM });
        viewport.moveCenter(0, 0);

        /* Load data */
        setStatusMsg('Fetching manifest...');
        const mRes = await fetch(`${BASE}data/manifest.json`);
        if (!mRes.ok) throw new Error('Manifest load failed');
        const manifest = await mRes.json();
        atlasFormatRef.current = manifest.atlasFormat || 'jpg';
        atlasSizeRef.current = manifest.atlasSize || ATLAS_SIZE;
        thumbSizeRef.current = manifest.thumbSize || THUMB_SIZE;

        try {
          const configRes = await fetch(`${BASE}data/analysis_config.json`);
          if (configRes.ok) setAnalysisConfig(await configRes.json());
          else if (manifest.provenance) setAnalysisConfig(manifest.provenance);
        } catch (_) {
          if (manifest.provenance) setAnalysisConfig(manifest.provenance);
        }

        setStatusMsg('Streaming binary layout...');
        const dRes = await fetch(`${BASE}data/data.bin`);
        if (!dRes.ok) throw new Error('Binary load failed');
        const buffer = await dRes.arrayBuffer();
        const dataView = new DataView(buffer);

        setStatusMsg(`Loading ${manifest.atlasCount} atlas textures...`);

        const fmt = manifest.atlasFormat || 'jpg';

        /* Noise layer: sits beneath the clustered sprites (noise already had the
           lowest z-order) and carries the single shared duotone filter. */
        const noiseContainer = new PIXI.Container();
        noiseContainer.interactiveChildren = false;
        noiseContainer.eventMode = 'none';
        noiseContainer.isRenderGroup = true;
        noiseContainer.filters = [noiseGreyFilter];
        // Fixed (huge) filter area: skips measuring every child each frame; the
        // filter system clips it to the screen.
        noiseContainer.filterArea = new PIXI.Rectangle(-1e6, -1e6, 2e6, 2e6);
        viewport.addChild(noiseContainer);
        if (!isCancelled) noiseLayer = noiseContainer;
        syncNoiseLayer(noiseDisplayRef.current);

        /* Create the sprite container upfront */
        const container = new PIXI.Container();
        container.interactiveChildren = false;
        container.eventMode = 'none';
        container.isRenderGroup = true;
        container.cullable = true;
        container.cullableChildren = true;
        container.sortableChildren = true; // toggled per mode in relayout()
        viewport.addChild(container);
        containerRef.current = container;

        const currentThumbSize = manifest.thumbSize || THUMB_SIZE;
        const bytesPerImage = manifest.bytesPerImage || 16;
        const isV2 = bytesPerImage === 24;
        const isV3 = bytesPerImage === 28;

        /* Pre-parse all point data from the binary layout */
        const allPointData = new Array(manifest.count);
        for (let i = 0; i < manifest.count; i++) {
          let x, y, tsneX, tsneY, ai, u, v, cluster, u_preview, v_preview;
          if (isV3) {
            const offset = i * 28;
            x      = dataView.getFloat32(offset, true);
            y      = dataView.getFloat32(offset + 4, true);
            tsneX  = dataView.getFloat32(offset + 8, true);
            tsneY  = dataView.getFloat32(offset + 12, true);
            ai     = dataView.getUint16(offset + 16, true);
            u      = dataView.getUint16(offset + 18, true);
            v      = dataView.getUint16(offset + 20, true);
            cluster = dataView.getUint16(offset + 22, true);
            u_preview = dataView.getUint16(offset + 24, true);
            v_preview = dataView.getUint16(offset + 26, true);
          } else if (isV2) {
            const offset = i * 24;
            x      = dataView.getFloat32(offset, true);
            y      = dataView.getFloat32(offset + 4, true);
            tsneX  = dataView.getFloat32(offset + 8, true);
            tsneY  = dataView.getFloat32(offset + 12, true);
            ai     = dataView.getUint16(offset + 16, true);
            u      = dataView.getUint16(offset + 18, true);
            v      = dataView.getUint16(offset + 20, true);
            cluster = dataView.getUint16(offset + 22, true);
          } else {
            const offset = i * 16;
            x  = dataView.getFloat32(offset, true);
            y  = dataView.getFloat32(offset + 4, true);
            ai = dataView.getUint16(offset + 8, true);
            u  = dataView.getUint16(offset + 10, true);
            v  = dataView.getUint16(offset + 12, true);
            tsneX = x; tsneY = y;
            cluster = undefined;
          }
          allPointData[i] = { id: i, x, y, tsneX, tsneY, ai, u, v, cluster, u_preview, v_preview };
        }

        /* Group point indices by atlas */
        const pointsByAtlas = new Array(manifest.atlasCount);
        for (let a = 0; a < manifest.atlasCount; a++) pointsByAtlas[a] = [];
        for (let i = 0; i < manifest.count; i++) pointsByAtlas[allPointData[i].ai].push(i);

        /* Early viewport fit — position camera before atlas streaming starts */
        {
          let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
          for (let i = 0; i < manifest.count; i++) {
            const p = allPointData[i];
            if (p.tsneX < minX) minX = p.tsneX;
            if (p.tsneX > maxX) maxX = p.tsneX;
            if (p.tsneY < minY) minY = p.tsneY;
            if (p.tsneY > maxY) maxY = p.tsneY;
          }
          if (minX < Infinity) {
            const pad = currentThumbSize * 2;
            container.boundsArea = new PIXI.Rectangle(
              minX - pad, minY - pad,
              maxX - minX + pad * 2, maxY - minY + pad * 2
            );
            const w = maxX - minX + pad;
            const h = maxY - minY + pad;
            const scaleX = viewport.screenWidth / w;
            const scaleY = viewport.screenHeight / h;
            viewport.setZoom(Math.min(scaleX, scaleY, MAX_ZOOM), true);
            viewport.moveCenter((minX + maxX) / 2, (minY + maxY) / 2);
          }
        }

        /* Compute hotspots and raw noise count early from binary point data.
           Respect the current noise-display policy so a hidden-by-default noise
           group does not appear in the Hotspots sidebar on first load. */
        const clusters = computeClusters(allPointData, noiseDisplayRef.current);
        const rawNoiseCount = allPointData.reduce((count, point) => count + (isNoisePoint(point) ? 1 : 0), 0);
        setNoiseSupport({ hasNoise: rawNoiseCount > 0, rawCount: rawNoiseCount });

        /* Load metadata cluster labels early so hotspot names show immediately */
        try {
          const clRes = await fetch(`${BASE}data/cluster_labels.json`);
          if (clRes.ok) {
            clipLabelsRef.current = await clRes.json();
          }
        } catch (_) { /* cluster_labels.json is optional */ }

        setHotspots(clusters);
        setStats(s => ({ ...s, count: manifest.count, atlasCount: manifest.atlasCount }));

        /* Build minimap early — only needs binary point data, not atlas textures */
        {
          const pts = allPointData;
          let mMinX = Infinity, mMinY = Infinity, mMaxX = -Infinity, mMaxY = -Infinity;
          for (const p of pts) {
            if (p.tsneX < mMinX) mMinX = p.tsneX;
            if (p.tsneY < mMinY) mMinY = p.tsneY;
            if (p.tsneX > mMaxX) mMaxX = p.tsneX;
            if (p.tsneY > mMaxY) mMaxY = p.tsneY;
          }
          const rangeX = mMaxX - mMinX || 1;
          const rangeY = mMaxY - mMinY || 1;
          const step = Math.max(1, Math.floor(pts.length / 5000));
          const dots = [];
          for (let i = 0; i < pts.length; i += step) {
            const p = pts[i];
            const nx = (p.tsneX - mMinX) / rangeX;
            const ny = (p.tsneY - mMinY) / rangeY;
            dots.push({ nx, ny, isNoise: p.cluster === NOISE_CLUSTER_ID });
          }
          minimapDataRef.current = { minX: mMinX, minY: mMinY, rangeX, rangeY, dots };
          setMinimapReady(true);
        }

        const usePreview = isV3 && manifest.hasPreviewAtlases;
        const previewThumbSize = manifest.previewThumbSize || 64;
        const previewAtlasCount = manifest.previewAtlasCount || manifest.atlasCount;
        const previewAtlasScale = isPhone ? MOBILE_PREVIEW_SCALE : 1;

        const CONCURRENCY = isMobile ? MOBILE_CONCURRENCY : 4; // tablets still benefit from fewer concurrent loads
        const atlasTextures = new Array(manifest.atlasCount);
        const completedAtlases = new Set();
        const atlasScale = usePreview ? previewAtlasScale : (isPhone ? MOBILE_ATLAS_SCALE : 1);

        setLoading(false);
        setLoadPhase('preview');
        setLoadProgress(0);

        /* Start the optional side files now so they download alongside the atlases
           instead of after them. They are processed once the sprites exist. */
        const csvPromise = fetch(`${BASE}data/metadata.csv`)
          .then(r => (r.ok ? r.text() : null)).catch(() => null);
        const nnPromise = fetch(`${BASE}data/neighbors.bin`)
          .then(r => (r.ok ? r.arrayBuffer() : null)).catch(() => null);

        /* Preview atlas files are as large as the full atlases (e.g. 4096x4096) but
           only their top-left region holds thumbnails. Work out the used region per
           atlas so only that part is kept in memory. */
        const previewExtent = usePreview ? pointsByAtlas.map((ids) => {
          let w = 0, h = 0;
          for (const i of ids) {
            const pd = allPointData[i];
            const right = (pd.u_preview ?? pd.u) + previewThumbSize;
            const bottom = (pd.v_preview ?? pd.v) + previewThumbSize;
            if (right > w) w = right;
            if (bottom > h) h = bottom;
          }
          return { w, h };
        }) : null;

        const baseUrlOf = (atlasIdx) => (usePreview
          ? `${BASE}data/atlas_${atlasIdx}_preview.webp`
          : `${BASE}data/atlas_${atlasIdx}.${fmt}`);

        /* Load an atlas at its base level (preview when available), cropped to the
           used region and, on phones, downscaled. */
        async function loadBaseTexture(atlasIdx) {
          const atlasUrl = baseUrlOf(atlasIdx);
          let tex = await PIXI.Assets.load(atlasUrl);
          if (isCancelled) return null;
          const src = tex.source;
          const ext = previewExtent?.[atlasIdx];
          const cropW = ext && ext.w > 0 ? Math.min(src.width, ext.w) : src.width;
          const cropH = ext && ext.h > 0 ? Math.min(src.height, ext.h) : src.height;
          const needsCrop = cropW < src.width || cropH < src.height;
          if (atlasScale < 1 || needsCrop) {
            try {
              let resource;
              if (atlasScale === 1 && typeof createImageBitmap === 'function') {
                resource = await createImageBitmap(src.resource, 0, 0, cropW, cropH);
              } else {
                resource = document.createElement('canvas');
                resource.width = Math.max(1, Math.round(cropW * atlasScale));
                resource.height = Math.max(1, Math.round(cropH * atlasScale));
                resource.getContext('2d').drawImage(src.resource, 0, 0, cropW, cropH, 0, 0, resource.width, resource.height);
              }
              await PIXI.Assets.unload(atlasUrl);
              tex = PIXI.Texture.from(resource);
              ownedTextures.add(tex);
              return tex;
            } catch (_) {
              if (atlasScale < 1) throw _; // phone coordinates assume the downscaled atlas
              /* otherwise fall through and keep the uncropped atlas */
            }
          }
          atlasUrls.push(atlasUrl);
          return tex;
        }

        /* Free a base-level atlas texture from loadBaseTexture(). */
        function releaseBaseTexture(tex, atlasIdx) {
          if (!tex) return;
          try {
            if (ownedTextures.delete(tex)) {
              const resource = tex.source?.resource;
              tex.destroy(true);
              resource?.close?.();
            } else {
              const url = baseUrlOf(atlasIdx);
              atlasUrls = atlasUrls.filter(u => u !== url);
              PIXI.Assets.unload(url);
            }
          } catch (_) { /* already released */ }
        }

        async function loadAtlasAndCreateSprites(atlasIdx) {
          const tex = await loadBaseTexture(atlasIdx);
          if (isCancelled || !tex) return;
          atlasTextures[atlasIdx] = tex;
          atlasTexturesRef.current = atlasTextures;

          for (const i of pointsByAtlas[atlasIdx]) {
            const pd = allPointData[i];
            let frameU, frameV, frameSize;
            if (usePreview) {
              frameU = (pd.u_preview ?? pd.u) * atlasScale;
              frameV = (pd.v_preview ?? pd.v) * atlasScale;
              frameSize = previewThumbSize * atlasScale;
            } else {
              frameU = pd.u * atlasScale;
              frameV = pd.v * atlasScale;
              frameSize = currentThumbSize * atlasScale;
            }
            const frame = new PIXI.Rectangle(frameU, frameV, frameSize, frameSize);
            const spriteTex = new PIXI.Texture({ source: tex.source, frame });
            const sprite = new PIXI.Sprite(spriteTex);
            sprite.anchor.set(0.5);
            const initX = pd.tsneX ?? pd.x;
            const initY = pd.tsneY ?? pd.y;
            sprite.position.set(initX, initY);
            sprite.eventMode = 'none';
            const spriteIsNoise = pd.cluster === NOISE_CLUSTER_ID;
            sprite.tint = spriteIsNoise ? (noiseGreyFilter ? 0xffffff : NOISE_TINT) : 0xffffff;
            // Apply the current noise-display policy at creation so the default
            // (hide) takes effect on first paint, before any relayout runs.
            if (noiseDisplayRef.current === 'hide' && spriteIsNoise) {
              setAlpha(sprite, 0);
            }
            if (usePreview) {
              sprite.width = currentThumbSize;
              sprite.height = currentThumbSize;
            }
            (spriteIsNoise ? noiseContainer : container).addChild(sprite);

            const drawU = usePreview ? (pd.u_preview ?? pd.u) : pd.u;
            const drawV = usePreview ? (pd.v_preview ?? pd.v) : pd.v;
            const drawSize = usePreview ? previewThumbSize : currentThumbSize;

            const pObj = {
              id: pd.id, x: initX, y: initY,
              originalX: pd.x, originalY: pd.y,
              tsneX: pd.tsneX, tsneY: pd.tsneY,
              targetX: initX, targetY: initY,
              ai: pd.ai, u: pd.u * atlasScale, v: pd.v * atlasScale, sprite,
              pu: (pd.u_preview ?? pd.u) * atlasScale, pv: (pd.v_preview ?? pd.v) * atlasScale,
              baseScale: sprite.scale.x, // resting scale; hover enlarges relative to this
              drawU: drawU * atlasScale, drawV: drawV * atlasScale, drawSize: drawSize * atlasScale,
              ...(pd.cluster !== undefined && { cluster: pd.cluster }),
            };
            pointsRef.current[pd.id] = pObj;

            const gx = Math.floor(initX / SPATIAL_CELL_SIZE);
            const gy = Math.floor(initY / SPATIAL_CELL_SIZE);
            const key = `${gx},${gy}`;
            if (!spatialHashRef.current[key]) spatialHashRef.current[key] = [];
            spatialHashRef.current[key].push(pObj);
          }

          const totalAtlases = usePreview ? previewAtlasCount : manifest.atlasCount;
          completedAtlases.add(atlasIdx);
          const progress = Math.round((completedAtlases.size / totalAtlases) * 100);
          setLoadProgress(progress);
          setStatusMsg(usePreview
            ? `Loading Images ${completedAtlases.size}/${totalAtlases}`
            : `Loading atlas textures... ${completedAtlases.size}/${totalAtlases}`);
        }

        {
          let nextIdx = 0;
          const totalCount = usePreview ? previewAtlasCount : manifest.atlasCount;
          async function worker() {
            while (nextIdx < totalCount && !isCancelled) {
              const idx = nextIdx++;
              await loadAtlasAndCreateSprites(idx);
            }
          }
          const workers = [];
          for (let w = 0; w < Math.min(CONCURRENCY, totalCount); w++) {
            workers.push(worker());
          }
          await Promise.all(workers);
        }
        if (isCancelled) return;
        setLoadPhase('done');
        setLoadProgress(0);

        /* Full-resolution atlases load ON DEMAND. An atlas is upgraded only while
           the view is zoomed in far enough for the preview to look soft AND some of
           its images are on screen (or one is open in the detail panel). Atlases
           that have left the view are swapped back to their preview once more than
           HD_KEEP are loaded. At the overview zoom nothing full-resolution is held,
           so GPU memory stays a fraction of loading every atlas up front. */
        if (usePreview && !isPhone) {
          const fullUrlOf = (atlasIdx) => `${BASE}data/atlas_${atlasIdx}.${fmt}`;
          const atlasCount = manifest.atlasCount;
          const isHD = new Uint8Array(atlasCount);
          const lastNeeded = new Float64Array(atlasCount);
          const counts = new Uint32Array(atlasCount);
          const busy = new Set();          // atlases mid-swap
          let hdCount = 0;
          const HD_PARALLEL = 2;           // simultaneous swaps
          const HD_KEEP = isMobile ? 4 : 12; // full-res atlases kept warm after leaving the view
          const HD_GRACE_MS = 8000;        // minimum time out of view before a swap back
          const previewSize = previewThumbSize * atlasScale;

          const swapAtlas = async (atlasIdx, toHD) => {
            busy.add(atlasIdx);
            try {
              const newTex = toHD ? await PIXI.Assets.load(fullUrlOf(atlasIdx)) : await loadBaseTexture(atlasIdx);
              if (isCancelled || !newTex) return;
              if (toHD) atlasUrls.push(fullUrlOf(atlasIdx));
              const size = toHD ? currentThumbSize : previewSize;
              for (const i of pointsByAtlas[atlasIdx]) {
                const p = pointsRef.current[i];
                if (!p) continue;
                const u = toHD ? p.u : p.pu;
                const v = toHD ? p.v : p.pv;
                const oldSpriteTex = p.sprite.texture;
                p.sprite.texture = new PIXI.Texture({ source: newTex.source, frame: new PIXI.Rectangle(u, v, size, size) });
                oldSpriteTex.destroy(false);
                p.sprite.width = currentThumbSize;
                p.sprite.height = currentThumbSize;
                p.baseScale = p.sprite.scale.x;
                p.drawU = u;
                p.drawV = v;
                p.drawSize = size;
              }
              const oldTex = atlasTextures[atlasIdx];
              atlasTextures[atlasIdx] = newTex;
              isHD[atlasIdx] = toHD ? 1 : 0;
              hdCount += toHD ? 1 : -1;

              // Refresh anything that baked the old texture in.
              for (const c of [containerRef.current, noiseLayer]) {
                if (c?._cacheAsTextureEnabled) { try { c.updateCacheTexture(); } catch (_) {} }
              }
              if (selectedItemRef.current) setStats(s => ({ ...s })); // redraw open detail-panel thumbnails

              // Let one frame draw with the new texture before freeing the old one.
              // The atlas stays `busy` until then so it cannot be re-requested mid-release.
              await new Promise(r => requestAnimationFrame(r));
              if (isCancelled) return;
              if (toHD) {
                releaseBaseTexture(oldTex, atlasIdx);
              } else {
                atlasUrls = atlasUrls.filter(u => u !== fullUrlOf(atlasIdx));
                PIXI.Assets.unload(fullUrlOf(atlasIdx));
              }
            } catch (_) {
              /* network or decode failure: keep the current texture and retry on a later tick */
            } finally {
              busy.delete(atlasIdx);
            }
          };

          const hdPolicy = () => {
            if (isCancelled) return;
            const now = performance.now();
            // Zoomed in = a thumbnail covers more device pixels than the preview has.
            const devicePx = viewport.scale.x * (app.renderer.resolution || 1) * currentThumbSize;
            counts.fill(0);
            if (devicePx > previewSize * 1.15) {
              const pad = currentThumbSize;
              const l = viewport.left - pad, r = viewport.right + pad;
              const t = viewport.top - pad, b = viewport.bottom + pad;
              for (const p of pointsRef.current) {
                // hidden and dimmed (filtered-out) images do not need full resolution
                if (!p || p.sprite.alpha < 0.5 || p.x < l || p.x > r || p.y < t || p.y > b) continue;
                counts[p.ai]++;
              }
            }
            const sel = selectedItemRef.current;
            const selPoint = sel ? pointsRef.current[sel.id] : null;
            if (selPoint) {
              // The open detail panel gets full resolution first, then its neighbors.
              counts[selPoint.ai] += 1e6;
              const nn = neighborsRef.current;
              if (nn && sel.id < nn.count) {
                const base = sel.id * nn.k * 2;
                for (let j = 0; j < nn.k; j++) {
                  const np = pointsRef.current[nn.ids[base + j * 2]];
                  if (np) counts[np.ai] += 1e3;
                }
              }
            }

            const wanted = [];
            for (let a = 0; a < atlasCount; a++) {
              if (counts[a] === 0) continue;
              lastNeeded[a] = now;
              if (!isHD[a] && !busy.has(a)) wanted.push(a);
            }
            wanted.sort((a, b) => counts[b] - counts[a]); // most-visible atlases first
            for (const a of wanted) {
              if (busy.size >= HD_PARALLEL) break;
              swapAtlas(a, true);
            }

            if (busy.size < HD_PARALLEL && hdCount > HD_KEEP) {
              let oldest = -1;
              for (let a = 0; a < atlasCount; a++) {
                if (!isHD[a] || busy.has(a) || counts[a] > 0 || now - lastNeeded[a] < HD_GRACE_MS) continue;
                if (oldest < 0 || lastNeeded[a] < lastNeeded[oldest]) oldest = a;
              }
              if (oldest >= 0) swapAtlas(oldest, false);
            }
          };
          hdTimer = setInterval(hdPolicy, 300);
        }

        const scaledThumbSize = usePreview ? previewThumbSize * atlasScale : currentThumbSize * atlasScale;
        extractClusterThumbs(clusters, pointsRef.current, atlasTextures, scaledThumbSize);
        setHotspots(prev => [...prev]); // trigger re-render to show thumbnails

        /* Defer average color computation — only needed for Color view, not initial render */
        setStatusMsg('Ready — computing colors in background...');
        (async () => {
          await new Promise(r => setTimeout(r, 500)); // let UI settle first
          await computeAvgColors(pointsRef.current, atlasTextures, scaledThumbSize, () => {});
        })();

        /* Metadata CSV + neighbors (both optional). Their downloads started with the
           atlases (csvPromise / nnPromise); they are processed in the background so
           the ticker, hover and click handlers below are wired up without waiting. */
        (async () => {
        try {
          const csvText = await csvPromise;
          if (csvText && !isCancelled) {
            // RFC 4180 CSV line parser — handles quoted fields with commas and escaped quotes ("")
            const parseCSVLine = (line) => {
              const fields = [];
              let i = 0;
              while (i < line.length) {
                if (line[i] === '"') {
                  // Quoted field
                  let val = '';
                  i++; // skip opening quote
                  while (i < line.length) {
                    if (line[i] === '"' && line[i + 1] === '"') {
                      val += '"'; i += 2; // escaped quote
                    } else if (line[i] === '"') {
                      i++; break; // closing quote
                    } else {
                      val += line[i++];
                    }
                  }
                  fields.push(val.trim());
                  if (line[i] === ',') i++; // skip comma
                } else {
                  // Unquoted field
                  const end = line.indexOf(',', i);
                  if (end === -1) {
                    fields.push(line.slice(i).trim());
                    break;
                  } else {
                    fields.push(line.slice(i, end).trim());
                    i = end + 1;
                  }
                }
              }
              return fields;
            };
            const lines = csvText.trim().split('\n');
            if (lines.length > 1) {
              const columns = parseCSVLine(lines[0]);
              const catCols = columns.filter(c => c !== 'id');
              const rows = [];
              for (let i = 1; i < lines.length; i++) {
                const vals = parseCSVLine(lines[i]);
                const row = {};
                for (let j = 0; j < columns.length; j++) {
                  row[columns[j]] = vals[j] || '';
                }
                rows.push(row);
              }

              // Attach timestamps to points if available.
              const tsCol = columns.indexOf('timestamp');
              if (tsCol >= 0) {
                let tsCount = 0;
                for (let i = 0; i < rows.length && i < pointsRef.current.length; i++) {
                  const ts = parseInt(rows[i].timestamp);
                  pointsRef.current[i].timestamp = isNaN(ts) ? 0 : ts;
                  if (!isNaN(ts) && ts > 0) tsCount++;
                }
                if (tsCount > 0) setHasTimestamps(true);
              }

              // Exclude 'id' and 'timestamp' from filter columns
              const filterCols = catCols.filter(c => c !== 'timestamp');

              // Pre-parse numeric columns into Float32Arrays for fast range filtering
              const NUMERIC_COLS = ['brightness', 'complexity', 'edge_density', 'outlier_score', 'cluster_confidence', 'width', 'height'];
              const numericCols = {};
              for (const col of NUMERIC_COLS) {
                if (columns.includes(col)) {
                  const arr = new Float32Array(rows.length);
                  for (let i = 0; i < rows.length; i++) {
                    arr[i] = parseFloat(rows[i][col]) || 0;
                  }
                  numericCols[col] = arr;
                }
              }

              setMetadata({ columns: filterCols, rows, allColumns: catCols, numericCols });
            }
          }
        } catch (_) { /* metadata.csv is optional */ }

        /* Load k-NN neighbors data (optional) */
        try {
          const nnBuf = await nnPromise;
          if (nnBuf && !isCancelled) {
            const nnView = new DataView(nnBuf);
            const nnCount = nnView.getUint32(0, true);
            const nnK = nnView.getUint32(4, true);
            // Records are little-endian (uint32 index, float32 distance) pairs. Read
            // them in place through two views over the same bytes rather than copying
            // them into two small arrays per image.
            const len = nnCount * nnK * 2;
            neighborsRef.current = {
              k: nnK, count: nnCount,
              ids: new Uint32Array(nnBuf, 8, len),
              dists: new Float32Array(nnBuf, 8, len),
            };
            setStats(s => ({ ...s })); // re-render so an already-open detail panel shows its neighbors
          }
        } catch (_) { /* neighbors.bin is optional */ }
        })();

        /* Ticker — animation + FPS */
        const movingSet = new Set(); // Track only sprites currently animating
        app._movingSet = movingSet;

        app.ticker.add((delta) => {
          if (isCancelled) return;

          // Only iterate moving sprites, not all 50K
          if (movingSet.size > 0) {
            const dt = delta.deltaTime;
            const factor = 1 - Math.pow(0.92, dt); // frame-rate-independent exponential decay
            for (const id of movingSet) {
              const p = pointsRef.current[id];
              if (!p) { movingSet.delete(id); continue; }
              const dx = p.targetX - p.sprite.x;
              const dy = p.targetY - p.sprite.y;
              if (dx * dx + dy * dy > 0.25) { // squared distance threshold (= 0.5px Manhattan)
                p.sprite.x += dx * factor;
                p.sprite.y += dy * factor;
                p.x = p.sprite.x;
                p.y = p.sprite.y;
              } else {
                p.sprite.x = p.targetX;
                p.sprite.y = p.targetY;
                p.x = p.targetX;
                p.y = p.targetY;
                movingSet.delete(id); // safe to delete during Set iteration per ES6 spec
              }
            }
            app._spatialDirty = true;
          }

          if (!app._spatialDirty) {
            // No animation — only do periodic UI updates
          } else if (movingSet.size === 0) {
            app._spatialDirty = false;
            // Rebuild spatial hash — on mobile, defer to idle callback to avoid blocking render
            const rebuildHash = () => {
              spatialHashRef.current = {};
              for (const p of pointsRef.current) {
                const gx = Math.floor(p.x / SPATIAL_CELL_SIZE);
                const gy = Math.floor(p.y / SPATIAL_CELL_SIZE);
                const key = `${gx},${gy}`;
                if (!spatialHashRef.current[key]) spatialHashRef.current[key] = [];
                spatialHashRef.current[key].push(p);
              }
            };
            if (isMobile && typeof requestIdleCallback === 'function') {
              requestIdleCallback(rebuildHash, { timeout: 500 });
            } else {
              rebuildHash();
            }

            // On mobile only: cache the sprite container as a single GPU texture.
            // This collapses 50K draw calls into 1 — massive FPS boost for static pan/zoom.
            // Desktop skips this because hover effects modify individual sprites.
            // The cache is invalidated (disabled) in relayout() before the next animation starts.
            if (isMobile && containerRef.current && !containerRef.current._cacheAsTextureEnabled) {
              setTimeout(() => {
                for (const c of [containerRef.current, noiseLayer]) {
                  if (c && !c._cacheAsTextureEnabled && movingSet.size === 0) {
                    try {
                      c.cacheAsTexture(true);
                      c._cacheAsTextureEnabled = true;
                    } catch (_) { /* cacheAsTexture may not be available in all builds */ }
                  }
                }
              }, 100);
            }
          }

          // Zoom and FPS readouts poll for themselves (see LiveValue), so the ticker
          // no longer re-renders the whole App several times a second.
          const now = Date.now();

          // Update timeline current time based on viewport center (throttled)
          if (timelineMapRef.current && (!app._lastTimeUpdate || now - app._lastTimeUpdate > 200)) {
            app._lastTimeUpdate = now;
            const tm = timelineMapRef.current;
            const centerWorld = viewport.toWorld(window.innerWidth / 2, window.innerHeight / 2);
            const t = (centerWorld.x - tm.xMin) / (tm.xMax - tm.xMin || 1);
            const currentTs = Math.round(tm.minTs + t * (tm.maxTs - tm.minTs));
            setTimeRange(prev => (prev && prev.current !== currentTs) ? { ...prev, current: currentTs } : prev);

            // Apply time filter dimming (only when slider values change, not every frame)
            const tf = timeFilterRef.current;
            const tfKey = `${tf[0]},${tf[1]}`;
            if (tfKey !== app._lastTimeFilter) {
              app._lastTimeFilter = tfKey;
              if (tf[0] > 0 || tf[1] < 1000) {
                const loTs = tm.minTs + (tf[0] / 1000) * (tm.maxTs - tm.minTs);
                const hiTs = tm.minTs + (tf[1] / 1000) * (tm.maxTs - tm.minTs);
                const vs = visibleSetRef.current;
                for (const p of pointsRef.current) {
                  if (vs && !vs.has(p.id)) continue;
                  const ts = p.timestamp ?? 0;
                  if (ts >= loTs && ts <= hiTs) {
                    setAlpha(p.sprite, noiseDisplayRef.current === 'hide' && isNoisePoint(p) ? 0 : 1);
                    p.sprite.tint = pointTint(p, noiseDisplayRef.current);
                  } else {
                    setAlpha(p.sprite, noiseDisplayRef.current === 'hide' && isNoisePoint(p) ? 0 : 0.1);
                    p.sprite.tint = 0xcccccc;
                  }
                }
              } else {
                // Full range — restore all visible sprites
                const vs = visibleSetRef.current;
                for (const p of pointsRef.current) {
                  if (vs && !vs.has(p.id)) continue;
                  setAlpha(p.sprite, noiseDisplayRef.current === 'hide' && isNoisePoint(p) ? 0 : 1);
                  p.sprite.tint = pointTint(p, noiseDisplayRef.current);
                }
              }
            }
          }
        });

        /* Hover + click */
        app.stage.eventMode = 'static';
        app.stage.hitArea = app.screen;
        let lastHovered = null;

        app.stage.on('pointermove', (e) => {
          if (isCancelled) return;
          // Skip expensive spatial hash lookup on mobile — no cursor hover on touch devices
          if (isMobile) return;
          const worldPos = viewport.toWorld(e.global.x, e.global.y);
          const gx = Math.floor(worldPos.x / SPATIAL_CELL_SIZE);
          const gy = Math.floor(worldPos.y / SPATIAL_CELL_SIZE);
          let closest = null;
          let minDistSq = (thumbSizeRef.current * 0.4 / viewport.scale.x) ** 2;
          for (let ix = -1; ix <= 1; ix++) {
            for (let iy = -1; iy <= 1; iy++) {
              const cell = spatialHashRef.current[`${gx + ix},${gy + iy}`];
              if (cell) {
                for (const p of cell) {
                  if (p.sprite.alpha === 0) continue;
                  const ddx = p.x - worldPos.x, ddy = p.y - worldPos.y;
                  const dsq = ddx * ddx + ddy * ddy;
                  if (dsq < minDistSq) { minDistSq = dsq; closest = p; }
                }
              }
            }
          }
          if (closest !== lastHovered) {
            if (lastHovered) { lastHovered.sprite.scale.set(lastHovered.baseScale ?? 1); lastHovered.sprite.tint = pointTint(lastHovered, noiseDisplayRef.current); }
            if (closest) { closest.sprite.scale.set((closest.baseScale ?? 1) * 1.5); closest.sprite.tint = 0xea9d34; }
            lastHovered = closest;
            if (closest) {
              // Throttle tooltip React re-renders to 60ms — avoids excessive setState during fast mouse movement
              const ttNow = Date.now();
              if (!app._lastTooltipUpdate || ttNow - app._lastTooltipUpdate > 60) {
                app._lastTooltipUpdate = ttNow;
                setTooltip({ id: closest.id, x: e.global.x, y: e.global.y });
              }
              canvasRef.current.style.cursor = 'pointer';
            } else {
              setTooltip(null);
              canvasRef.current.style.cursor = 'default';
            }
          }
        });

        let downPos = null;
        const CLICK_THRESHOLD = 5; // pixels — anything beyond this is a drag, not a click

        app.stage.on('pointerdown', (e) => {
          downPos = { x: e.global.x, y: e.global.y };
        });

        app.stage.on('pointerup', (e) => {
          if (downPos && lastHovered) {
            const dx = e.global.x - downPos.x;
            const dy = e.global.y - downPos.y;
            if (dx * dx + dy * dy < CLICK_THRESHOLD * CLICK_THRESHOLD) {
              setSelectedItem({ id: lastHovered.id, x: lastHovered.x, y: lastHovered.y });
              setShowDetailPanel(true);
            }
          }
          downPos = null;
        });

        // Resize — PixiJS resizeTo:window handles renderer; update pixi-viewport
        handleResize = () => {
          viewport.resize(window.innerWidth, window.innerHeight);
        };
        window.addEventListener('resize', handleResize);

        /* WebGL context loss recovery — mobile browsers drop the context
           when backgrounded, on low memory, or after sleep. */
        const canvas = canvasRef.current;
        handleContextLost = (e) => {
          e.preventDefault(); // allow context restoration
          console.warn('[ImageSpace] WebGL context lost — waiting for restore');
        };
        handleContextRestored = () => {
          console.log('[ImageSpace] WebGL context restored — reloading');
          window.location.reload();
        };
        if (canvas) {
          canvas.addEventListener('webglcontextlost', handleContextLost);
          canvas.addEventListener('webglcontextrestored', handleContextRestored);
        }

        /* Timeline: horizontal trackpad swipe → horizontal pan */
        handleWheel = (e) => {
          if (viewModeRef.current === 'timeline' && Math.abs(e.deltaX) > 5 && !e.ctrlKey && !e.metaKey) {
            e.preventDefault();
            viewport.x -= e.deltaX * 2;
            viewport.dirty = true;
          }
        };
        if (canvas) {
          canvas.addEventListener('wheel', handleWheel, { passive: false });
        }

      } catch (err) {
        console.error('Boot failure:', err);
        if (!isCancelled) setError(err.message);
      }
    }

    start();
    return () => {
      isCancelled = true;
      const canvas = canvasRef.current;
      if (canvas) {
        canvas.removeEventListener('webglcontextlost', handleContextLost);
        canvas.removeEventListener('webglcontextrestored', handleContextRestored);
        canvas.removeEventListener('wheel', handleWheel);
      }
      window.removeEventListener('resize', handleResize);
      if (hdTimer) clearInterval(hdTimer);
      if (app) {
        try {
          // Unload Assets-managed atlas textures via Assets.unload() first.
          // This properly removes them from the Assets cache and destroys their TextureSources.
          // Then destroy the app WITHOUT texture:true — the frame textures (sprite sub-textures)
          // share the same TextureSources which are already cleaned up above.
          if (pixiRef && atlasUrls.length > 0) {
            atlasUrls.forEach(url => { try { pixiRef.Assets.unload(url); } catch (_) {} });
          }
          app.destroy(false, { children: true, texture: false });
        } catch (_) {}
        for (const tex of ownedTextures) {
          try { const resource = tex.source?.resource; tex.destroy(true); resource?.close?.(); } catch (_) {}
        }
        ownedTextures.clear();
      }
      pointsRef.current = [];
      spatialHashRef.current = {};
      noiseLayer = null;
    };
  }, []);
  /* Hotspots are numbered by size (largest = 1); noise always sorts last. */
  const hotspotNumber = (cid) => {
    const i = hotspots.findIndex(h => h.id === Number(cid) && !h.isNoise);
    return i >= 0 ? i + 1 : Number(cid) + 1;
  };

  const flyToHotspot = (h) => {
    const newActive = activeHotspot === h.id ? null : h.id;
    setActiveHotspot(newActive);
    // Recompute visible set with hotspot + csv filters
    const visSet = computeVisibleSet(newActive, csvFilters, hotspots, metadata, rangeFilters);
    relayout(viewMode, visSet);
  };

  const handleZoom = (dir) => {
    const vp = viewportRef.current;
    if (!vp) return;
    const factor = dir === 'in' ? 1.5 : 0.67;
    vp.animate({ scale: Math.min(vp.scale.x * factor, MAX_ZOOM), time: 300 });
  };

  const handleFitAll = () => {
    const vp = viewportRef.current;
    if (!vp) return;
    const pts = pointsRef.current;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const p of pts) {
      if (p.sprite.alpha === 0) continue;
      minX = Math.min(minX, p.targetX);
      maxX = Math.max(maxX, p.targetX);
      minY = Math.min(minY, p.targetY);
      maxY = Math.max(maxY, p.targetY);
    }
    if (minX < Infinity) {
      const pad = thumbSizeRef.current * 2;
      const w = maxX - minX + pad;
      const h = maxY - minY + pad;
      const scaleX = vp.screenWidth / w;
      const scaleY = vp.screenHeight / h;
      const scale = Math.min(scaleX, scaleY, MAX_ZOOM);
      vp.animate({ scale, position: { x: (minX + maxX) / 2, y: (minY + maxY) / 2 }, time: 300 });
    } else {
      vp.fit();
      vp.moveCenter(0, 0);
    }
  };

  const modeIcon = (mode) => {
    switch (VIEW_MODES[mode].icon) {
      case 'scatter': return <Eye size={14} />;
      case 'magnet': return <Magnet size={14} />;
      case 'grid': return <Grid size={14} />;
      case 'palette': return <Palette size={14} />;
      case 'clock': return <Clock size={14} />;
      default: return <Eye size={14} />;
    }
  };

  /* ── k-NN helpers ── */
  const getNeighbors = (imageId) => {
    if (!neighborsRef.current || imageId < 0 || imageId >= neighborsRef.current.count) return [];
    const { k, ids, dists } = neighborsRef.current;
    const result = [];
    const base = imageId * k * 2; // records are (index, distance) pairs
    for (let j = 0; j < k; j++) {
      result.push({ id: ids[base + j * 2], distance: dists[base + j * 2 + 1] });
    }
    return result;
  };

  const flyToImage = (imageId) => {
    const vp = viewportRef.current;
    const p = pointsRef.current[imageId];
    if (!vp || !p) return;
    setSelectedItem({ id: p.id, x: p.x, y: p.y });
    vp.animate({ position: { x: p.x, y: p.y }, scale: MAX_ZOOM, time: 400 });
  };

  const NeighborThumb = ({ imageId, size = 64, onClick }) => {
    const p = pointsRef.current[imageId];
    if (!p) return null;
    // Drawn from the atlas already loaded for the map. (A CSS background image made
    // the browser download and decode a second full-size copy of every atlas shown.)
    return (
      <button
        onClick={onClick}
        className="rounded-lg overflow-hidden border-2 border-rp-hlMed hover:border-rp-pine transition-all hover:scale-105 shrink-0 box-content"
        style={{ width: size, height: size }}
        title={`Image #${imageId}`}
      >
        <DetailThumb point={p} atlasTextures={atlasTexturesRef.current} displaySize={size} res={p.drawSize} className="block" />
      </button>
    );
  };

  /* ── CSV filter helpers ── */
  const FILTER_SKIP_COLS = new Set(['id', 'filename', 'display_cluster', 'width', 'height', 'timestamp']);
  const MAX_FILTER_VALUES = 200;

  const filterOptions = useMemo(() => {
    if (!metadata) return {};
    const opts = {};
    for (const col of metadata.columns) {
      if (FILTER_SKIP_COLS.has(col)) continue;
      const vals = new Set();
      for (const row of metadata.rows) {
        if (row[col]) vals.add(row[col]);
      }
      // Skip numeric-only columns or high-cardinality columns
      if (vals.size > MAX_FILTER_VALUES) continue;
      const sample = [...vals].slice(0, 20);
      if (sample.length > 0 && sample.every(v => !isNaN(Number(v)))) continue;
      opts[col] = [...vals].sort();
    }
    return opts;
  }, [metadata]);

  /* ── Continuous (numeric) filter options: { col: { min, max, label } } ── */
  const CONTINUOUS_COLS = new Set(['brightness', 'complexity', 'edge_density', 'outlier_score', 'cluster_confidence']);
  const continuousFilterOptions = useMemo(() => {
    if (!metadata) return {};
    const opts = {};
    for (const col of metadata.columns) {
      if (!CONTINUOUS_COLS.has(col)) continue;
      let min = Infinity, max = -Infinity, hasValue = false;
      for (const row of metadata.rows) {
        const v = parseFloat(row[col]);
        if (!isNaN(v)) {
          if (v < min) min = v;
          if (v > max) max = v;
          hasValue = true;
        }
      }
      if (hasValue && max > min) {
        opts[col] = { min: Math.floor(min), max: Math.ceil(max), label: SCORE_LABELS[col] || col };
      }
    }
    return opts;
  }, [metadata]);

  const rangePendingRef = useRef(null);
  const handleRangeChange = (col, values) => {
    setRangeFilters(prev => {
      const next = { ...prev };
      const opt = continuousFilterOptions[col];
      // If range covers full extent, remove filter
      if (opt && values[0] <= opt.min && values[1] >= opt.max) {
        delete next[col];
      } else {
        next[col] = values;
      }
      // Debounce the expensive relayout to at most once per animation frame
      if (rangePendingRef.current) cancelAnimationFrame(rangePendingRef.current);
      const captured = { ...next };
      rangePendingRef.current = requestAnimationFrame(() => {
        rangePendingRef.current = null;
        setActiveHotspot(hotId => {
          const visSet = computeVisibleSet(hotId, csvFilters, hotspots, metadata, captured);
          relayout(viewMode, visSet);
          return hotId;
        });
      });
      return next;
    });
  };


  const handleFilterChange = (col, val) => {
    setCsvFilters(prev => {
      const next = { ...prev };
      const existing = next[col] ? new Set(next[col]) : new Set();
      if (existing.has(val)) {
        existing.delete(val);
      } else {
        existing.add(val);
      }
      if (existing.size === 0) {
        delete next[col];
      } else {
        next[col] = existing;
      }
      setActiveHotspot(hotId => {
        const visSet = computeVisibleSet(hotId, next, hotspots, metadata, rangeFilters);
        relayout(viewMode, visSet);
        return hotId;
      });
      return next;
    });
  };

  const clearAllFilters = () => {
    setCsvFilters({});
    setRangeFilters({});
    setActiveHotspot(null);
    const visSet = computeVisibleSet(null, {}, hotspots, metadata, {});
    relayout(viewMode, visSet);
  };

  const activeRangeCount = Object.keys(rangeFilters).length;
  const activeFilterCount = Object.values(csvFilters).reduce((sum, s) => sum + (s ? s.size : 0), 0) + (activeHotspot !== null ? 1 : 0) + activeRangeCount;
  const allNoise = hotspots.length === 1 && hotspots[0].isNoise;

  /* ── Render ─────────────────────────────────── */


  return (
    <div className="relative w-screen h-screen bg-rp-base font-sans select-none overflow-hidden">
      <canvas ref={canvasRef} id="pixi-canvas" className="absolute inset-0 w-full h-full" />

      {/* ── Minimap ───────────────────────────── */}
      {!loading && viewMode === 'tsne' && (
        <canvas
          ref={minimapRef}
          width={160}
          height={160}
          className="absolute bottom-[128px] right-4 z-[40] rounded-lg border border-rp-hlMed shadow-rp-lg cursor-crosshair opacity-90 hover:opacity-100 transition-opacity w-[100px] h-[100px] md:w-[160px] md:h-[160px]"
          style={{ background: 'rgba(250,244,237,0.9)' }}
          onClick={(e) => {
            const md = minimapDataRef.current;
            const vp = viewportRef.current;
            if (!md || !vp) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const nx = (e.clientX - rect.left) / rect.width;
            const ny = (e.clientY - rect.top) / rect.height;
            const worldX = md.minX + nx * md.rangeX;
            const worldY = md.minY + ny * md.rangeY;
            vp.animate({ position: { x: worldX, y: worldY }, time: 300 });
          }}
        />
      )}

      {/* ── UI Overlay ────────────────────────── */}
      {/* Top section — pinned to top */}
      <div className="absolute top-0 left-0 right-0 pointer-events-none z-50 p-4">
        <div className="flex justify-between items-start gap-3">
          {/* Logo + Hotspots column */}
          <div className="flex flex-col gap-2">
            {/* Logo */}
            <div className="pointer-events-auto rp-card flex items-center gap-2 md:gap-3">
              <ImageSpaceLogo size={32} />
              <h1 className="hidden md:block text-lg font-extrabold tracking-tight text-rp-text leading-none">
                ImageSpace
              </h1>
            </div>

            {/* Hotspots (larger cards) */}
            {!loading && hotspots.length > 0 && (
              <div className={`h-[calc(100vh-100px)] border-r border-rp-hlHigh pr-3 transition-all duration-300 overflow-hidden ${showHotspots ? 'w-[180px] md:w-[240px] opacity-100' : 'w-0 opacity-0'}`}>
                <div className="pointer-events-auto flex flex-col gap-1.5 md:gap-2 w-full max-w-[180px] md:max-w-[240px] h-full overflow-y-auto scrollbar-thin">
                  {allNoise ? (
                    <div className="bg-rp-surface/90 rounded-xl border border-rp-hlMed shadow-rp p-4" role="status">
                      <div className="w-10 h-2 rounded-full mb-3" style={{ backgroundColor: NOISE_COLOR }} />
                      <p className="text-xs font-bold text-rp-text">No clusters found</p>
                      <p className="text-[10px] text-rp-muted mt-1 leading-relaxed">
                        HDBSCAN left all {hotspots[0].count.toLocaleString()} images unclustered.
                      </p>
                    </div>
                  ) : hotspots.map((h, i) => {
                    const pct = stats.count > 0 ? ((h.count / stats.count) * 100) : 0;
                    const label = h.isNoise ? 'Unclustered' : `Hotspot ${i + 1}`;
                    const breakdown = h.isNoise ? null : clipLabelsRef.current?.[h.id];
                    const showBreakdown = breakdown && activeHotspot === h.id;
                    return (
                      <div key={h.id}>
                      <button
                        onClick={() => flyToHotspot(h)}
                        aria-expanded={showBreakdown ? 'true' : 'false'}
                        className={`w-full bg-rp-surface/90 rounded-xl border border-rp-hlMed shadow-rp transition-all duration-200 ${viewMode !== 'data' ? 'cursor-pointer' : 'cursor-default'} ${
                          activeHotspot === h.id
                            ? 'ring-2 ring-rp-pine shadow-rp-lg'
                            : 'hover:shadow-rp-lg hover:border-rp-pine/40'
                        }`}
                      >
                        <div className="flex items-center gap-3 p-3">
                          {!h.isNoise && h.thumbnails?.[0] ? (
                            <img src={h.thumbnails[0]} alt="" className="w-12 h-12 rounded-lg object-cover shrink-0" />
                          ) : (
                            <div className="w-12 h-12 rounded-lg shrink-0" style={{ backgroundColor: h.color, opacity: h.isNoise ? 0.7 : 0.4 }} />
                          )}
                          <div className="flex-1 min-w-0">
                            <p className="text-xs font-bold text-rp-text leading-tight">{label}</p>
                            <p className="text-[10px] text-rp-muted mt-0.5">{h.count.toLocaleString()} images{h.isNoise ? ' · in no cluster' : ''}</p>
                            <div className="mt-1 h-1.5 bg-rp-hlMed rounded-full overflow-hidden">
                              <div className="h-full rounded-full" style={{ width: `${pct}%`, backgroundColor: h.color }} />
                            </div>
                          </div>
                          {breakdown && (
                            <ChevronDown
                              size={16}
                              aria-hidden="true"
                              className={`shrink-0 text-rp-muted transition-transform duration-200 ${showBreakdown ? 'rotate-180 text-rp-pine' : ''}`}
                            />
                          )}
                        </div>
                        {showBreakdown && (
                          <div className="px-3 pb-3 text-left">
                            <p className="text-[10px] font-semibold text-rp-muted uppercase mb-1">{breakdown.column}{breakdown.mixed ? <span className="ml-1 normal-case text-rp-gold">· mixed</span> : null}</p>
                            <ul className="space-y-0.5 text-[11px] text-rp-text">
                              {(breakdown.top || []).map(item => (
                                <li key={item.value} className="flex justify-between gap-2">
                                  <span className="truncate">{item.value}</span>
                                  <span className="font-mono tabular-nums text-rp-subtle">{formatShare(item.clusterShare)}</span>
                                </li>
                              ))}
                              {breakdown.otherShare > 0 && (
                                <li className="flex justify-between gap-2 text-rp-muted">
                                  <span>Other</span>
                                  <span className="font-mono tabular-nums">{formatShare(breakdown.otherShare)}</span>
                                </li>
                              )}
                            </ul>
                          </div>
                        )}
                      </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          {/* View Mode Tabs + Filters */}
          <div className="flex flex-col items-end gap-2">
            {/* View tabs */}
            <div className="pointer-events-auto rp-card flex items-center gap-0.5 md:gap-1 px-1.5 md:px-2 py-1.5">
              {Object.entries(VIEW_MODES).filter(([key]) => key !== 'timeline' || hasTimestamps).map(([key, { label }]) => (
                <button
                  key={key}
                  onClick={() => switchView(key)}
                  className={`flex items-center gap-1.5 px-2 md:px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
                    viewMode === key
                      ? 'bg-rp-pine text-white shadow-sm'
                      : 'text-rp-subtle hover:bg-rp-hlLow hover:text-rp-text'
                  }`}
                  title={label}
                >
                  {modeIcon(key)}
                  <span className="hidden md:inline">{label}</span>
                </button>
              ))}
              <div className="w-px h-4 bg-rp-hlHigh mx-0.5" />
              <button
                onClick={() => setShowMethods(true)}
                className="p-1.5 rounded-md text-rp-subtle hover:bg-rp-hlLow hover:text-rp-text transition-all"
                title="Methods and provenance"
                aria-label="Methods and provenance"
              >
                <BookOpen size={14} />
              </button>
              <button
                onClick={() => setShowStats(true)}
                className="p-1.5 rounded-md text-rp-subtle hover:bg-rp-hlLow hover:text-rp-text transition-all"
                title="Collection info"
              >
                <Info size={14} />
              </button>
            </div>

            {/* Checkbox filter bar */}
            {Object.keys(filterOptions).length > 0 && (
              <div className="pointer-events-auto rp-card hidden md:flex items-center gap-2 px-3 py-1.5 flex-wrap">
                <Filter size={11} className="text-rp-muted shrink-0" />
                {Object.keys(filterOptions).map(col => {
                  const selected = csvFilters[col] || new Set();
                  const count = selected.size;
                  return (
                    <div key={col} className="relative">
                      <button
                        onClick={() => { setOpenFilter(openFilter === col ? null : col); setFilterSearch(''); }}
                        className={`flex items-center gap-1 px-2 py-1 rounded-md text-[11px] transition-all border ${
                          count > 0
                            ? 'bg-rp-pine/10 border-rp-pine/30 text-rp-pine font-semibold'
                            : 'bg-rp-hlLow/50 border-transparent text-rp-subtle hover:border-rp-hlHigh'
                        }`}
                      >
                        <span className="truncate max-w-[80px]">{count > 0 ? `${col} (${count})` : col}</span>
                        <ChevronDown size={10} className={`shrink-0 transition-transform ${openFilter === col ? 'rotate-180' : ''}`} />
                      </button>
                      {openFilter === col && (() => {
                        const allVals = filterOptions[col] || [];
                        const hasSearch = allVals.length > 20;
                        const filtered = hasSearch && filterSearch
                          ? allVals.filter(v => v.toLowerCase().includes(filterSearch.toLowerCase()))
                          : allVals;
                        return (
                        <div className="absolute right-0 top-full mt-1 bg-rp-surface border border-rp-hlMed rounded-lg shadow-rp-lg max-h-72 overflow-hidden z-[100] min-w-[200px] flex flex-col">
                          {hasSearch && (
                            <div className="px-2 py-1.5 border-b border-rp-hlMed">
                              <input
                                type="text"
                                value={filterSearch}
                                onChange={(e) => setFilterSearch(e.target.value)}
                                placeholder={`Search ${col}...`}
                                className="w-full px-2 py-1 text-xs rounded border border-rp-hlMed bg-rp-base text-rp-text placeholder:text-rp-muted focus:outline-none focus:border-rp-pine"
                                autoFocus
                              />
                            </div>
                          )}
                          <div className="overflow-y-auto flex-1">
                          {count > 0 && (
                            <button
                              onClick={() => {
                                setCsvFilters(prev => {
                                  const next = { ...prev };
                                  delete next[col];
                                  setActiveHotspot(hotId => {
                                    const visSet = computeVisibleSet(hotId, next, hotspots, metadata, rangeFilters);
                                    relayout(viewMode, visSet);
                                    return hotId;
                                  });
                                  return next;
                                });
                              }}
                              className="w-full text-left px-3 py-1.5 text-xs text-rp-love hover:bg-rp-hlLow font-semibold border-b border-rp-hlMed"
                            >
                              Clear all
                            </button>
                          )}
                          {filtered.map(val => (
                            <label
                              key={val}
                              className="flex items-center gap-2 px-3 py-1.5 text-xs hover:bg-rp-hlLow transition-colors cursor-pointer"
                            >
                              <input
                                type="checkbox"
                                checked={selected.has(val)}
                                onChange={() => handleFilterChange(col, val)}
                                className="rounded border-rp-hlHigh text-rp-pine focus:ring-rp-pine/30 w-3.5 h-3.5"
                              />
                              <span className={selected.has(val) ? 'text-rp-pine font-semibold' : 'text-rp-text'}>{val}</span>
                            </label>
                          ))}
                          {hasSearch && filtered.length === 0 && (
                            <div className="px-3 py-2 text-xs text-rp-muted italic">No matches</div>
                          )}
                          </div>
                        </div>
                        );
                      })()}
                    </div>
                  );
                })}
                {activeFilterCount > 0 && (
                  <>
                    <span className="text-[10px] text-rp-muted">
                      {(visibleCount ?? stats.count).toLocaleString()}
                    </span>
                    <button onClick={clearAllFilters} className="text-[10px] font-semibold text-rp-love hover:underline ml-1">
                      Clear
                    </button>
                  </>
                )}
              </div>
            )}

            {/* Property and noise display controls */}
            <div className="flex items-center gap-2">
              {Object.keys(continuousFilterOptions).length > 0 && (
                <button
                  onClick={() => setShowRangePanel(p => !p)}
                  className={`pointer-events-auto cursor-pointer rp-card flex items-center gap-1.5 px-3 py-1.5 transition-all hover:shadow-rp-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rp-pine ${
                    showRangePanel || activeRangeCount > 0
                      ? 'ring-1 ring-rp-pine/30'
                      : ''
                  }`}
                >
                  <SlidersHorizontal size={12} className={`pointer-events-none ${activeRangeCount > 0 ? 'text-rp-pine' : 'text-rp-muted'}`} />
                  <span className={`pointer-events-none text-[11px] font-semibold ${activeRangeCount > 0 ? 'text-rp-pine' : 'text-rp-subtle'}`}>
                    Properties{activeRangeCount > 0 ? ` (${activeRangeCount})` : ''}
                  </span>
                </button>
              )}

              {noiseSupport.hasNoise && (
                <button
                  type="button"
                  onClick={() => changeNoiseDisplay(noiseDisplay === 'show' ? 'hide' : 'show')}
                  aria-pressed={noiseDisplay === 'hide'}
                  aria-label={`${noiseDisplay === 'show' ? 'Hide' : 'Show'} unclustered images`}
                  title={`${noiseDisplay === 'show' ? 'Hide' : 'Show'} unclustered images`}
                  className={`pointer-events-auto cursor-pointer rp-card flex items-center gap-1.5 px-3 py-1.5 transition-all hover:shadow-rp-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rp-pine ${
                    noiseDisplay === 'hide' ? 'ring-1 ring-rp-pine/30' : ''
                  }`}
                >
                  {noiseDisplay === 'hide' ? <EyeOff size={12} /> : <Eye size={12} />}
                  <span className="text-[11px] font-semibold text-rp-subtle">
                    Unclustered: {noiseDisplay === 'hide' ? 'Hidden' : 'Shown'}
                  </span>
                </button>
              )}
            </div>

            {/* Inline property slider cards */}
            {showRangePanel && Object.keys(continuousFilterOptions).length > 0 && (
              <div className="flex flex-col gap-1.5 w-[200px]">
                {/* Reset + close controls */}
                <div className="pointer-events-auto flex items-center justify-end gap-1.5 px-1">
                  {activeRangeCount > 0 && (
                    <button
                      onClick={() => {
                        setRangeFilters({});
                        setActiveHotspot(hotId => {
                          const visSet = computeVisibleSet(hotId, csvFilters, hotspots, metadata, {});
                          relayout(viewMode, visSet);
                          return hotId;
                        });
                      }}
                      className="cursor-pointer text-[9px] font-semibold text-rp-love hover:underline"
                    >
                      Reset all
                    </button>
                  )}
                  <button
                    onClick={() => setShowRangePanel(false)}
                    className="cursor-pointer pointer-events-auto p-0.5 rounded hover:bg-rp-hlLow transition-colors text-rp-muted"
                  >
                    <X size={12} />
                  </button>
                </div>
                {Object.entries(continuousFilterOptions).map(([col, { min, max, label }]) => {
                  const current = rangeFilters[col] || [min, max];
                  const isActive = rangeFilters[col] != null;
                  const pctLow = ((current[0] - min) / (max - min)) * 100;
                  const pctHigh = ((current[1] - min) / (max - min)) * 100;
                  return (
                    <div
                      key={col}
                      className={`pointer-events-auto rounded-xl border px-3 py-2 backdrop-blur-sm shadow-sm transition-all ${
                        isActive
                          ? 'bg-rp-surface/95 border-rp-pine/30 shadow-md'
                          : 'bg-rp-surface/90 border-rp-hlHigh hover:border-rp-hlMed'
                      }`}
                    >
                      <div className="flex justify-between items-baseline mb-1">
                        <span className={`text-[10px] font-bold uppercase tracking-wider ${isActive ? 'text-rp-pine' : 'text-rp-muted'}`}>{label}</span>
                        <span className={`text-[10px] font-mono tabular-nums ${isActive ? 'text-rp-pine' : 'text-rp-subtle'}`}>
                          {current[0]}–{current[1]}
                        </span>
                      </div>
                      <div className="relative h-5 flex items-center">
                        <div className="absolute inset-x-0 h-1.5 bg-rp-hlMed rounded-full" />
                        <div
                          className={`absolute h-1.5 rounded-full transition-colors ${isActive ? 'bg-rp-pine/50' : 'bg-rp-pine/20'}`}
                          style={{ left: `${pctLow}%`, right: `${100 - pctHigh}%` }}
                        />
                        <input
                          type="range"
                          min={min}
                          max={max}
                          step={1}
                          value={current[0]}
                          onChange={(e) => handleRangeChange(col, [Number(e.target.value), current[1]])}
                          className="absolute inset-0 w-full h-full appearance-none bg-transparent pointer-events-none z-[2] [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-rp-pine [&::-webkit-slider-thumb]:border-2 [&::-webkit-slider-thumb]:border-white [&::-webkit-slider-thumb]:shadow-md [&::-webkit-slider-thumb]:cursor-pointer [&::-webkit-slider-thumb]:pointer-events-auto [&::-webkit-slider-runnable-track]:bg-transparent [&::-webkit-slider-runnable-track]:h-0"
                        />
                        <input
                          type="range"
                          min={min}
                          max={max}
                          step={1}
                          value={current[1]}
                          onChange={(e) => handleRangeChange(col, [current[0], Number(e.target.value)])}
                          className="absolute inset-0 w-full h-full appearance-none bg-transparent pointer-events-none z-[3] [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-3 [&::-webkit-slider-thumb]:h-3 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-rp-pine [&::-webkit-slider-thumb]:border-2 [&::-webkit-slider-thumb]:border-white [&::-webkit-slider-thumb]:shadow-md [&::-webkit-slider-thumb]:cursor-pointer [&::-webkit-slider-thumb]:pointer-events-auto [&::-webkit-slider-runnable-track]:bg-transparent [&::-webkit-slider-runnable-track]:h-0"
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Bottom section — pinned to bottom */}
      <div className="absolute bottom-0 left-0 right-0 pointer-events-none z-50 p-4">
        <div className="flex flex-col gap-2 items-stretch">

          {/* Timeline indicator — offset from hotspots */}
          {viewMode === 'timeline' && timeRange && (() => {
            const range = timeRange.max - timeRange.min || 1;
            const loTs = timeRange.min + (timeFilter[0] / 1000) * range;
            const hiTs = timeRange.min + (timeFilter[1] / 1000) * range;
            const isSliderMoved = timeFilter[0] > 0 || timeFilter[1] < 1000;
            const fmtDate = (ts) => String(Math.round(ts));
            return (
            <div className="pointer-events-auto rp-card px-4 py-3 hidden md:block" style={{ marginLeft: showHotspots && hotspots.length > 0 ? '260px' : 0 }}>
              <div className="flex items-center gap-3 mb-2">
                <Clock size={14} className="text-rp-iris shrink-0" />
                <span className="text-xs font-bold text-rp-text">
                  {isSliderMoved
                    ? `${fmtDate(loTs)} — ${fmtDate(hiTs)}`
                    : `${fmtDate(timeRange.min)} — ${fmtDate(timeRange.max)}`
                  }
                </span>
                {timeRange.undated > 0 && (
                  <span className="text-[11px] text-rp-subtle">
                    {timeRange.undated.toLocaleString()} {timeRange.undated === 1 ? 'image' : 'images'} with no year, shown last
                  </span>
                )}
                {isSliderMoved && (
                  <button
                    onClick={() => { setTimeFilter([0, 1000]); timeFilterRef.current = [0, 1000]; }}
                    className="text-[10px] font-semibold text-rp-love hover:underline ml-auto"
                  >
                    Reset
                  </button>
                )}
              </div>
              {/* Dual range slider */}
              <div className="relative h-6">
                {/* Track background */}
                <div className="absolute top-1/2 -translate-y-1/2 left-0 right-0 h-1.5 bg-rp-hlMed rounded-full" />
                {/* Selected range highlight */}
                <div
                  className="absolute top-1/2 -translate-y-1/2 h-1.5 bg-rp-iris rounded-full transition-all duration-75"
                  style={{
                    left: `${timeFilter[0] / 10}%`,
                    right: `${100 - timeFilter[1] / 10}%`,
                  }}
                />
                {/* Low handle */}
                <input
                  type="range"
                  min={0}
                  max={1000}
                  value={timeFilter[0]}
                  onChange={(e) => {
                    const v = Math.min(parseInt(e.target.value), timeFilter[1] - 10);
                    setTimeFilter([v, timeFilter[1]]);
                    timeFilterRef.current = [v, timeFilter[1]];
                  }}
                  className="absolute inset-0 w-full h-full appearance-none bg-transparent pointer-events-none z-[2] [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-5 [&::-webkit-slider-thumb]:h-5 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-rp-iris [&::-webkit-slider-thumb]:border-2 [&::-webkit-slider-thumb]:border-white [&::-webkit-slider-thumb]:shadow-md [&::-webkit-slider-thumb]:cursor-pointer [&::-webkit-slider-thumb]:pointer-events-auto [&::-webkit-slider-thumb]:relative [&::-webkit-slider-thumb]:z-[2] [&::-webkit-slider-runnable-track]:bg-transparent [&::-webkit-slider-runnable-track]:h-0"
                />
                {/* High handle */}
                <input
                  type="range"
                  min={0}
                  max={1000}
                  value={timeFilter[1]}
                  onChange={(e) => {
                    const v = Math.max(parseInt(e.target.value), timeFilter[0] + 10);
                    setTimeFilter([timeFilter[0], v]);
                    timeFilterRef.current = [timeFilter[0], v];
                  }}
                  className="absolute inset-0 w-full h-full appearance-none bg-transparent pointer-events-none z-[3] [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:w-5 [&::-webkit-slider-thumb]:h-5 [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-rp-iris [&::-webkit-slider-thumb]:border-2 [&::-webkit-slider-thumb]:border-white [&::-webkit-slider-thumb]:shadow-md [&::-webkit-slider-thumb]:cursor-pointer [&::-webkit-slider-thumb]:pointer-events-auto [&::-webkit-slider-thumb]:relative [&::-webkit-slider-thumb]:z-[3] [&::-webkit-slider-runnable-track]:bg-transparent [&::-webkit-slider-runnable-track]:h-0"
                />
              </div>
              <div className="flex justify-between mt-1">
                <span className="text-[9px] text-rp-muted font-semibold">
                  {Math.round(timeRange.min)}
                </span>
                <span className="text-[9px] text-rp-muted font-semibold">
                  {Math.round(timeRange.max)}
                </span>
              </div>
            </div>
            );
          })()}

          <div className="flex justify-end items-end gap-3">

          <div className="flex flex-col items-end gap-2">
          {/* Zoom controls */}
          <div className="pointer-events-auto flex items-center gap-1 rp-card px-2 py-1.5">
            <button onClick={() => handleZoom('out')} className="p-1.5 rounded hover:bg-rp-hlLow transition-colors text-rp-subtle">
              <ZoomOut size={15} />
            </button>
            <div className="w-14 text-center text-[11px] font-semibold text-rp-text tabular-nums">
              <LiveValue read={() => `${((viewportRef.current?.scale.x ?? 0) / MAX_ZOOM * 100).toFixed(0)}%`} interval={isMobile ? 1000 : 200} />
            </div>
            <button onClick={() => handleZoom('in')} className="p-1.5 rounded hover:bg-rp-hlLow transition-colors text-rp-subtle">
              <ZoomIn size={15} />
            </button>
            <div className="w-px h-4 bg-rp-hlHigh mx-0.5" />
            <button onClick={handleFitAll} className="p-1.5 rounded hover:bg-rp-hlLow transition-colors text-rp-subtle" title="Fit all">
              <Maximize2 size={15} />
            </button>
          </div>

          {/* Clustered / unclustered counter: fixed totals for the whole collection */}
          {!loading && stats.count > 0 && (() => {
            const unclustered = noiseSupport.rawCount;
            const clustered = stats.count - unclustered;
            const unclusteredPct = Math.round((unclustered / stats.count) * 100);
            const clusteredPct = 100 - unclusteredPct;
            return (
              <div
                className="pointer-events-auto rp-card flex flex-col gap-1 px-3 py-1.5"
                role="status"
                title="HDBSCAN places every image either in a cluster or in no cluster. Counts are for the whole collection."
              >
                <div className="flex flex-wrap items-baseline justify-center gap-x-2 text-[10px] md:text-[11px] font-semibold text-rp-subtle">
                  <span className="whitespace-nowrap"><span className="font-bold text-rp-text tabular-nums">{clustered.toLocaleString()}</span> clustered ({clusteredPct}%)</span>
                  <span className="text-rp-muted" aria-hidden="true">·</span>
                  <span className="whitespace-nowrap"><span className="font-bold text-rp-text tabular-nums">{unclustered.toLocaleString()}</span> unclustered ({unclusteredPct}%)</span>
                </div>
                <div className="flex h-1.5 w-full rounded-full overflow-hidden bg-rp-hlMed" aria-hidden="true">
                  <div className="h-full bg-rp-pine" style={{ width: `${(clustered / stats.count) * 100}%` }} />
                  <div className="h-full" style={{ width: `${(unclustered / stats.count) * 100}%`, backgroundColor: NOISE_COLOR }} />
                </div>
              </div>
            );
          })()}
          </div>


        </div>
        </div>
      </div>



      {/* ── Left-edge Hotspot Toggle ─────────────── */}
      {!loading && hotspots.length > 0 && (
        <button
          onClick={() => setShowHotspots(p => !p)}
          className={`flex absolute z-[90] top-1/2 -translate-y-1/2 pointer-events-auto transition-all duration-300 ${
            showHotspots ? 'left-[180px] md:left-[260px]' : 'left-0'
          } bg-rp-surface border border-l-0 border-rp-hlHigh rounded-r-lg shadow-rp px-1.5 py-6 hover:bg-rp-hlLow flex-col items-center gap-2`}
          title="Toggle hotspots"
        >
          {showHotspots ? (
            <ChevronLeft size={16} className="text-rp-pine" />
          ) : (
            <ChevronRight size={16} className="text-rp-pine" />
          )}
          <span className="text-[9px] font-bold text-rp-muted uppercase tracking-widest" style={{ writingMode: 'vertical-rl' }}>Hotspots</span>
        </button>
      )}

      {/* ── Right-edge Tab Toggle ─────────────── */}
      <button
        onClick={() => setShowDetailPanel(p => !p)}
        className={`hidden md:flex absolute z-[90] top-1/2 -translate-y-1/2 pointer-events-auto transition-all duration-300 ${
          showDetailPanel ? 'right-[340px]' : 'right-0'
        } bg-rp-surface border border-r-0 border-rp-hlHigh rounded-l-lg shadow-rp px-1.5 py-6 hover:bg-rp-hlLow flex-col items-center gap-2`}
        title="Toggle detail panel"
      >
        {showDetailPanel ? (
          <ChevronRight size={16} className="text-rp-pine" />
        ) : (
          <ChevronLeft size={16} className="text-rp-pine" />
        )}
        <span className="text-[9px] font-bold text-rp-muted uppercase tracking-widest" style={{ writingMode: 'vertical-rl' }}>Panel</span>
      </button>

      {/* ── Detail Panel ─────────────────────── */}
      {showDetailPanel && (
        <div className="absolute inset-y-0 right-0 w-full md:w-[340px] z-[100] bg-rp-surface border-l border-rp-hlHigh p-6 md:p-8 flex flex-col gap-5 shadow-[-12px_0_40px_-10px_rgba(87,82,121,0.1)] overflow-y-auto">
          <button
            onClick={() => setShowDetailPanel(false)}
            className="absolute top-4 right-4 p-1.5 rounded-lg border border-rp-hlHigh hover:bg-rp-love hover:text-white hover:border-rp-love transition-all text-rp-muted"
          >
            <X size={16} />
          </button>
          {selectedItem ? (
            <>
              <div>
                <p className="text-[10px] font-semibold text-rp-muted uppercase tracking-widest">Image</p>
                <h2 className="text-2xl font-extrabold text-rp-text tracking-tight leading-none mt-1">
                  #{selectedItem.id}
                </h2>
                <div className="h-0.5 w-10 bg-rp-love rounded-full mt-2" />
              </div>
              {/* Thumbnail — canvas-based extraction from atlas */}
              {pointsRef.current[selectedItem.id] && (
                <DetailThumb
                  point={pointsRef.current[selectedItem.id]}
                  atlasTextures={atlasTexturesRef.current}
                  res={pointsRef.current[selectedItem.id].drawSize}
                />
              )}
              {/* ── Similar Images ── */}
              {neighborsRef.current && (() => {
                const neighbors = getNeighbors(selectedItem.id);
                if (neighbors.length === 0) return null;
                return (
                  <div>
                    <p className="text-[10px] font-semibold text-rp-muted uppercase tracking-widest mb-2">
                      Similar Images ({neighbors.length})
                    </p>
                    <div className="flex flex-wrap gap-1.5">
                      {neighbors.map(({ id: nId, distance }) => (
                        <NeighborThumb
                          key={nId}
                          imageId={nId}
                          size={56}
                          onClick={() => flyToImage(nId)}
                        />
                      ))}
                    </div>
                  </div>
                );
              })()}
              <div className="space-y-2">
                {[
                  ['Position', `${selectedItem.x.toFixed(1)}, ${selectedItem.y.toFixed(1)}`],
                  ['Grid Cell', `${Math.floor(selectedItem.x / SPATIAL_CELL_SIZE)}, ${Math.floor(selectedItem.y / SPATIAL_CELL_SIZE)}`],
                  ...(metadata?.rows?.[selectedItem.id]
                    ? Object.entries(metadata.rows[selectedItem.id])
                        .filter(([k]) => k !== 'id')
                        .map(([k, v]) => {
                          if (k === 'cluster' && String(v) === '-1') {
                            return [k, 'Unclustered'];
                          }
                          if (k === 'cluster' && v !== '' && v !== undefined && v !== null) {
                            return [k, `Hotspot ${hotspotNumber(v)}`];
                          }
                          return [k, v];
                        })
                    : []),
                ].map(([k, v]) => (
                  <div key={k} className="flex justify-between items-baseline border-b border-rp-hlMed/50 pb-1.5">
                    <span className="text-[10px] font-semibold text-rp-muted uppercase">{SCORE_LABELS[k] || k}</span>
                    <span className="text-xs font-bold text-rp-text font-mono">{v}</span>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div className="flex flex-col items-center justify-center flex-1 text-center">
              <Eye size={32} className="text-rp-muted mb-3" />
              <p className="text-sm font-bold text-rp-text">No image selected</p>
              <p className="text-xs text-rp-muted mt-1">Click an image to see details</p>
            </div>
          )}
        </div>
      )}

      {/* ── Tooltip ─────────────────────────── */}
       {tooltip && viewMode !== 'color' && (
        <div
          className="absolute z-[80] pointer-events-none bg-rp-surface/95 backdrop-blur-md rounded-lg border border-rp-hlMed shadow-rp px-3 py-2"
          style={{ left: tooltip.x + 16, top: tooltip.y - 8, maxWidth: '260px' }}
        >
          {(() => {
            const meta = metadata?.rows?.[tooltip.id];
            const title = meta?.title;
            const artist = meta?.artist;
            const cluster = meta?.cluster;
            const clusterLabel = String(cluster) === '-1'
              ? 'Unclustered'
              : (cluster !== undefined && cluster !== null && cluster !== '')
                ? `Hotspot ${hotspotNumber(cluster)}`
                : null;
            return (
              <>
                {title && <p className="text-xs font-bold text-rp-text leading-snug">{title}</p>}
                {artist && <p className="text-[10px] text-rp-muted">{artist}</p>}
                {clusterLabel && <p className="text-[10px] text-rp-pine font-medium mt-0.5">{clusterLabel}</p>}
                {!title && !artist && <p className="text-xs font-bold text-rp-text">Image #{tooltip.id}</p>}
              </>
            );
          })()}
        </div>
      )}

      {/* ── Methods / provenance modal ───────── */}
      {showMethods && (
        <div className="absolute inset-0 z-[200] bg-black/30 flex items-center justify-center p-4 md:p-8" onClick={() => setShowMethods(false)}>
          <div className="bg-rp-surface rounded-2xl border border-rp-hlMed shadow-rp-lg max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 md:p-8" onClick={e => e.stopPropagation()}>
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center gap-3">
                <div className="bg-rp-pine text-white p-2 rounded-lg"><BookOpen size={18} /></div>
                <div>
                  <h2 className="text-xl font-extrabold text-rp-text">Methods &amp; Provenance</h2>
                  <p className="text-xs text-rp-muted">Parameters recorded for this analysis</p>
                </div>
              </div>
              <button onClick={() => setShowMethods(false)} aria-label="Close methods panel" className="p-1.5 rounded-lg border border-rp-hlHigh hover:bg-rp-love hover:text-white transition-all text-rp-muted">
                <X size={16} />
              </button>
            </div>
            {analysisConfig ? (
              <div className="space-y-5 text-sm">
                {[
                  ['Embedding model', analysisConfig.embedding?.modelId],
                  ['Embedding backend', analysisConfig.embedding?.backend],
                  ['Layout', analysisConfig.layout ? `UMAP 2-D, ${analysisConfig.layout.metric}` : null],
                  ['Layout n_neighbors', analysisConfig.layout?.nNeighbors],
                  ['Layout min_dist', analysisConfig.layout?.minDist],
                  ['Clustering space', analysisConfig.clusterSpace ? `UMAP ${analysisConfig.clusterSpace.dimensions}-D, ${analysisConfig.clusterSpace.metric}` : null],
                  ['Clustering n_neighbors', analysisConfig.clusterSpace?.nNeighbors],
                  ['Clustering min_dist', analysisConfig.clusterSpace?.minDist],
                  ['Neighbors', analysisConfig.neighbors ? `${analysisConfig.neighbors.k} nearest, ${analysisConfig.neighbors.metric} on ${analysisConfig.neighbors.dimensions}-D CLIP` : null],
                  ['Random seed', analysisConfig.layout ? (analysisConfig.layout.seed ?? 'None') : null],
                  ['HDBSCAN min. cluster size', analysisConfig.hdbscan?.minClusterSize],
                  ['HDBSCAN min. samples', analysisConfig.hdbscan?.minSamples],
                  ['HDBSCAN selection', analysisConfig.hdbscan?.selectionMethod],
                  ['Unclustered images', analysisConfig.hdbscan?.noisePolicy === 'preserve-unassigned'
                    ? `${(analysisConfig.hdbscan?.noiseCount ?? noiseSupport.rawCount).toLocaleString()}, kept unclustered (not reassigned)`
                    : analysisConfig.hdbscan?.noisePolicy],
                  ['Hotspot breakdown', analysisConfig.labels?.column ? `Top values of metadata column "${analysisConfig.labels.column}"` : 'None (no --label-column given)'],
                  ['Mixed below', analysisConfig.labels?.column ? `${Math.round((analysisConfig.labels.mixedThreshold ?? 0.5) * 100)}% of cluster` : null],
                ].filter(([, value]) => value !== undefined && value !== null).map(([key, value]) => (
                  <div key={key} className="flex justify-between gap-6 border-b border-rp-hlMed/50 pb-2">
                    <span className="text-rp-muted">{key}</span>
                    <span className="font-semibold text-rp-text text-right break-all">{String(value)}</span>
                  </div>
                ))}
                {clipLabelsRef.current && Object.keys(clipLabelsRef.current).length > 0 && (
                  <div>
                    <h3 className="font-bold text-rp-text mb-1">Cluster label evidence</h3>
                    <p className="text-[11px] text-rp-muted mb-2">Up to five values per hotspot: share of the hotspot · share of all images with that value</p>
                    <div className="space-y-2">
                      {Object.entries(clipLabelsRef.current)
                        .sort(([a], [b]) => hotspotNumber(a) - hotspotNumber(b))
                        .map(([clusterId, data]) => (
                        <details key={clusterId} className="rounded-lg border border-rp-hlMed px-3 py-2">
                          <summary className="cursor-pointer text-xs font-semibold text-rp-text">
                            Hotspot {hotspotNumber(clusterId)}
                            {data.size ? <span className="ml-1 font-normal text-rp-muted">({data.size.toLocaleString()} images)</span> : null}
                            {data.mixed && <span className="ml-2 text-rp-gold">Mixed</span>}
                          </summary>
                          <ol className="mt-2 space-y-1 text-[11px] text-rp-muted">
                            {(data.top || []).map((item, index) => (
                              <li key={`${item.value}-${index}`} className="flex justify-between gap-3">
                                <span>{index + 1}. {item.value}</span>
                                <span className="font-mono tabular-nums">{formatShare(item.clusterShare)} · {formatShare(item.categoryShare)}</span>
                              </li>
                            ))}
                            {data.otherShare > 0 && (
                              <li className="flex justify-between gap-3">
                                <span>Other</span>
                                <span className="font-mono tabular-nums">{formatShare(data.otherShare)}</span>
                              </li>
                            )}
                          </ol>
                        </details>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <p className="text-sm text-rp-muted">No analysis provenance was supplied with this collection.</p>
            )}
          </div>
        </div>
      )}

      {/* ── Stats Modal ──────────────────────── */}
      {showStats && (
        <div className="absolute inset-0 z-[200] bg-black/30 flex items-center justify-center p-8" onClick={() => setShowStats(false)}>
          <div className="bg-rp-surface rounded-2xl border border-rp-hlMed shadow-rp-lg max-w-lg w-full p-8" onClick={e => e.stopPropagation()}>
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center gap-3">
                <div className="bg-rp-pine text-white p-2 rounded-lg">
                  <Database size={18} />
                </div>
                <h2 className="text-xl font-extrabold text-rp-text">Collection Stats</h2>
              </div>
              <button onClick={() => setShowStats(false)} className="p-1.5 rounded-lg border border-rp-hlHigh hover:bg-rp-love hover:text-white transition-all text-rp-muted">
                <X size={16} />
              </button>
            </div>
            <div className="space-y-3">
              {[
                ['Total Images', stats.count.toLocaleString()],
                ['Clusters', hotspots.filter(h => !h.isNoise).length.toString()],
                ['Clustered images', (stats.count - noiseSupport.rawCount).toLocaleString()],
                ['Unclustered images', noiseSupport.rawCount.toLocaleString()],
                ['Atlas Textures', String(stats.atlasCount || '?')],
                ['Thumbnail Size', `${thumbSizeRef.current}px`],
                ['Current View', VIEW_MODES[viewMode]?.label || viewMode],
                ['Render FPS', <LiveValue key="fps" read={() => String(Math.round(appRef.current?.ticker?.FPS ?? 0))} interval={500} />],
              ].map(([k, v]) => (
                <div key={k} className="flex justify-between items-baseline border-b border-rp-hlMed/50 pb-2">
                  <span className="text-sm text-rp-muted">{k}</span>
                  <span className="text-sm font-bold text-rp-text">{v}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── Loading overlay ───────────────────────────── */}
      {/* Full-screen overlay during boot, compact pill during atlas loading */}
      {(loading || loadPhase === 'preview') && !error && (
        <div className={loading
          ? "absolute inset-0 z-[1000] bg-rp-base flex flex-col items-center justify-center"
          : "absolute bottom-6 left-1/2 -translate-x-1/2 z-[1000] pointer-events-none"
        }>
          {loading ? (
            /* ── Full-screen boot overlay ──── */
            <div className="flex flex-col items-center gap-6 max-w-sm w-full px-8">
              <ImageSpaceLogo size={72} />
              <div className="text-center">
                <h1 className="text-3xl font-extrabold tracking-tight text-rp-text">ImageSpace</h1>
                <p className="text-sm text-rp-muted mt-1">Loading collection...</p>
              </div>
              <div className="w-full space-y-2">
                <div className="w-full h-2.5 bg-rp-hlMed rounded-full overflow-hidden shadow-inner">
                  <div
                    className="h-full bg-gradient-to-r from-rp-pine to-rp-foam rounded-full transition-all duration-500 ease-out"
                    style={{ width: `${loadProgress || 15}%` }}
                  />
                </div>
                <p className="text-xs text-rp-subtle font-medium text-center">{statusMsg}</p>
              </div>
            </div>
          ) : (
            <LoadPill progress={loadProgress} msg={statusMsg} />
          )}
        </div>
      )}

      {/* ── HD upgrade compact pill ──── */}
      {loadPhase === 'hd' && !error && (
        <div className="absolute bottom-6 left-1/2 -translate-x-1/2 z-[1000] pointer-events-none">
          <LoadPill progress={loadProgress} msg={statusMsg} />
        </div>
      )}

      {/* ── Error ────────────────────────────── */}
      {error && (
        <div className="absolute inset-0 z-[2000] bg-rp-base flex items-center justify-center p-8">
          <div className="bg-rp-love/10 border border-rp-love/30 rounded-2xl p-10 max-w-lg w-full text-center">
            <h2 className="text-2xl font-extrabold text-rp-love mb-3">Load Error</h2>
            <code className="text-sm text-rp-text bg-rp-overlay rounded-lg p-3 block break-all">{error}</code>
            <button onClick={() => window.location.reload()} className="mt-6 rp-btn bg-rp-love text-white mx-auto">
              Reload
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

