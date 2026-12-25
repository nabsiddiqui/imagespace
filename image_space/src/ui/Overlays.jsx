import { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Clock, Maximize2, ZoomIn, ZoomOut } from 'lucide-react';
import { NOISE_CLUSTER, NOISE_COLOR } from '../layout.js';
import { DualRange, Logo } from './common.jsx';

const MAP_PX = 160;
const MAX_DOTS = 5000;

export const Minimap = ({ engine: { cloud, points }, hideNoise }) => {
  const ref = useRef(null);
  const frame = useRef(null); // world bounds of the map
  useEffect(() => {
    const { count, mapX, mapY, cluster } = points;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < count; i++) {
      minX = Math.min(minX, mapX[i]); maxX = Math.max(maxX, mapX[i]);
      minY = Math.min(minY, mapY[i]); maxY = Math.max(maxY, mapY[i]);
    }
    const f = frame.current = { minX, minY, w: maxX - minX || 1, h: maxY - minY || 1 };
    const place = (v, min, span) => ((v - min) / span) * (MAP_PX - 4) + 2;

    // The dots never move, so they are drawn once.
    const dots = document.createElement('canvas');
    dots.width = dots.height = MAP_PX;
    const pen = dots.getContext('2d');
    pen.fillStyle = 'rgba(180, 40, 40, 0.55)';
    for (let i = 0; i < count; i += Math.max(1, Math.floor(count / MAX_DOTS))) {
      if (hideNoise && cluster[i] === NOISE_CLUSTER) continue;
      pen.fillRect(place(mapX[i], f.minX, f.w), place(mapY[i], f.minY, f.h), 2, 2);
    }

    const ctx = ref.current.getContext('2d');
    ctx.strokeStyle = 'rgba(180, 40, 40, 0.9)';
    ctx.lineWidth = 1.5;
    const draw = () => {
      const a = cloud.toWorld(0, 0), b = cloud.toWorld(cloud.width, cloud.height);
      ctx.clearRect(0, 0, MAP_PX, MAP_PX);
      ctx.drawImage(dots, 0, 0);
      const x = place(a.x, f.minX, f.w), y = place(a.y, f.minY, f.h);
      ctx.strokeRect(x, y, place(b.x, f.minX, f.w) - x, place(b.y, f.minY, f.h) - y);
    };
    draw();
    cloud.viewListeners.add(draw);
    return () => cloud.viewListeners.delete(draw);
  }, [cloud, points, hideNoise]);

  return (
    <canvas
      ref={ref}
      width={MAP_PX}
      height={MAP_PX}
      className="absolute bottom-[128px] right-4 z-[40] rounded-lg border border-rp-hlMed shadow-rp-lg cursor-crosshair opacity-90 hover:opacity-100 transition-opacity w-[100px] h-[100px] md:w-[160px] md:h-[160px]"
      style={{ background: 'rgba(250,244,237,0.9)' }}
      onClick={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        const { minX, minY, w, h } = frame.current;
        cloud.moveTo({
          x: minX + ((e.clientX - rect.left) / rect.width) * w,
          y: minY + ((e.clientY - rect.top) / rect.height) * h,
        }, 300);
      }}
    />
  );
};

/* Keeps its own state, so moving the mouse never re-renders the rest of the page. */
export const Tooltip = ({ cloud, meta, cluster, hotspotNumber }) => {
  const [tip, setTip] = useState(null);
  useEffect(() => {
    cloud.onHover = (id, point) => setTip(id >= 0 && point ? { id, ...point } : null);
    return () => { cloud.onHover = () => {}; };
  }, [cloud]);
  if (!tip) return null;
  const title = meta?.text.title?.[tip.id], artist = meta?.text.artist?.[tip.id];
  const group = cluster[tip.id];
  const flip = tip.x > cloud.width - 300;
  return (
    <div
      className="absolute z-[80] pointer-events-none bg-rp-surface/95 rounded-lg border border-rp-hlMed shadow-rp px-3 py-2"
      style={{ left: tip.x + (flip ? -28 : 28), top: tip.y - 8, maxWidth: '260px', transform: flip ? 'translateX(-100%)' : undefined }}
    >
      {title && <p className="text-xs font-bold text-rp-text leading-snug">{title}</p>}
      {artist && <p className="text-[10px] text-rp-muted">{artist}</p>}
      <p className="text-[10px] text-rp-pine font-medium mt-0.5">{group === NOISE_CLUSTER ? 'Unclustered' : `Hotspot ${hotspotNumber(group)}`}</p>
      {!title && !artist && <p className="text-xs font-bold text-rp-text">Image #{tip.id}</p>}
    </div>
  );
};

const ZoomReadout = ({ cloud, maxZoom }) => {
  const read = () => Math.round((cloud.camera.zoom / maxZoom) * 100);
  const [value, setValue] = useState(read);
  useEffect(() => {
    const update = () => setValue(read());
    update();
    cloud.viewListeners.add(update);
    return () => cloud.viewListeners.delete(update);
  }, [cloud]);
  return `${value}%`;
};

export const ZoomControls = ({ cloud, maxZoom }) => {
  const button = 'p-1.5 rounded hover:bg-rp-hlLow transition-colors text-rp-subtle';
  return (
    <div className="pointer-events-auto flex items-center gap-1 rp-card px-2 py-1.5">
      <button onClick={() => cloud.zoomBy(1 / 1.5)} className={button} aria-label="Zoom out"><ZoomOut size={15} /></button>
      <div className="w-14 text-center text-[11px] font-semibold text-rp-text tabular-nums"><ZoomReadout cloud={cloud} maxZoom={maxZoom} /></div>
      <button onClick={() => cloud.zoomBy(1.5)} className={button} aria-label="Zoom in"><ZoomIn size={15} /></button>
      <div className="w-px h-4 bg-rp-hlHigh mx-0.5" />
      <button onClick={() => cloud.fit(300)} className={button} title="Fit all" aria-label="Fit all"><Maximize2 size={15} /></button>
    </div>
  );
};

/* Clustered / unclustered counter: fixed totals for the whole collection. */
export const Counter = ({ total, unclustered }) => {
  const clustered = total - unclustered;
  const unclusteredPct = Math.round((unclustered / total) * 100);
  return (
    <div
      className="pointer-events-auto rp-card flex flex-col gap-1 px-3 py-1.5"
      role="status"
      title="HDBSCAN places every image either in a cluster or in no cluster. Counts are for the whole collection."
    >
      <div className="flex flex-wrap items-baseline justify-center gap-x-2 text-[10px] md:text-[11px] font-semibold text-rp-subtle">
        <span className="whitespace-nowrap"><span className="font-bold text-rp-text tabular-nums">{clustered.toLocaleString()}</span> clustered ({100 - unclusteredPct}%)</span>
        <span className="text-rp-muted" aria-hidden="true">·</span>
        <span className="whitespace-nowrap"><span className="font-bold text-rp-text tabular-nums">{unclustered.toLocaleString()}</span> unclustered ({unclusteredPct}%)</span>
      </div>
      <div className="flex h-1.5 w-full rounded-full overflow-hidden bg-rp-hlMed" aria-hidden="true">
        <div className="h-full bg-rp-pine" style={{ width: `${(clustered / total) * 100}%` }} />
        <div className="h-full" style={{ width: `${(unclustered / total) * 100}%`, backgroundColor: NOISE_COLOR }} />
      </div>
    </div>
  );
};

export const Timeline = ({ span: { min, max, undated }, years, setYears, inset }) => {
  const value = years ? [Math.max(min, years[0]), Math.min(max, years[1])] : [min, max];
  return (
    <div className={`pointer-events-auto rp-card px-4 py-3 hidden md:block ${inset ? 'ml-[260px]' : ''}`}>
      <div className="flex items-center gap-3 mb-2">
        <Clock size={14} className="text-rp-iris shrink-0" />
        <span className="text-xs font-bold text-rp-text">{value[0]} — {value[1]}</span>
        {undated > 0 && (
          <span className="text-[11px] text-rp-subtle">
            {undated.toLocaleString()} {undated === 1 ? 'image' : 'images'} with no year, shown last
          </span>
        )}
        {years && (
          <button onClick={() => setYears(null)} className="text-[10px] font-semibold text-rp-love hover:underline ml-auto">Reset</button>
        )}
      </div>
      <DualRange
        big min={min} max={max} value={value} label="Years"
        onChange={([from, to]) => setYears(from <= min && to >= max ? null : [from, to])}
      />
      <div className="flex justify-between mt-1 text-[9px] text-rp-muted font-semibold">
        <span>{min}</span>
        <span>{max}</span>
      </div>
    </div>
  );
};

/* Tab on the left or right edge that slides a panel in and out. */
export const PanelToggle = ({ side, label, title, open, onClick }) => {
  const left = side === 'left';
  const Icon = left === open ? ChevronLeft : ChevronRight;
  const place = left
    ? `flex border-l-0 rounded-r-lg ${open ? 'left-[180px] md:left-[260px]' : 'left-0'}`
    : `hidden md:flex border-r-0 rounded-l-lg ${open ? 'right-[340px]' : 'right-0'}`;
  return (
    <button
      onClick={onClick}
      aria-expanded={open}
      className={`${place} absolute z-[90] top-1/2 -translate-y-1/2 pointer-events-auto transition-all duration-300 bg-rp-surface border border-rp-hlHigh shadow-rp px-1.5 py-6 hover:bg-rp-hlLow flex-col items-center gap-2`}
      title={title}
    >
      <Icon size={16} className="text-rp-pine" />
      <span className="text-[9px] font-bold text-rp-muted uppercase tracking-widest" style={{ writingMode: 'vertical-rl' }}>{label}</span>
    </button>
  );
};

/* Full-screen until the map can be drawn, then a small pill until the images are in. */
export const Loading = ({ booting, progress, count }) => {
  if (booting) {
    return (
      <div className="absolute inset-0 z-[1000] bg-rp-base flex flex-col items-center justify-center gap-6 px-8">
        <Logo size={72} />
        <div className="text-center">
          <h1 className="text-3xl font-extrabold tracking-tight text-rp-text">ImageSpace</h1>
          <p className="text-sm text-rp-muted mt-1">Loading collection...</p>
        </div>
      </div>
    );
  }
  if (progress >= 1) return null;
  return (
    <div className="absolute bottom-6 left-1/2 -translate-x-1/2 z-[1000] pointer-events-none" role="status">
      <div className="bg-rp-surface/90 border border-rp-hlMed rounded-full shadow-rp-lg px-5 py-2 text-xs font-bold text-rp-pine tabular-nums whitespace-nowrap">
        Loading {count.toLocaleString()} images{progress > 0 ? ` · ${Math.round(progress * 100)}%` : '...'}
      </div>
    </div>
  );
};

export const ErrorScreen = ({ message }) => (
  <div className="absolute inset-0 z-[2000] bg-rp-base flex items-center justify-center p-8">
    <div className="bg-rp-love/10 border border-rp-love/30 rounded-2xl p-10 max-w-lg w-full text-center">
      <h2 className="text-2xl font-extrabold text-rp-love mb-3">Load Error</h2>
      <code className="text-sm text-rp-text bg-rp-overlay rounded-lg p-3 block break-all">{message}</code>
      <button onClick={() => window.location.reload()} className="mt-6 rp-btn bg-rp-love text-white mx-auto">Reload</button>
    </div>
  </div>
);
