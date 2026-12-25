import { useEffect, useRef } from 'react';
import { X } from 'lucide-react';

/* Display names for computed scores, shared by the range sliders and the detail panel. */
export const SCORE_LABELS = {
  brightness: 'Brightness',
  complexity: 'Complexity',
  edge_density: 'Edge Density',
  outlier_score: 'Uniqueness',
  cluster_confidence: 'Cluster Fit',
};

/* Whole-percent share, with '<1%' for small non-zero shares. */
export const formatShare = (share) => (share > 0 && share < 0.005 ? '<1%' : `${Math.round(share * 100)}%`);

export const Logo = ({ size = 40 }) => (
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

/* One image on a small canvas, drawn from each of `levels` in turn as it loads. */
export const Thumb = ({ id, levels, size, className = '' }) => {
  const ref = useRef(null);
  const px = Math.round(size * Math.min(2, window.devicePixelRatio || 1));
  useEffect(() => {
    let current = true, sharpest = -1;
    const ctx = ref.current.getContext('2d');
    ctx.clearRect(0, 0, px, px);
    levels.forEach((level, i) => level.thumb(id).then((bitmap) => {
      if (current && i > sharpest) {
        sharpest = i;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(bitmap, 0, 0, px, px);
      }
      bitmap.close();
    }).catch(() => { /* a missing atlas leaves the placeholder */ }));
    return () => { current = false; };
  }, [id, levels, px]);
  return <canvas ref={ref} width={px} height={px} className={className} style={{ width: size, height: size }} />;
};

/* Two-handled range slider. */
export const DualRange = ({ min, max, value, onChange, label, big = false, active = true }) => {
  const [low, high] = value;
  const percent = (v) => ((v - min) / (max - min || 1)) * 100;
  return (
    <div className={`dual-range ${big ? 'dual-range-big h-6' : 'h-5'} relative`}>
      <div className="absolute top-1/2 -translate-y-1/2 inset-x-0 h-1.5 bg-rp-hlMed rounded-full" />
      <div
        className={`absolute top-1/2 -translate-y-1/2 h-1.5 rounded-full ${big ? 'bg-rp-iris' : active ? 'bg-rp-pine/50' : 'bg-rp-pine/20'}`}
        style={{ left: `${percent(low)}%`, right: `${100 - percent(high)}%` }}
      />
      <input
        type="range" aria-label={`${label}, from`} min={min} max={max} value={low}
        onChange={(e) => onChange([Math.min(Number(e.target.value), high), high])}
        style={{ zIndex: low > (min + max) / 2 ? 3 : 2 }}
      />
      <input
        type="range" aria-label={`${label}, to`} min={min} max={max} value={high}
        onChange={(e) => onChange([low, Math.max(Number(e.target.value), low)])}
        style={{ zIndex: 2 }}
      />
    </div>
  );
};

export const CloseButton = ({ onClick, label, className = '' }) => (
  <button
    onClick={onClick}
    aria-label={label}
    className={`p-1.5 rounded-lg border border-rp-hlHigh hover:bg-rp-love hover:text-white hover:border-rp-love transition-all text-rp-muted ${className}`}
  >
    <X size={16} />
  </button>
);
