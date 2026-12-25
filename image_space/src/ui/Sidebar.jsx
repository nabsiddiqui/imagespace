import { useMemo } from 'react';
import { ChevronDown } from 'lucide-react';
import { NOISE_COLOR } from '../layout.js';
import { Logo, Thumb, formatShare } from './common.jsx';

/* Most common metadata values in a hotspot. */
const Breakdown = ({ data }) => (
  <div className="px-3 pb-3 text-left">
    <p className="text-[10px] font-semibold text-rp-muted uppercase mb-1">
      {data.column}{data.mixed ? <span className="ml-1 normal-case text-rp-gold">· mixed</span> : null}
    </p>
    <ul className="space-y-0.5 text-[11px] text-rp-text">
      {(data.top || []).map(item => (
        <li key={item.value} className="flex justify-between gap-2">
          <span className="truncate">{item.value}</span>
          <span className="font-mono tabular-nums text-rp-subtle">{formatShare(item.clusterShare)}</span>
        </li>
      ))}
      {data.otherShare > 0 && (
        <li className="flex justify-between gap-2 text-rp-muted">
          <span>Other</span>
          <span className="font-mono tabular-nums">{formatShare(data.otherShare)}</span>
        </li>
      )}
    </ul>
  </div>
);

const Hotspot = ({ cluster, label, share, breakdown, active, levels, ready, onClick }) => {
  const expanded = !!breakdown && active;
  return (
    <button
      onClick={onClick}
      aria-pressed={active}
      aria-expanded={breakdown ? expanded : undefined}
      className={`w-full shrink-0 bg-rp-surface/90 rounded-xl border border-rp-hlMed shadow-rp transition-all duration-200 ${
        active ? 'ring-2 ring-inset ring-rp-pine shadow-rp-lg' : 'hover:shadow-rp-lg hover:border-rp-pine/40'
      }`}
    >
      <div className="flex items-center gap-3 p-3">
        {cluster.isNoise || !ready ? (
          <div className="w-12 h-12 rounded-lg shrink-0" style={{ backgroundColor: cluster.color, opacity: cluster.isNoise ? 0.7 : 0.4 }} />
        ) : (
          <Thumb id={cluster.nearest} levels={levels} size={48} className="rounded-lg shrink-0 bg-rp-hlMed" />
        )}
        <div className="flex-1 min-w-0">
          <p className="text-xs font-bold text-rp-text leading-tight">{label}</p>
          <p className="text-[10px] text-rp-muted mt-0.5">{cluster.count.toLocaleString()} images{cluster.isNoise ? ' · in no cluster' : ''}</p>
          <div className="mt-1 h-1.5 bg-rp-hlMed rounded-full overflow-hidden">
            <div className="h-full rounded-full" style={{ width: `${share * 100}%`, backgroundColor: cluster.color }} />
          </div>
        </div>
        {breakdown && (
          <ChevronDown
            size={16}
            aria-hidden="true"
            className={`shrink-0 text-rp-muted transition-transform duration-200 ${expanded ? 'rotate-180 text-rp-pine' : ''}`}
          />
        )}
      </div>
      {expanded && <Breakdown data={breakdown} />}
    </button>
  );
};

/* `ready` holds the thumbnails back until the map itself has loaded. */
export const Sidebar = ({ engine, clusters, open, active, ready, onPick }) => {
  const coarse = useMemo(() => engine.levels.slice(0, 1), [engine]);
  const allNoise = clusters.length === 1 && clusters[0].isNoise;
  return (
    <div className="flex flex-col gap-2">
      <div className="pointer-events-auto rp-card flex items-center gap-2 md:gap-3">
        <Logo size={32} />
        <h1 className="hidden md:block text-lg font-extrabold tracking-tight text-rp-text leading-none">ImageSpace</h1>
      </div>
      {clusters.length > 0 && (
        <div className={`h-[calc(100vh-100px)] border-r border-rp-hlHigh pr-3 transition-all duration-300 overflow-hidden ${open ? 'w-[180px] md:w-[240px] opacity-100' : 'w-0 opacity-0 invisible'}`}>
          <div className="pointer-events-auto flex flex-col gap-1.5 md:gap-2 w-full h-full overflow-y-auto scrollbar-thin">
            {allNoise ? (
              <div className="bg-rp-surface/90 rounded-xl border border-rp-hlMed shadow-rp p-4" role="status">
                <div className="w-10 h-2 rounded-full mb-3" style={{ backgroundColor: NOISE_COLOR }} />
                <p className="text-xs font-bold text-rp-text">No clusters found</p>
                <p className="text-[10px] text-rp-muted mt-1 leading-relaxed">
                  HDBSCAN left all {clusters[0].count.toLocaleString()} images unclustered.
                </p>
              </div>
            ) : clusters.map((cluster, i) => (
              <Hotspot
                key={cluster.id}
                cluster={cluster}
                label={cluster.isNoise ? 'Unclustered' : `Hotspot ${i + 1}`}
                share={cluster.count / engine.points.count}
                breakdown={cluster.isNoise ? null : engine.labels[cluster.id]}
                active={active === cluster.id}
                levels={coarse}
                ready={ready}
                onClick={() => onPick(cluster.id)}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
