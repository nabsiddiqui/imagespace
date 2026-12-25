import { useMemo } from 'react';
import { Eye } from 'lucide-react';
import { CloseButton, SCORE_LABELS, Thumb } from './common.jsx';

export const DetailPanel = ({ engine, meta, id, neighborsOf, hotspotNumber, onOpen, onClose }) => {
  const neighbors = useMemo(() => (id >= 0 && neighborsOf ? neighborsOf(id) : []), [id, neighborsOf]);
  const { targets } = engine.cloud;
  const describe = (column, value) => {
    if (column !== 'cluster' || value === '') return value;
    return value === '-1' ? 'Unclustered' : `Hotspot ${hotspotNumber(value)}`;
  };
  const rows = id < 0 ? [] : [
    ['Position', `${targets[id * 2].toFixed(1)}, ${targets[id * 2 + 1].toFixed(1)}`],
    ...(meta?.columns ?? []).filter(column => column !== 'id').map(column => [column, describe(column, meta.text[column][id])]),
  ];
  return (
    <div className="absolute inset-y-0 right-0 w-full md:w-[340px] z-[100] bg-rp-surface border-l border-rp-hlHigh p-6 md:p-8 flex flex-col gap-5 shadow-[-12px_0_40px_-10px_rgba(87,82,121,0.1)] overflow-y-auto select-text">
      <CloseButton onClick={onClose} label="Close detail panel" className="absolute top-4 right-4" />
      {id >= 0 ? (
        <>
          <div>
            <p className="text-[10px] font-semibold text-rp-muted uppercase tracking-widest">Image</p>
            <h2 className="text-2xl font-extrabold text-rp-text tracking-tight leading-none mt-1">#{id}</h2>
            <div className="h-0.5 w-10 bg-rp-love rounded-full mt-2" />
          </div>
          <Thumb id={id} levels={engine.levels} size={128} className="rounded-xl border border-rp-hlMed mx-auto bg-rp-hlLow shrink-0" />
          {neighbors.length > 0 && (
            <div>
              <p className="text-[10px] font-semibold text-rp-muted uppercase tracking-widest mb-2">Similar Images ({neighbors.length})</p>
              <div className="flex flex-wrap gap-1.5">
                {neighbors.map(n => (
                  <button
                    key={n}
                    onClick={() => onOpen(n)}
                    className="rounded-lg overflow-hidden border-2 border-rp-hlMed hover:border-rp-pine transition-all hover:scale-105 shrink-0 box-content w-14 h-14"
                    title={meta?.text.title?.[n] || `Image #${n}`}
                  >
                    <Thumb id={n} levels={engine.levels} size={56} className="block" />
                  </button>
                ))}
              </div>
            </div>
          )}
          <div className="space-y-2">
            {rows.map(([column, value]) => (
              <div key={column} className="flex justify-between items-baseline gap-3 border-b border-rp-hlMed/50 pb-1.5">
                <span className="text-[10px] font-semibold text-rp-muted uppercase">{SCORE_LABELS[column] || column}</span>
                <span className="text-xs font-bold text-rp-text font-mono text-right break-words min-w-0">{value}</span>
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
  );
};
