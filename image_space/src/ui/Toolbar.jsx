import { useEffect, useRef, useState } from 'react';
import {
  BookOpen, ChevronDown, Clock, Download, Eye, EyeOff, Filter, Grid, Info, Magnet, Palette, SlidersHorizontal, X,
} from 'lucide-react';
import { DualRange, SCORE_LABELS } from './common.jsx';

export const VIEWS = {
  tsne: { label: 'UMAP', Icon: Eye },
  snap: { label: 'Snap', Icon: Magnet },
  grid: { label: 'Grid', Icon: Grid },
  color: { label: 'Color', Icon: Palette },
  timeline: { label: 'Timeline', Icon: Clock },
};

const without = (object, key) => Object.fromEntries(Object.entries(object).filter(([k]) => k !== key));

const ViewTabs = ({ view, views, onView, onModal }) => (
  <div className="pointer-events-auto rp-card flex items-center gap-0.5 md:gap-1 px-1.5 md:px-2 py-1.5">
    {views.map((key, i) => {
      const { label, Icon } = VIEWS[key];
      return (
        <button
          key={key}
          onClick={() => onView(key)}
          aria-pressed={view === key}
          className={`flex items-center gap-1.5 px-2 md:px-3 py-1.5 rounded-md text-xs font-semibold transition-all ${
            view === key ? 'bg-rp-pine text-white shadow-sm' : 'text-rp-subtle hover:bg-rp-hlLow hover:text-rp-text'
          }`}
          title={`${label} (${i + 1})`}
        >
          <Icon size={14} />
          <span className="hidden md:inline">{label}</span>
        </button>
      );
    })}
    <div className="w-px h-4 bg-rp-hlHigh mx-0.5" />
    {[['methods', 'Methods and provenance', BookOpen], ['stats', 'Collection info', Info]].map(([key, label, Icon]) => (
      <button
        key={key}
        onClick={() => onModal(key)}
        className="p-1.5 rounded-md text-rp-subtle hover:bg-rp-hlLow hover:text-rp-text transition-all"
        title={label}
        aria-label={label}
      >
        <Icon size={14} />
      </button>
    ))}
  </div>
);

/* One metadata column: a button that opens a searchable list of its values. */
const CategoryFilter = ({ column, values, selected, open, onOpen, onChange }) => {
  const [search, setSearch] = useState('');
  useEffect(() => setSearch(''), [open]);
  const searchable = values.length > 20;
  const matches = search ? values.filter(v => v.toLowerCase().includes(search.toLowerCase())) : values;
  const toggle = (value) => {
    const next = new Set(selected);
    if (!next.delete(value)) next.add(value);
    onChange(next);
  };
  return (
    <div className="relative">
      <button
        onClick={onOpen}
        aria-expanded={open}
        className={`flex items-center gap-1 px-2 py-1 rounded-md text-[11px] transition-all border ${
          selected.size > 0
            ? 'bg-rp-pine/10 border-rp-pine/30 text-rp-pine font-semibold'
            : 'bg-rp-hlLow/50 border-transparent text-rp-subtle hover:border-rp-hlHigh'
        }`}
      >
        <span className="truncate max-w-[80px]">{selected.size > 0 ? `${column} (${selected.size})` : column}</span>
        <ChevronDown size={10} className={`shrink-0 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div className="absolute right-0 top-full mt-1 bg-rp-surface border border-rp-hlMed rounded-lg shadow-rp-lg max-h-72 overflow-hidden z-[100] min-w-[200px] flex flex-col">
          {searchable && (
            <div className="px-2 py-1.5 border-b border-rp-hlMed">
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder={`Search ${column}...`}
                className="w-full px-2 py-1 text-xs rounded border border-rp-hlMed bg-rp-base text-rp-text placeholder:text-rp-muted focus:outline-none focus:border-rp-pine"
                autoFocus
              />
            </div>
          )}
          <div className="overflow-y-auto flex-1">
            {selected.size > 0 && (
              <button
                onClick={() => onChange(new Set())}
                className="w-full text-left px-3 py-1.5 text-xs text-rp-love hover:bg-rp-hlLow font-semibold border-b border-rp-hlMed"
              >
                Clear all
              </button>
            )}
            {matches.map(value => (
              <label key={value} className="flex items-center gap-2 px-3 py-1.5 text-xs hover:bg-rp-hlLow transition-colors cursor-pointer">
                <input
                  type="checkbox"
                  checked={selected.has(value)}
                  onChange={() => toggle(value)}
                  className="rounded border-rp-hlHigh text-rp-pine focus:ring-rp-pine/30 w-3.5 h-3.5"
                />
                <span className={selected.has(value) ? 'text-rp-pine font-semibold' : 'text-rp-text'}>{value}</span>
              </label>
            ))}
            {matches.length === 0 && <div className="px-3 py-2 text-xs text-rp-muted italic">No matches</div>}
          </div>
        </div>
      )}
    </div>
  );
};

const RangePanel = ({ meta, ranges, setRanges, onClose }) => (
  <div className="flex flex-col gap-1.5 w-[200px]">
    <div className="pointer-events-auto flex items-center justify-end gap-1.5 px-1">
      {Object.keys(ranges).length > 0 && (
        <button onClick={() => setRanges({})} className="text-[9px] font-semibold text-rp-love hover:underline">Reset all</button>
      )}
      <button onClick={onClose} aria-label="Close properties" className="p-0.5 rounded hover:bg-rp-hlLow transition-colors text-rp-muted">
        <X size={12} />
      </button>
    </div>
    {Object.entries(meta.ranges).map(([column, { min, max }]) => {
      const active = !!ranges[column];
      const current = ranges[column] || [min, max];
      const label = SCORE_LABELS[column] || column;
      return (
        <div
          key={column}
          className={`pointer-events-auto rounded-xl border px-3 py-2 backdrop-blur-sm shadow-sm transition-all ${
            active ? 'bg-rp-surface/95 border-rp-pine/30 shadow-md' : 'bg-rp-surface/90 border-rp-hlHigh hover:border-rp-hlMed'
          }`}
        >
          <div className="flex justify-between items-baseline mb-1">
            <span className={`text-[10px] font-bold uppercase tracking-wider ${active ? 'text-rp-pine' : 'text-rp-muted'}`}>{label}</span>
            <span className={`text-[10px] font-mono tabular-nums ${active ? 'text-rp-pine' : 'text-rp-subtle'}`}>{current[0]}–{current[1]}</span>
          </div>
          <DualRange
            min={min} max={max} value={current} label={label} active={active}
            onChange={(value) => setRanges(value[0] <= min && value[1] >= max ? without(ranges, column) : { ...ranges, [column]: value })}
          />
        </div>
      );
    })}
  </div>
);

export const Toolbar = ({
  view, views, onView, onModal, meta, hotspot, shown,
  categories, setCategories, ranges, setRanges, hasNoise, hideNoise, onToggleNoise, onClear, onExport,
}) => {
  const [openColumn, setOpenColumn] = useState(null);
  const [showRanges, setShowRanges] = useState(false);
  const bar = useRef(null);
  useEffect(() => {
    if (!openColumn) return;
    const close = (e) => {
      if (e.key === 'Escape') { e.stopPropagation(); setOpenColumn(null); }
      if (e.type === 'pointerdown' && !bar.current?.contains(e.target)) setOpenColumn(null);
    };
    document.addEventListener('pointerdown', close, true);
    document.addEventListener('keydown', close, true);
    return () => {
      document.removeEventListener('pointerdown', close, true);
      document.removeEventListener('keydown', close, true);
    };
  }, [openColumn]);

  const rangeCount = Object.keys(ranges).length;
  const filtered = rangeCount > 0 || hotspot !== null || Object.keys(categories).length > 0;
  const cardButton = 'pointer-events-auto rp-card flex items-center gap-1.5 px-3 py-1.5 transition-all hover:shadow-rp-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rp-pine';

  return (
    <div className="flex flex-col items-end gap-2">
      <ViewTabs view={view} views={views} onView={onView} onModal={onModal} />

      {meta && (
        <div ref={bar} className="pointer-events-auto rp-card hidden md:flex items-center gap-2 px-3 py-1.5 flex-wrap">
          <Filter size={11} className="text-rp-muted shrink-0" />
          {Object.entries(meta.categories).map(([column, { values }]) => (
            <CategoryFilter
              key={column} column={column} values={values} selected={categories[column] ?? new Set()}
              open={openColumn === column} onOpen={() => setOpenColumn(openColumn === column ? null : column)}
              onChange={(next) => setCategories(next.size ? { ...categories, [column]: next } : without(categories, column))}
            />
          ))}
          {filtered && (
            <>
              <span className="text-[10px] text-rp-muted tabular-nums">{shown.toLocaleString()}</span>
              <button onClick={onClear} className="text-[10px] font-semibold text-rp-love hover:underline ml-1">Clear</button>
            </>
          )}
          <button
            onClick={onExport}
            className="p-1 rounded-md text-rp-subtle hover:bg-rp-hlLow hover:text-rp-text transition-all"
            title={`Download a CSV of ${filtered ? 'these' : 'all'} ${shown.toLocaleString()} images`}
            aria-label="Download CSV"
          >
            <Download size={12} />
          </button>
        </div>
      )}

      <div className="flex items-center gap-2">
        {meta && Object.keys(meta.ranges).length > 0 && (
          <button
            onClick={() => setShowRanges(!showRanges)}
            aria-expanded={showRanges}
            className={`${cardButton} ${showRanges || rangeCount > 0 ? 'ring-1 ring-rp-pine/30' : ''}`}
          >
            <SlidersHorizontal size={12} className={rangeCount > 0 ? 'text-rp-pine' : 'text-rp-muted'} />
            <span className={`text-[11px] font-semibold ${rangeCount > 0 ? 'text-rp-pine' : 'text-rp-subtle'}`}>
              Properties{rangeCount > 0 ? ` (${rangeCount})` : ''}
            </span>
          </button>
        )}
        {hasNoise && (
          <button
            onClick={onToggleNoise}
            aria-pressed={hideNoise}
            aria-label={`${hideNoise ? 'Show' : 'Hide'} unclustered images`}
            title={`${hideNoise ? 'Show' : 'Hide'} unclustered images`}
            className={`${cardButton} ${hideNoise ? 'ring-1 ring-rp-pine/30' : ''}`}
          >
            {hideNoise ? <EyeOff size={12} /> : <Eye size={12} />}
            <span className="text-[11px] font-semibold text-rp-subtle">Unclustered: {hideNoise ? 'Hidden' : 'Shown'}</span>
          </button>
        )}
      </div>

      {meta && showRanges && <RangePanel meta={meta} ranges={ranges} setRanges={setRanges} onClose={() => setShowRanges(false)} />}
    </div>
  );
};
