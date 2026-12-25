import { BookOpen, Database } from 'lucide-react';
import { CloseButton, formatShare } from './common.jsx';

const Modal = ({ title, subtitle, Icon, wide, onClose, children }) => (
  <div className="absolute inset-0 z-[200] bg-black/30 flex items-center justify-center p-4 md:p-8" onClick={onClose}>
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      className={`bg-rp-surface rounded-2xl border border-rp-hlMed shadow-rp-lg w-full max-h-[85vh] overflow-y-auto p-6 md:p-8 ${wide ? 'max-w-2xl' : 'max-w-lg'}`}
      onClick={e => e.stopPropagation()}
    >
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="bg-rp-pine text-white p-2 rounded-lg"><Icon size={18} /></div>
          <div>
            <h2 className="text-xl font-extrabold text-rp-text">{title}</h2>
            {subtitle && <p className="text-xs text-rp-muted">{subtitle}</p>}
          </div>
        </div>
        <CloseButton onClick={onClose} label={`Close ${title}`} />
      </div>
      {children}
    </div>
  </div>
);

const Rows = ({ rows }) => rows.filter(([, value]) => value !== undefined && value !== null).map(([key, value]) => (
  <div key={key} className="flex justify-between gap-6 border-b border-rp-hlMed/50 pb-2 text-sm">
    <span className="text-rp-muted">{key}</span>
    <span className="font-semibold text-rp-text text-right break-words min-w-0">{String(value)}</span>
  </div>
));

const LabelEvidence = ({ labels, hotspotNumber }) => (
  <div>
    <h3 className="font-bold text-rp-text mb-1">Cluster label evidence</h3>
    <p className="text-[11px] text-rp-muted mb-2">Up to five values per hotspot: share of the hotspot · share of all images with that value</p>
    <div className="space-y-2">
      {Object.entries(labels).sort(([a], [b]) => hotspotNumber(a) - hotspotNumber(b)).map(([id, data]) => (
        <details key={id} className="rounded-lg border border-rp-hlMed px-3 py-2">
          <summary className="cursor-pointer text-xs font-semibold text-rp-text">
            Hotspot {hotspotNumber(id)}
            {data.size ? <span className="ml-1 font-normal text-rp-muted">({data.size.toLocaleString()} images)</span> : null}
            {data.mixed && <span className="ml-2 text-rp-gold">Mixed</span>}
          </summary>
          <ol className="mt-2 space-y-1 text-[11px] text-rp-muted">
            {(data.top || []).map((item, i) => (
              <li key={item.value} className="flex justify-between gap-3">
                <span>{i + 1}. {item.value}</span>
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
);

export const MethodsModal = ({ config, labels, unclustered, hotspotNumber, onClose }) => {
  const { embedding, layout, clusterSpace, neighbors, hdbscan, labels: labelling } = config ?? {};
  return (
    <Modal title="Methods & Provenance" subtitle="Parameters recorded for this analysis" Icon={BookOpen} wide onClose={onClose}>
      {config ? (
        <div className="space-y-5">
          <Rows rows={[
            ['Embedding model', embedding?.modelId],
            ['Embedding backend', embedding?.backend],
            ['Layout', layout && `UMAP 2-D, ${layout.metric}`],
            ['Layout n_neighbors', layout?.nNeighbors],
            ['Layout min_dist', layout?.minDist],
            ['Clustering space', clusterSpace && `UMAP ${clusterSpace.dimensions}-D, ${clusterSpace.metric}`],
            ['Clustering n_neighbors', clusterSpace?.nNeighbors],
            ['Clustering min_dist', clusterSpace?.minDist],
            ['Neighbors', neighbors && `${neighbors.k} nearest, ${neighbors.metric} on ${neighbors.dimensions}-D CLIP`],
            ['Random seed', layout && (layout.seed ?? 'None')],
            ['HDBSCAN min. cluster size', hdbscan?.minClusterSize],
            ['HDBSCAN min. samples', hdbscan?.minSamples],
            ['HDBSCAN selection', hdbscan?.selectionMethod],
            ['Unclustered images', hdbscan?.noisePolicy === 'preserve-unassigned'
              ? `${(hdbscan.noiseCount ?? unclustered).toLocaleString()}, kept unclustered (not reassigned)`
              : hdbscan?.noisePolicy],
            ['Hotspot breakdown', labelling?.column ? `Top values of metadata column "${labelling.column}"` : 'None (no --label-column given)'],
            ['Mixed below', labelling?.column && `${Math.round((labelling.mixedThreshold ?? 0.5) * 100)}% of cluster`],
          ]} />
          {Object.keys(labels).length > 0 && <LabelEvidence labels={labels} hotspotNumber={hotspotNumber} />}
        </div>
      ) : (
        <p className="text-sm text-rp-muted">No analysis provenance was supplied with this collection.</p>
      )}
    </Modal>
  );
};

export const StatsModal = ({ rows, onClose }) => (
  <Modal title="Collection Stats" Icon={Database} onClose={onClose}>
    <div className="space-y-3"><Rows rows={rows} /></div>
  </Modal>
);
