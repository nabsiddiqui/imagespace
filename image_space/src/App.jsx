import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ImageCloud } from './cloud.js';
import {
  atlasLevels, exportCsv, fetchJson, loadManifest, loadMetadata, loadNeighbors, loadOverview, loadPoints, overviewShape,
} from './data.js';
import {
  COLOR_SAMPLES, NOISE_CLUSTER, appearance, applyFilters, arrange, colorKeys, findClusters, isMapView, mapOrder,
} from './layout.js';
import { readHash, writeHash } from './permalink.js';
import { DetailPanel } from './ui/DetailPanel.jsx';
import { MethodsModal, StatsModal } from './ui/Modals.jsx';
import { Counter, ErrorScreen, Loading, Minimap, PanelToggle, Timeline, Tooltip, ZoomControls } from './ui/Overlays.jsx';
import { Sidebar } from './ui/Sidebar.jsx';
import { Toolbar, VIEWS } from './ui/Toolbar.jsx';

// Deepest zoom allowed; the zoom readout is relative to it. Beyond it
// thumbnails would only get blurrier.
const MAX_ZOOM = 0.8;
const MOVE_MS = 650;

// Phones get smaller caches, and skip full-size atlases too big for their memory.
const isPhone = /iPhone|iPod/i.test(navigator.userAgent)
  || (/Android/i.test(navigator.userAgent) && /Mobile/i.test(navigator.userAgent))
  || (screen.width < 768 && navigator.maxTouchPoints > 1);

const start = readHash();

export default function App() {
  const canvasRef = useRef(null);
  const [engine, setEngine] = useState(null); // { cloud, points, clusters, order, levels, labels, manifest, config }
  const [progress, setProgress] = useState(0); // overview loading, 1 = done
  const [error, setError] = useState(null);
  const [meta, setMeta] = useState(null);
  const [loaded, setLoaded] = useState(false); // everything that can affect the layout has arrived
  const [neighborsOf, setNeighborsOf] = useState(null);

  const [view, setView] = useState(start.view ?? 'tsne');
  const [hotspot, setHotspot] = useState(start.hotspot ?? null);
  const [categories, setCategories] = useState(start.categories); // { column: Set of values }
  const [ranges, setRanges] = useState(start.ranges);             // { column: [min, max] }
  const [hideNoise, setHideNoise] = useState(start.hideNoise);
  const [years, setYears] = useState(start.years ?? null);        // Timeline range, null = all
  const [selected, setSelected] = useState(start.image ?? -1);
  const [showPanel, setShowPanel] = useState(start.image !== undefined);
  const [showSidebar, setShowSidebar] = useState(window.innerWidth >= 768); // starts closed on phones
  const sidebarRef = useRef(showSidebar); // read when fitting; toggling the sidebar must not move the map
  sidebarRef.current = showSidebar;
  const [modal, setModal] = useState(null); // 'methods' | 'stats'

  /* ── Load ── */
  useEffect(() => {
    let cloud = null, cancelled = false;
    (async () => {
      const manifest = await loadManifest();
      const [points, labels, config] = await Promise.all([
        loadPoints(manifest), fetchJson('cluster_labels.json'), fetchJson('analysis_config.json'),
      ]);
      if (cancelled) return;
      const clusters = findClusters(points);
      const overview = overviewShape(manifest, points.count);
      const levels = atlasLevels(manifest, points);
      const usable = isPhone && manifest.atlasSize > 2048 ? levels.slice(0, 1) : levels;
      cloud = new ImageCloud(canvasRef.current, {
        count: points.count,
        size: manifest.thumbSize || 64,
        overview,
        levels: usable.filter(level => level.tile > overview.tile),
        noise: Uint8Array.from(points.cluster, c => (c === NOISE_CLUSTER ? 1 : 0)),
        maxZoom: MAX_ZOOM,
        small: isPhone,
      });
      setEngine({
        cloud, points, clusters, order: mapOrder(points, clusters), levels: usable, manifest,
        labels: labels ?? {}, config: config ?? manifest.provenance ?? null,
      });

      await loadOverview(manifest, points, levels, overview, (source, done) => {
        if (cancelled) return;
        cloud.setOverview(source, done === 1);
        setProgress(done);
      });
      if (cancelled) return;
      Object.assign(points, colorKeys(cloud.colorSamples(COLOR_SAMPLES), points.count, overview.columns));

      // Metadata and neighbors wait until the images are on screen.
      const metadata = await loadMetadata(points.count);
      if (cancelled) return;
      if (metadata?.text.timestamp) points.year = Int32Array.from(metadata.text.timestamp, t => parseInt(t) || 0);
      setMeta(metadata);
      setLoaded(true);
      const neighbors = await loadNeighbors();
      if (!cancelled) setNeighborsOf(() => neighbors);
    })().catch((err) => {
      console.error('Boot failure:', err);
      if (!cancelled) setError(err.message);
    });
    return () => { cancelled = true; cloud?.destroy(); };
  }, []);

  /* ── Filters ── */
  const mask = useMemo(
    () => engine && applyFilters(engine.points, meta, { hotspot, categories, ranges, hideNoise }),
    [engine, meta, hotspot, categories, ranges, hideNoise],
  );

  const yearSpan = useMemo(() => {
    if (!engine || !meta) return null;
    const { year, count } = engine.points;
    let min = Infinity, max = -Infinity, undated = 0;
    for (let i = 0; i < count; i++) {
      if (mask && !mask[i]) continue;
      if (year[i] > 0) { min = Math.min(min, year[i]); max = Math.max(max, year[i]); } else undated++;
    }
    return min <= max ? { min, max, undated } : null;
  }, [engine, meta, mask]);
  const hasYears = useMemo(() => !!meta && engine.points.year.some(y => y > 0), [engine, meta]);

  /* ── Apply state to the map ── */
  // Color and Timeline depend on data that arrives after the first paint.
  const pending = (view === 'color' && progress < 1) || (view === 'timeline' && !meta);
  const layoutMask = isMapView(view) ? null : mask; // in map views a filter moves nothing
  const arranged = useRef(false);
  const linked = useRef(start.at); // camera from a shared link, held until everything has loaded

  const yearFilter = view === 'timeline' ? years : null;
  useEffect(() => {
    if (!engine) return;
    const { alpha, grey } = appearance(view, engine.points, mask, hideNoise, yearFilter);
    // The Color view is about the images' own colors, so nothing is tinted there.
    engine.cloud.setAppearance(alpha, grey, view !== 'color');
  }, [engine, view, mask, hideNoise, yearFilter]);

  useEffect(() => {
    if (!engine) return;
    const { cloud, points, order } = engine;
    const targets = arrange(view, points, layoutMask, cloud.size, cloud.targets);
    cloud.sidewaysPan = view === 'timeline';
    const wide = window.innerWidth >= 768;
    cloud.insets = { left: wide && sidebarRef.current ? 260 : 0, bottom: wide && view === 'timeline' ? 200 : 0 };
    const first = !arranged.current;
    arranged.current = true;
    cloud.setLayout({ targets, order }, !first);
    cloud.fit(first ? 0 : MOVE_MS);
    if (linked.current && view === (start.view ?? 'tsne')) cloud.moveTo(linked.current);
  }, [engine, view, layoutMask, pending]);
  useEffect(() => { if (loaded) linked.current = null; }, [loaded]); // must follow the effect above

  /* ── Selection ── */
  const trail = useRef({ ids: [], index: 0 }); // images the arrow keys step through
  const select = useCallback((id, { fly = false, keepTrail = false } = {}) => {
    setSelected(id);
    setShowPanel(true);
    if (!keepTrail) trail.current = { ids: [], index: 0 };
    if (fly && engine) {
      const { cloud } = engine;
      cloud.moveTo({ x: cloud.targets[id * 2], y: cloud.targets[id * 2 + 1], zoom: MAX_ZOOM }, MOVE_MS);
    }
  }, [engine]);

  const step = useCallback((direction) => {
    if (selected < 0 || !neighborsOf) return;
    if (!trail.current.ids.length) trail.current = { ids: [selected, ...neighborsOf(selected)], index: 0 };
    const { ids, index } = trail.current;
    const next = Math.min(ids.length - 1, Math.max(0, index + direction));
    if (next === index) return;
    trail.current.index = next;
    select(ids[next], { fly: true, keepTrail: true });
  }, [selected, neighborsOf, select]);

  const hiddenSelection = hideNoise && engine && selected >= 0 && engine.points.cluster[selected] === NOISE_CLUSTER;
  useEffect(() => {
    if (hiddenSelection) { setSelected(-1); setShowPanel(false); }
  }, [hiddenSelection]);

  useEffect(() => { if (engine) engine.cloud.onClick = select; }, [engine, select]);
  useEffect(() => { engine?.cloud.setSelected(showPanel ? selected : -1); }, [engine, selected, showPanel]);

  /* ── Keyboard ── */
  const views = Object.keys(VIEWS).filter(key => key !== 'timeline' || hasYears);
  useEffect(() => {
    const onKey = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'Escape') {
        if (modal) setModal(null);
        else setShowPanel(false);
      } else if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) {
        return;
      } else if (views[Number(e.key) - 1]) {
        setView(views[Number(e.key) - 1]);
      } else if (showPanel && (e.key === 'ArrowRight' || e.key === 'ArrowLeft')) {
        e.preventDefault();
        step(e.key === 'ArrowRight' ? 1 : -1);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  /* ── Address bar: a copied link reopens the same view ── */
  useEffect(() => {
    if (!engine) return;
    const { cloud } = engine;
    let timer = 0;
    const save = () => {
      clearTimeout(timer);
      timer = setTimeout(() => writeHash({
        view, hotspot, categories, ranges, hideNoise, years: yearFilter,
        image: showPanel && selected >= 0 ? selected : undefined, at: cloud.place,
      }), 400);
    };
    save();
    cloud.viewListeners.add(save);
    return () => { clearTimeout(timer); cloud.viewListeners.delete(save); };
  }, [engine, view, hotspot, categories, ranges, hideNoise, yearFilter, selected, showPanel]);

  /* ── Render ── */
  const clusters = engine?.clusters ?? [];
  const listed = hideNoise ? clusters.filter(c => !c.isNoise) : clusters;
  const hotspotNumber = (cid) => clusters.findIndex(c => c.id === Number(cid)) + 1;
  const count = engine?.points.count ?? 0;
  const unclustered = clusters.find(c => c.isNoise)?.count ?? 0;
  const shown = mask ? mask.total : count;

  return (
    <div className="relative w-screen h-screen bg-rp-base font-sans select-none overflow-hidden">
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />

      {engine && (
        <>
          {view === 'tsne' && <Minimap engine={engine} hideNoise={hideNoise} />}

          <div className="absolute top-0 left-0 right-0 pointer-events-none z-50 p-4">
            <div className="flex justify-between items-start gap-3">
              <Sidebar
                engine={engine} clusters={listed} open={showSidebar} active={hotspot} ready={progress === 1}
                onPick={(id) => {
                  setHotspot(hotspot === id ? null : id);
                  if (hotspot !== id && isMapView(view)) engine.cloud.fit(MOVE_MS);
                }}
              />
              <Toolbar
                view={view} views={views} onView={setView} onModal={setModal}
                meta={meta} hotspot={hotspot} shown={shown}
                categories={categories} setCategories={setCategories}
                ranges={ranges} setRanges={setRanges}
                hasNoise={unclustered > 0} hideNoise={hideNoise}
                onToggleNoise={() => { setHideNoise(!hideNoise); setHotspot(null); }}
                onClear={() => { setCategories({}); setRanges({}); setHotspot(null); }}
                onExport={() => exportCsv(meta, mask)}
              />
            </div>
          </div>

          <div className="absolute bottom-0 left-0 right-0 pointer-events-none z-50 p-4">
            <div className="flex flex-col gap-2 items-stretch">
              {view === 'timeline' && yearSpan && (
                <Timeline span={yearSpan} years={years} setYears={setYears} inset={showSidebar && listed.length > 0} />
              )}
              <div className="flex flex-col items-end gap-2">
                <ZoomControls cloud={engine.cloud} maxZoom={MAX_ZOOM} />
                <Counter total={count} unclustered={unclustered} />
              </div>
            </div>
          </div>

          <PanelToggle side="left" label="Hotspots" title="Toggle hotspots" open={showSidebar} onClick={() => setShowSidebar(!showSidebar)} />
          <PanelToggle side="right" label="Panel" title="Toggle detail panel" open={showPanel} onClick={() => setShowPanel(!showPanel)} />

          {showPanel && (
            <DetailPanel
              engine={engine} meta={meta} id={selected} neighborsOf={neighborsOf} hotspotNumber={hotspotNumber}
              onOpen={(id) => select(id, { fly: true })} onClose={() => setShowPanel(false)}
            />
          )}
          {view !== 'color' && <Tooltip cloud={engine.cloud} meta={meta} cluster={engine.points.cluster} hotspotNumber={hotspotNumber} />}
          {modal === 'methods' && (
            <MethodsModal config={engine.config} labels={engine.labels} unclustered={unclustered} hotspotNumber={hotspotNumber} onClose={() => setModal(null)} />
          )}
          {modal === 'stats' && (
            <StatsModal onClose={() => setModal(null)} rows={[
              ['Total Images', count.toLocaleString()],
              ['Clusters', String(clusters.filter(c => !c.isNoise).length)],
              ['Clustered images', (count - unclustered).toLocaleString()],
              ['Unclustered images', unclustered.toLocaleString()],
              ['Atlas Textures', String(engine.manifest.atlasCount)],
              ['Thumbnail Size', `${engine.cloud.size}px`],
              ['Current View', VIEWS[view].label],
            ]} />
          )}
        </>
      )}

      {error ? <ErrorScreen message={error} /> : <Loading booting={!engine} progress={progress} count={count} />}
    </div>
  );
}
