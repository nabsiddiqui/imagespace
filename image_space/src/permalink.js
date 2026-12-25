/* The current view, filters, open image, and camera, kept in the URL hash. */

const VIEWS = new Set(['tsne', 'snap', 'grid', 'color', 'timeline']);
const numbers = (text) => {
  const list = (text ?? '').split(',').map(Number);
  return text && list.every(Number.isFinite) ? list : null;
};

export function readHash(hash = window.location.hash) {
  const params = new URLSearchParams(hash.slice(1));
  const state = { categories: {}, ranges: {}, hideNoise: params.get('unclustered') === 'hidden' };
  const view = params.get('view') === 'umap' ? 'tsne' : params.get('view');
  if (VIEWS.has(view)) state.view = view;
  const [hotspot] = numbers(params.get('cluster')) ?? [];
  if (hotspot !== undefined) state.hotspot = hotspot;
  const [image] = numbers(params.get('image')) ?? [];
  if (image >= 0) state.image = image;
  const years = numbers(params.get('years'));
  if (years?.length === 2) state.years = years;
  const at = numbers(params.get('at'));
  if (at?.length === 3 && at[2] > 0) state.at = { x: at[0], y: at[1], zoom: at[2] };
  for (const [key, value] of params) {
    if (key.startsWith('is.')) (state.categories[key.slice(3)] ??= new Set()).add(value);
    const range = key.startsWith('in.') && numbers(value);
    if (range?.length === 2) state.ranges[key.slice(3)] = range;
  }
  return state;
}

export function writeHash({ view, hotspot, categories, ranges, hideNoise, years, image, at }) {
  const params = new URLSearchParams();
  if (view !== 'tsne') params.set('view', view);
  if (hotspot !== null) params.set('cluster', hotspot);
  if (hideNoise) params.set('unclustered', 'hidden');
  for (const [column, values] of Object.entries(categories)) for (const value of values) params.append(`is.${column}`, value);
  for (const [column, range] of Object.entries(ranges)) params.set(`in.${column}`, range.join(','));
  if (years) params.set('years', years.join(','));
  if (image !== undefined) params.set('image', image);
  if (at) params.set('at', [at.x.toFixed(0), at.y.toFixed(0), at.zoom.toPrecision(4)].join(','));
  const { pathname, search } = window.location;
  const hash = params.toString();
  window.history.replaceState(null, '', pathname + search + (hash ? `#${hash}` : ''));
}

// Pasting a different link into the same tab only changes the hash.
window.addEventListener('hashchange', () => window.location.reload());
