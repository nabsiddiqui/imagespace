#!/usr/bin/env python3
"""
ImageSpace — Fast Pipeline for Exploratory Visualization of Image Collections

Transforms a folder of images into a self-contained, uploadable static site:
  - Viewer app shell (index.html + assets/ + favicon.svg) for the ImageSpace viewer
  - Atlas WebP textures (sprite sheets of thumbnails) under data/
  - Binary layout data (UMAP coordinates, atlas positions, cluster IDs) under data/
  - Manifest JSON (metadata for the viewer) under data/
  - Metadata CSV (merged with external metadata if provided) under data/

The output directory is directly uploadable to any static host (GitHub Pages,
Netlify, Cloudflare Pages, or even a local `python3 -m http.server`). No Vite
build or backend is required to view the result.

The viewer first shows every image from one small overview.webp, then fetches
64px preview atlases and 128px HD atlases only for the region being looked at.
Atlases are packed in map order, so neighbors on the map share a file. Pass
--no-hd to skip the 64px previews.

Usage:
    imagespace -i /path/to/images -o ./output
    imagespace -i /path/to/images -o ./output --metadata existing.csv
    imagespace -i /path/to/images -o ./output --metadata existing.csv --label-column style
    imagespace -i /path/to/images -o ./output --seed 42   # reproducible layout
    imagespace /path/to/images -o ./output            # positional input also works
    imagespace -i /path/to/images -o ./output --no-hd # single-resolution only

Install as a command (from this repo):
    pip install .

Each image is decoded once, on all CPU cores, and that single pass feeds the
atlases, CLIP, colors, and image features. One exact nearest-neighbor search is
shared by both UMAP fits and the viewer's similar images.

Dependencies:
    Required: pillow, numpy, scikit-learn, umap-learn, hdbscan
    Optional: onnxruntime (for CLIP embeddings via ONNX — highly recommended)
              torch, transformers (alternative CLIP backend — slower)
              huggingface_hub (for downloading ONNX model)
"""

import argparse
import colorsys
import csv
import json
import hashlib
import os
import shutil
import sys
import time
import tempfile
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from multiprocessing import cpu_count

import numpy as np
from PIL import Image, ImageOps

# ── Configuration ─────────────────────────────────────────────
THUMB_SIZE = 64  # Thumbnail size in pixels (square)
ATLAS_SIZE = 2048  # Atlas side in pixels (16x16 grid of 128px thumbnails)
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"}
CLIP_IMAGE_SIZE = 224  # CLIP input resolution
CLIP_DIM = 512  # CLIP ViT-B/32 embedding dimension
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
BATCH_SIZE = 32  # Embedding batch size
FEATURE_SIZE = 32  # Whole-image thumbnail used for colors and image features
PREVIEW_SIZE = 64  # Thumbnail size in the preview atlases
OVERVIEW_TILES = (64, 32, 16, 8)  # Overview thumbnail sizes, largest that fits wins
OVERVIEW_MAX = 4096  # Largest overview.webp side (safe texture size on phones)
MPS_MIN_IMAGES = 2000  # Below this, loading PyTorch costs more than the GPU saves
# UMAP for the 2-D layout (visualization defaults from umap-learn).
UMAP_LAYOUT_NEIGHBORS = 15
UMAP_LAYOUT_MIN_DIST = 0.1
# UMAP for the clustering space (clustering guidance from the umap-learn docs:
# larger n_neighbors, min_dist 0, a few dimensions rather than 2).
UMAP_CLUSTER_NEIGHBORS = 30
UMAP_CLUSTER_MIN_DIST = 0.0
UMAP_CLUSTER_DIMS = 10
UMAP_METRIC = "cosine"  # CLIP embeddings are compared by cosine similarity
SOFTWARE_VERSION = "1.5.0"
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_LABEL_MIXED_THRESHOLD = 0.5
LABEL_TOP_VALUES = 5
ONNX_CLIP_REPO = "Xenova/clip-vit-base-patch32"


# ── Stage 1: Image Discovery ─────────────────────────────────
def discover_images(input_dir):
    """Recursively find all supported image files, skipping hidden/system dirs."""
    images = []
    input_path = Path(input_dir).resolve()
    for root, dirs, files in os.walk(input_path):
        dirs[:] = [
            d
            for d in dirs
            if not d.startswith(".")
            and d not in ("__pycache__", "node_modules", ".git")
        ]
        for f in sorted(files):
            if f.startswith("."):
                continue
            ext = Path(f).suffix.lower()
            if ext in SUPPORTED_FORMATS:
                images.append(Path(root) / f)
    return images


def corpus_fingerprint(images, input_dir):
    """Hash stable corpus identity fields to prevent stale embedding-cache reuse."""
    root = Path(input_dir).resolve()
    digest = hashlib.sha256()
    for image in images:
        path = Path(image)
        stat = path.stat()
        try:
            relative = path.resolve().relative_to(root)
        except ValueError:
            relative = path.name
        digest.update(str(relative).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


# ── Stage 2: Single Decode Pass ──────────────────────────────
def _open_rgb(path):
    """Decode an image upright as RGB. Returns (image, EXIF year or None)."""
    with Image.open(path) as source:
        exif = source.getexif()
        rotated = exif.get(0x0112, 1) != 1  # Orientation
        img = ImageOps.exif_transpose(source) if rotated else source
        return img.convert("RGB"), _exif_year(exif)


def _center_crop_thumb(img, size):
    """Center-crop to square and resize to `size`×`size`."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side)).resize(
        (size, size), Image.BILINEAR
    )


def _clip_crop(img):
    """CLIP's input for one image: short side to 224px, center crop, normalized."""
    w, h = img.size
    scale = CLIP_IMAGE_SIZE / min(w, h)
    new_w = max(CLIP_IMAGE_SIZE, int(w * scale))
    new_h = max(CLIP_IMAGE_SIZE, int(h * scale))
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = (new_w - CLIP_IMAGE_SIZE) // 2
    top = (new_h - CLIP_IMAGE_SIZE) // 2
    crop = img.crop((left, top, left + CLIP_IMAGE_SIZE, top + CLIP_IMAGE_SIZE))
    pixels = (np.asarray(crop, dtype=np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
    return pixels.transpose(2, 0, 1)


def prepare_images(images, thumb_size=THUMB_SIZE, embed=None, scratch_dir=None):
    """Decode every image once, in parallel, and derive all pixel-based inputs.

    `embed` maps a batch from _clip_crop (B, 3, 224, 224) to embeddings; it runs on
    the calling thread while worker threads decode ahead of it (Pillow releases the
    GIL). Returns (thumbs, small, exif_years, embeddings or None). Unreadable
    images become gray thumbnails with zeroed features.
    """
    n = len(images)
    # Thumbnails live in an unnamed temporary file, so a large collection does
    # not have to fit in memory.
    with tempfile.TemporaryFile(dir=scratch_dir) as scratch:
        thumbs = np.memmap(
            scratch, dtype=np.uint8, mode="w+", shape=(n, thumb_size, thumb_size, 3)
        )
    small = np.zeros((n, FEATURE_SIZE, FEATURE_SIZE, 3), dtype=np.uint8)
    exif_years = [None] * n
    unreadable = []

    def prepare(i):
        try:
            img, exif_years[i] = _open_rgb(images[i])
            thumbs[i] = np.asarray(_center_crop_thumb(img, thumb_size))
            small[i] = np.asarray(
                img.resize((FEATURE_SIZE, FEATURE_SIZE), Image.BILINEAR)
            )
            return _clip_crop(img) if embed else None
        except Exception:
            unreadable.append(i)
            thumbs[i] = 128
            small[i] = 0
            gray = Image.new("RGB", (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE), (128, 128, 128))
            return _clip_crop(gray) if embed else None

    workers = cpu_count()
    embeddings = []
    pending = deque()
    submitted = 0
    start = last_print = time.time()
    with ThreadPoolExecutor(workers) as pool:
        for batch_start in range(0, n, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, n)
            # Stay a few batches ahead of the model without queueing everything.
            while submitted < min(n, batch_end + 4 * BATCH_SIZE):
                pending.append(pool.submit(prepare, submitted))
                submitted += 1
            crops = [pending.popleft().result() for _ in range(batch_start, batch_end)]
            if embed:
                embeddings.append(_l2_normalize(embed(np.stack(crops))))
            if time.time() - last_print > 1 or batch_end == n:
                last_print = time.time()
                _print_rate("Reading" + (" + embedding" if embed else ""), batch_end, n, start)
    print(f"\n  Read {n} images: {time.time() - start:.1f}s")
    if unreadable:
        names = ", ".join(images[i].name for i in sorted(unreadable)[:5])
        print(f"  WARNING: {len(unreadable)} images could not be read and appear gray: {names}")
    return thumbs, small, exif_years, np.concatenate(embeddings) if embed else None


# ── Stage 2b: Atlas Packing ──────────────────────────────────
def hilbert_order(coords, bits=10):
    """Order 2-D points along a Hilbert curve, so nearby points end up adjacent."""
    coords = np.asarray(coords, dtype=np.float64)
    spans = np.ptp(coords, axis=0)
    spans[spans == 0] = 1
    side = 1 << bits
    grid = ((coords - coords.min(axis=0)) / spans * (side - 1)).astype(np.int64)
    x, y = grid[:, 0], grid[:, 1]
    index = np.zeros(len(coords), dtype=np.int64)
    s = side >> 1
    while s:
        rx = (x & s) > 0
        ry = (y & s) > 0
        index += s * s * ((3 * rx) ^ ry)
        flip = ~ry & rx
        x, y = np.where(flip, side - 1 - x, x), np.where(flip, side - 1 - y, y)
        x, y = np.where(ry, x, y), np.where(ry, y, x)
        s >>= 1
    return np.argsort(index, kind="stable")


def write_atlases(
    thumbs, order, output_dir, cell, images_per_atlas,
    atlas_size=ATLAS_SIZE, quality=60, suffix="",
):
    """Pack thumbnails into WebP atlases in the given order.

    Files are cropped to the rows and columns in use. Returns an (n, 3) array of
    (atlas, u, v) per image, and the number of atlases.
    """
    n = len(order)
    per_row = atlas_size // cell
    placement = np.empty((n, 3), dtype=np.int64)
    rank = np.arange(n)
    slot = rank % images_per_atlas
    placement[order] = np.column_stack(
        [rank // images_per_atlas, slot % per_row * cell, slot // per_row * cell]
    )
    atlas_count = -(-n // images_per_atlas)

    def write(atlas_idx):
        members = order[atlas_idx * images_per_atlas:(atlas_idx + 1) * images_per_atlas]
        width = min(len(members), per_row) * cell
        height = -(-len(members) // per_row) * cell
        sheet = np.full((height, width, 3), 255, dtype=np.uint8)
        for i in members:
            _, u, v = placement[i]
            sheet[v:v + cell, u:u + cell] = _shrink(thumbs[i], cell)
        path = os.path.join(output_dir, f"atlas_{atlas_idx}{suffix}.webp")
        Image.fromarray(sheet).save(path, "WEBP", quality=quality, method=2)

    start = time.time()
    with ThreadPoolExecutor(min(cpu_count(), 8)) as pool:
        list(pool.map(write, range(atlas_count)))
    print(f"  {atlas_count} atlases at {cell}px: {time.time() - start:.1f}s")
    return placement, atlas_count


def _shrink(thumb, size):
    """Reduce a square thumbnail to `size` pixels with area averaging."""
    if thumb.shape[0] == size:
        return thumb
    return np.asarray(Image.fromarray(np.asarray(thumb)).resize((size, size), Image.BOX))


def write_overview(thumbs, output_dir, quality=50):
    """Write overview.webp: one small sheet holding every image, in id order.

    The viewer draws the whole collection from this single file and fetches
    atlases only when zoomed in. Returns its manifest entry, or None when the
    collection is too large for one sheet.
    """
    n = len(thumbs)
    columns = int(np.ceil(np.sqrt(n)))
    tile = next(
        (t for t in OVERVIEW_TILES if t <= thumbs.shape[1] and t * columns <= OVERVIEW_MAX),
        None,
    )
    path = os.path.join(output_dir, "overview.webp")
    if tile is None:
        if os.path.exists(path):
            os.remove(path)
        return None
    sheet = np.full((-(-n // columns) * tile, columns * tile, 3), 255, dtype=np.uint8)
    for i in range(n):
        v, u = i // columns * tile, i % columns * tile
        sheet[v:v + tile, u:u + tile] = _shrink(thumbs[i], tile)
    Image.fromarray(sheet).save(path, "WEBP", quality=quality, method=4)
    print(f"  overview.webp: {n} images at {tile}px ({os.path.getsize(path) / 1024:.0f} KB)")
    return {"tile": tile, "columns": columns}


# ── Stage 3: Embedding Extraction ────────────────────────────
def _load_rgb_batch(paths):
    """Open a batch of images as RGB, substituting a gray placeholder on failure."""
    def load(path):
        try:
            return _open_rgb(path)[0]
        except Exception:
            return Image.new("RGB", (CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE), (128, 128, 128))

    with ThreadPoolExecutor(cpu_count()) as pool:
        return list(pool.map(load, paths))


def _l2_normalize(vectors):
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms[norms == 0] = 1
    return (vectors / norms).astype(np.float32)


def _print_rate(label, done, total, start):
    """Print an in-place progress line with throughput and ETA (stdout only)."""
    elapsed = time.time() - start
    rate = done / elapsed if elapsed > 0 else 0
    eta = (total - done) / rate if rate > 0 else 0
    print(f"  {label} {done}/{total} ({rate:.1f} img/s, ETA {eta:.0f}s)", end="\r")


def load_clip(n_images):
    """Load the default CLIP model on the fastest available backend.

    Returns ``(embed, backend)``, where `embed` maps a batch of normalized 224px
    crops to embeddings. All backends share weights and preprocessing.
    """
    loaders = [_load_clip_onnx, _load_clip_torch]
    if n_images >= MPS_MIN_IMAGES and _has_apple_gpu():
        loaders.reverse()
    error = None
    for loader in loaders:
        try:
            return loader()
        except Exception as e:
            error = e
            print(f"  {loader.__name__[len('_load_clip_'):]} CLIP unavailable: {e}")
    raise RuntimeError(
        f"CLIP embedding extraction failed for {DEFAULT_CLIP_MODEL}. Install "
        "onnxruntime, or torch and transformers."
    ) from error


def _has_apple_gpu():
    if sys.platform != "darwin":
        return False
    try:
        import torch
        import transformers  # noqa: F401

        return torch.backends.mps.is_available()
    except Exception:
        return False


def extract_embeddings(images, model_id):
    """Embed images with a custom Hugging Face CLIP model, using its own processor.

    Returns ``(embeddings, backend)``.
    """
    try:
        return _extract_clip_torch(images, model_id), "transformers"
    except Exception as e:
        raise RuntimeError(
            f"CLIP embedding extraction failed for {model_id}. Install "
            "torch and transformers."
        ) from e


def _get_onnx_model_path():
    """Download or locate the default CLIP ONNX vision model."""
    cache_dir = Path.home() / ".cache" / "imagespace"
    model_path = cache_dir / "clip-vit-b32-visual.onnx"
    if model_path.exists():
        return str(model_path)

    try:
        from huggingface_hub import hf_hub_download

        print("  Downloading CLIP ONNX vision model (first time only)...")
        downloaded = hf_hub_download(
            repo_id=ONNX_CLIP_REPO,
            filename="onnx/vision_model.onnx",
            cache_dir=str(cache_dir),
        )
        return downloaded
    except Exception as e:
        print(f"  Could not download ONNX model: {e}")
        return None


def _load_clip_onnx():
    """Default CLIP model via ONNX Runtime, on CUDA when available, else the CPU.

    CoreML is not used: measured on an M4 it was no faster than the CPU.
    """
    import onnxruntime as ort

    model_path = _get_onnx_model_path()
    if model_path is None:
        raise RuntimeError("ONNX model not available")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = min(cpu_count(), 8)
    # Idle model threads would otherwise busy-wait on the cores decoding images.
    sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess_opts.enable_cpu_mem_arena = True
    sess_opts.enable_mem_pattern = True
    sess_opts.enable_mem_reuse = True
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(
        model_path, sess_options=sess_opts, providers=providers
    )
    active = session.get_providers()[0].removesuffix("ExecutionProvider")
    print(f"  CLIP: ONNX Runtime on {active}")
    input_name = session.get_inputs()[0].name

    def embed(crops):
        return session.run(None, {input_name: crops})[0]

    return embed, "onnxruntime"


def _load_clip_torch():
    """Default CLIP model via PyTorch, on CUDA or the Apple GPU when available."""
    import torch
    from transformers import CLIPVisionModelWithProjection

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float32
    elif torch.backends.mps.is_available():
        # Half precision is a third faster and matches full precision to 1e-5.
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    model = CLIPVisionModelWithProjection.from_pretrained(DEFAULT_CLIP_MODEL)
    model = model.to(device, dtype).eval()
    print(f"  CLIP: PyTorch on {device}")

    def embed(crops):
        pixels = torch.from_numpy(crops).to(device, dtype)
        with torch.no_grad():
            return model(pixel_values=pixels).image_embeds.float().cpu().numpy()

    return embed, f"transformers-{device}"


def _extract_clip_torch(images, model_id):
    """CLIP embeddings via transformers + PyTorch. Auto-detects GPU."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    print(f"  Loading {model_id} (PyTorch)...")
    model = CLIPModel.from_pretrained(model_id)
    processor = CLIPProcessor.from_pretrained(model_id)

    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
        print("  Using CUDA GPU")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        print("  Using Apple Silicon GPU (MPS)")
    else:
        print("  Using CPU")

    model = model.to(device).eval()
    projection_dim = int(getattr(model.config, "projection_dim", CLIP_DIM))
    embeddings = np.zeros((len(images), projection_dim), dtype=np.float32)
    start = time.time()

    for batch_start in range(0, len(images), BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, len(images))
        batch_images = _load_rgb_batch(images[batch_start:batch_end])

        inputs = processor(images=batch_images, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
            if hasattr(outputs, "pooler_output"):
                outputs = outputs.pooler_output
            elif hasattr(outputs, "last_hidden_state"):
                outputs = outputs.last_hidden_state[:, 0]
            outputs = outputs / outputs.norm(dim=-1, keepdim=True)
            embeddings[batch_start:batch_end] = outputs.cpu().numpy()

        _print_rate("Embedding", batch_end, len(images), start)

    print(f"\n  CLIP PyTorch embeddings: {time.time() - start:.1f}s")
    return embeddings


# ── Stage 4: Dimensionality Reduction + Clustering ───────────
def auto_min_cluster_size(n_images):
    """Default HDBSCAN min_cluster_size: about 1% of the collection, rounded
    to the nearest 10, never below 10 (49,585 images -> 500)."""
    return max(10, int(round(n_images / 100, -1)))


def _run_umap(embeddings, n_components, n_neighbors, min_dist, seed, label, knn):
    """Fit UMAP on the CLIP embeddings with cosine distance.

    `knn` is the shared exact neighbor search from exact_knn(). A fixed seed
    makes umap-learn deterministic (and single-threaded).
    """
    import umap

    # Below 4,096 images UMAP runs its own exact search; leaving it alone keeps
    # seeded maps of small collections identical to earlier versions.
    shared = {}
    if len(embeddings) >= 4096:
        indices, distances = knn
        shared["precomputed_knn"] = (
            indices[:, :n_neighbors].astype(np.int32), distances[:, :n_neighbors], None
        )
    print(
        f"\n  UMAP ({label}): {embeddings.shape[1]}-d → {n_components}-d "
        f"(n_neighbors={n_neighbors}, min_dist={min_dist}, metric={UMAP_METRIC})..."
    )
    start = time.time()
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=UMAP_METRIC,
        init="spectral",
        random_state=seed,
        **shared,
    )
    with warnings.catch_warnings():
        # UMAP warns about features not used here (transform, parallel seeded runs).
        warnings.simplefilter("ignore", UserWarning)
        coords = np.asarray(reducer.fit_transform(embeddings), dtype=np.float64)
    print(f"  UMAP ({label}): {time.time() - start:.1f}s")
    return coords


def reduce_dimensions(
    embeddings,
    min_cluster_size=50,
    layout_neighbors=UMAP_LAYOUT_NEIGHBORS,
    thumb_size=THUMB_SIZE,
    seed=None,
    cluster_dims=UMAP_CLUSTER_DIMS,
    hdbscan_min_samples=5,
    hdbscan_selection_method="leaf",
    layout_min_dist=UMAP_LAYOUT_MIN_DIST,
    cluster_neighbors=UMAP_CLUSTER_NEIGHBORS,
    knn=None,
):
    """Run UMAP (layout + clustering space) and HDBSCAN, preserving raw noise labels.

    Two UMAP fits run on the raw CLIP embeddings with cosine distance: a 2-D
    fit for the viewer layout and a low-dimensional fit used only as the
    space HDBSCAN clusters in. Both read the same exact neighbor search, which
    is computed here unless exact_knn() output is passed as `knn`.
    """
    n = len(embeddings)
    if n < 5:
        raise ValueError("UMAP requires at least five images")

    # n_neighbors must be smaller than the number of images; n_components
    # must leave room for UMAP's spectral initialization.
    eff_layout_neighbors = max(2, min(layout_neighbors, n - 1))
    eff_cluster_neighbors = max(2, min(cluster_neighbors, n - 1))
    eff_cluster_dims = max(1, min(cluster_dims, n - 2))

    needed = max(eff_layout_neighbors, eff_cluster_neighbors)
    if knn is None or knn[0].shape[1] < needed:
        knn = exact_knn(embeddings, needed - 1)
    layout = _run_umap(
        embeddings, 2, eff_layout_neighbors, layout_min_dist, seed, "layout", knn
    )
    cluster_space = _run_umap(
        embeddings, eff_cluster_dims, eff_cluster_neighbors,
        UMAP_CLUSTER_MIN_DIST, seed, "clustering space", knn,
    )
    tsne_coords = layout  # binary format keeps its historical field name

    # Scale to viewer range — ensure enough room for non-overlapping thumbnails
    n = len(tsne_coords)
    cell_size = thumb_size * 1.15  # slight gap between thumbnails
    target_side = int(np.ceil(np.sqrt(n * 1.8))) * cell_size  # 1.8x overallocation

    def scale_coords(coords, target_range):
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        ranges = maxs - mins
        ranges[ranges == 0] = 1
        return (coords - mins) / ranges * target_range - target_range / 2

    tsne_coords = scale_coords(tsne_coords, target_side)

    # Preserve raw UMAP coords (with natural overlap) for the viewer's UMAP mode
    raw_tsne_coords = tsne_coords.copy()

    # Remove overlaps by snapping to nearest unoccupied grid cell
    print(
        f"  Removing overlaps (cell={cell_size:.0f}px, grid≈{int(target_side / cell_size)}²)..."
    )
    start = time.time()
    occupied = set()
    result = np.zeros_like(tsne_coords)
    # Process from center outward to preserve cluster cores
    centroid = tsne_coords.mean(axis=0)
    dists = np.linalg.norm(tsne_coords - centroid, axis=1)
    order = np.argsort(dists)
    for idx in order:
        gx = round(tsne_coords[idx, 0] / cell_size)
        gy = round(tsne_coords[idx, 1] / cell_size)
        if (gx, gy) not in occupied:
            occupied.add((gx, gy))
            result[idx] = [gx * cell_size, gy * cell_size]
            continue
        # Spiral search for nearest free cell
        placed = False
        for r in range(1, 2000):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    if (gx + dx, gy + dy) not in occupied:
                        occupied.add((gx + dx, gy + dy))
                        result[idx] = [(gx + dx) * cell_size, (gy + dy) * cell_size]
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    if (gx + dx, gy + dy) not in occupied:
                        occupied.add((gx + dx, gy + dy))
                        result[idx] = [(gx + dx) * cell_size, (gy + dy) * cell_size]
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break
    tsne_coords = result
    print(f"  Overlap removal: {time.time() - start:.1f}s")

    # Clustering: HDBSCAN on the low-dimensional UMAP clustering space, which
    # makes density structure visible without clustering the 2-D layout itself.
    import hdbscan as hdb

    print(
        f"\n  Running HDBSCAN on {eff_cluster_dims}-d UMAP space "
        f"(min_cluster_size={min_cluster_size})..."
    )
    start = time.time()
    clusterer = hdb.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=hdbscan_min_samples,
        metric="euclidean",
        cluster_selection_method=hdbscan_selection_method,
        core_dist_n_jobs=-1,
    )
    cluster_ids = clusterer.fit_predict(cluster_space)
    cluster_probs = clusterer.probabilities_.copy()
    noise_mask = cluster_ids == -1
    n_clusters = len(set(cluster_ids)) - (1 if -1 in cluster_ids else 0)
    n_noise = int(noise_mask.sum())

    # Preserve HDBSCAN's raw -1 noise label. Noise remains unassigned rather
    # than being forced into a nearby cluster after clustering.
    cluster_probs[noise_mask] = 0.0
    print(
        f"  HDBSCAN: {n_clusters} clusters, {n_noise} noise preserved ({time.time() - start:.1f}s)"
    )

    return (
        tsne_coords.astype(np.float32),
        raw_tsne_coords.astype(np.float32),
        cluster_ids.astype(np.int32),
        cluster_space,
        cluster_probs,
        {
            "layout": {
                "method": "umap",
                "implementation": "umap-learn",
                "input": "clip-embedding",
                "dimensions": 2,
                "nNeighbors": eff_layout_neighbors,
                "requestedNNeighbors": layout_neighbors,
                "minDist": layout_min_dist,
                "metric": UMAP_METRIC,
                "initialization": "spectral",
                "seed": seed,
            },
            "clusterSpace": {
                "method": "umap",
                "implementation": "umap-learn",
                "input": "clip-embedding",
                "dimensions": eff_cluster_dims,
                "requestedDimensions": cluster_dims,
                "nNeighbors": eff_cluster_neighbors,
                "requestedNNeighbors": cluster_neighbors,
                "minDist": UMAP_CLUSTER_MIN_DIST,
                "metric": UMAP_METRIC,
                "initialization": "spectral",
                "seed": seed,
            },
            "hdbscan": {
                "minClusterSize": min_cluster_size,
                "minSamples": hdbscan_min_samples,
                "selectionMethod": hdbscan_selection_method,
                "metric": "euclidean",
                "noisePolicy": "preserve-unassigned",
                "noiseLabel": -1,
                "noiseCount": n_noise,
            },
        },
    )


# ── Stage 4b: k-Nearest Neighbors ────────────────────────────
def exact_knn(embeddings, k):
    """Find every image's k nearest neighbors by exact cosine distance.

    Returns (indices, distances) of shape (n, k + 1). Column 0 is always the
    image itself at distance 0, even when it has exact duplicates.
    """
    n = len(embeddings)
    k = min(k, n - 1)
    print(f"\n  Finding {k} nearest neighbors of {n} images (exact cosine)...")
    start = time.time()
    unit = _l2_normalize(np.asarray(embeddings, dtype=np.float32))
    indices = np.empty((n, k + 1), dtype=np.uint32)
    distances = np.empty((n, k + 1), dtype=np.float32)

    def top_k(similarity, first):
        rows = np.arange(len(similarity))
        similarity[rows, first + rows] = np.inf  # the image itself always sorts first
        nearest = np.argpartition(similarity, n - k - 1, axis=1)[:, n - k - 1:]
        values = np.take_along_axis(similarity, nearest, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        block = slice(first, first + len(similarity))
        indices[block] = np.take_along_axis(nearest, order, axis=1)
        distances[block] = np.maximum(
            0, 1 - np.take_along_axis(values, order, axis=1)
        )

    # The matrix product is multithreaded; the top-k selection is spread over
    # threads in small blocks. A chunk holds about 200 MB of similarities.
    chunk = max(64, min(1024, 50_000_000 // n))
    block = 64
    with ThreadPoolExecutor(cpu_count()) as pool:
        for first in range(0, n, chunk):
            similarity = unit[first:first + chunk] @ unit.T
            jobs = [
                pool.submit(top_k, similarity[row:row + block], first + row)
                for row in range(0, len(similarity), block)
            ]
            for job in jobs:
                job.result()
    print(f"  k-NN: {time.time() - start:.1f}s")
    return indices, distances


def compute_knn(embeddings, k=10):
    """Nearest neighbors without the image itself: (indices, distances), each (n, k)."""
    indices, distances = exact_knn(embeddings, k)
    return indices[:, 1:], distances[:, 1:]


def write_neighbors_bin(output_dir, knn_indices, knn_distances):
    """Write neighbors.bin: for each image, k neighbor indices (uint32) + k distances (float32).
    Header: uint32 count, uint32 k. Then count * k * (uint32 + float32) = count * k * 8 bytes."""
    n, k = knn_indices.shape
    # Structured array: each record is (uint32 idx, float32 dist). Layout matches the
    # original per-pair struct.pack("<If") byte-for-byte.
    dt = np.dtype([("idx", "<u4"), ("dist", "<f4")])
    paired = np.empty((n, k), dtype=dt)
    paired["idx"] = knn_indices.astype(np.uint32)
    paired["dist"] = knn_distances.astype(np.float32)
    path = os.path.join(output_dir, "neighbors.bin")
    with open(path, "wb") as f:
        f.write(np.array([n, k], dtype="<u4").tobytes())
        f.write(paired.tobytes())
    print(f"  neighbors.bin: {n} × {k} ({os.path.getsize(path) / 1024 / 1024:.1f} MB)")


# ── Stage 4c: Metadata Cluster Labels ────────────────────────
def generate_cluster_labels(
    cluster_ids,
    values,
    column,
    mixed_threshold=DEFAULT_LABEL_MIXED_THRESHOLD,
    top_n=LABEL_TOP_VALUES,
):
    """Describe each cluster by its most common values in one metadata column.

    `values` holds one metadata value per image (aligned with `cluster_ids`;
    empty strings or None mean missing). For every non-noise cluster the
    `top_n` most common values are stored with two shares: the share of the
    cluster that has the value, and the share of all images with that value
    (across the whole collection, including unassigned images) that fall in
    the cluster. Everything else is grouped as "Other". The summary string
    lists the values with their share of the cluster (e.g. "Baroque 52%,
    Realism 19%, Rococo 17%, Other 12%"). The cluster is flagged as mixed when
    its top value covers less than `mixed_threshold` of it. No model is
    involved: the description comes only from the collection's own metadata.
    """
    from collections import Counter

    cluster_ids = np.asarray(cluster_ids)
    values = ["" if v is None else str(v).strip() for v in values]
    if len(values) != len(cluster_ids):
        raise ValueError("Metadata values must align with cluster ids")
    totals = Counter(v for v in values if v)
    if not totals:
        print(f"  WARNING: column '{column}' has no values; clusters stay numbered")
        return {}

    labels = {}
    for cid in sorted(set(int(c) for c in cluster_ids)):
        if cid < 0:
            continue
        members = np.flatnonzero(cluster_ids == cid)
        size = int(len(members))
        counts = Counter(values[i] for i in members if values[i])
        if not counts:
            continue
        top = [
            {
                "value": value,
                "count": int(count),
                "clusterShare": count / size,
                "categoryShare": count / totals[value],
            }
            for value, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        ]
        top_share = top[0]["clusterShare"]
        other_share = max(0.0, 1.0 - sum(item["clusterShare"] for item in top))
        parts = [f"{item['value']} {_format_share(item['clusterShare'])}" for item in top]
        if other_share > 0:
            parts.append(f"Other {_format_share(other_share)}")
        labels[cid] = {
            "label": ", ".join(parts),
            "column": column,
            "size": size,
            "top": top,
            "otherShare": other_share,
            "mixed": top_share < mixed_threshold,
            "mixedThreshold": mixed_threshold,
        }
        marker = " (mixed)" if labels[cid]["mixed"] else ""
        print(f"    Cluster {cid}: {labels[cid]['label']}{marker}")

    print(f"  Cluster labels: {len(labels)} clusters labeled from '{column}'")
    return labels


def _format_share(share):
    """Format a 0-1 share as a whole percentage, showing '<1%' for small shares."""
    return "<1%" if 0 < share < 0.005 else f"{share:.0%}"


def label_values_for_images(images, column, external_metadata=None, metadata_csv=None):
    """Return one value of `column` per image from external or existing metadata."""
    if external_metadata:
        if not any(column in row for row in external_metadata.values()):
            raise ValueError(f"--label-column '{column}' is not a column in --metadata")
        return [external_metadata.get(p.name, {}).get(column, "") for p in images]
    if metadata_csv and os.path.exists(metadata_csv):
        with open(metadata_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows and column not in rows[0]:
            raise ValueError(f"--label-column '{column}' is not a column in {metadata_csv}")
        by_name = {row.get("filename", ""): row.get(column, "") for row in rows}
        return [by_name.get(p.name, "") for p in images]
    raise ValueError("--label-column needs --metadata (or existing metadata in --relayout)")

def write_cluster_labels(output_dir, labels):
    """Write cluster_labels.json."""
    path = os.path.join(output_dir, "cluster_labels.json")
    with open(path, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"  cluster_labels.json: {len(labels)} labels")


# ── Stage 5: Dominant Color Extraction ────────────────────────
def extract_dominant_colors(small):
    """Mean color (hue, sat, lum) of each whole-image thumbnail in `small`."""
    colors = []
    for r, g, b in small.mean(axis=(1, 2)) / 255.0:
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        colors.append((h, s, l))
    return colors


# ── Stage 5b: Image Features (brightness, complexity, edge density) ──
def compute_image_features(small):
    """Compute brightness, complexity (Shannon entropy), and edge density from the
    whole-image thumbnails `small` (n, s, s, 3).
    Returns dict with 'brightness', 'complexity', 'edge_density' arrays (0-100 scale)."""
    from scipy.ndimage import correlate1d

    n = len(small)
    brightness = np.zeros(n, dtype=np.float32)
    complexity = np.zeros(n, dtype=np.float32)
    edge_density = np.zeros(n, dtype=np.float32)
    bins = 64
    bin_of_gray = np.minimum(np.arange(256) * bins // 255, bins - 1)

    for first in range(0, n, 2048):
        part = slice(first, first + 2048)
        arr = small[part].astype(np.float32) / 255.0
        count = len(arr)

        # Brightness: mean luminance (BT.601 weights)
        lum = arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
        brightness[part] = lum.mean(axis=(1, 2))

        # Complexity: Shannon entropy of the grayscale histogram
        gray = bin_of_gray[(lum * 255).astype(np.uint8)].reshape(count, -1)
        offsets = np.arange(count)[:, None] * bins
        hist = np.bincount((gray + offsets).ravel(), minlength=count * bins)
        share = hist.reshape(count, bins) / gray.shape[1]
        logs = np.log2(share, out=np.zeros_like(share), where=share > 0)
        complexity[part] = -(share * logs).sum(axis=1)

        # Edge density: mean Sobel gradient magnitude within each image
        def sobel(axis, other):
            return correlate1d(correlate1d(lum, [-1, 0, 1], axis=axis), [1, 2, 1], axis=other)

        edge_density[part] = np.hypot(sobel(1, 2), sobel(2, 1)).mean(axis=(1, 2))

    return {
        "brightness": _normalize_0_100(brightness),
        "complexity": _normalize_0_100(complexity),
        "edge_density": _normalize_0_100(edge_density),
    }


def _normalize_0_100(values):
    """Min-max scale an array to the 0-100 range, rounded to one decimal."""
    mn, mx = values.min(), values.max()
    if mx > mn:
        return ((values - mn) / (mx - mn) * 100).round(1)
    return np.zeros_like(values)


def compute_outlier_scores(knn_distances):
    """Compute outlier score from mean k-NN distance, normalized to 0-100."""
    return _normalize_0_100(knn_distances.mean(axis=1))


# ── Stage 6: Extract Timestamps ──────────────────────────────
def extract_timestamps(images, exif_years):
    """Return one year per image (0 when unknown), from the file name or EXIF.

    The file name wins: for a scanned artwork, EXIF holds the year of the scan.
    """
    import re

    # A year must stand alone: "202865" is an ID number, not the year 2028.
    year_pattern = re.compile(r"(?<!\d)(1[4-9]\d{2}|20[0-2]\d)(?!\d)")
    matches = (year_pattern.search(path.stem) for path in images)
    return [
        int(match.group(1)) if match else (exif_year or 0)
        for match, exif_year in zip(matches, exif_years)
    ]


def _exif_year(exif):
    """Year of EXIF DateTimeOriginal, which is stored in the Exif sub-directory."""
    try:
        value = exif.get_ifd(0x8769).get(36867)
        return int(str(value)[:4]) or None if value else None
    except Exception:
        return None


# ── Stage 7: Output Generation ────────────────────────────────
# One data.bin record. "atlas" is (atlas index, u, v); "preview" is (u, v).
BINARY_V2 = np.dtype(
    [("snap", "<f4", 2), ("raw", "<f4", 2), ("atlas", "<u2", 3), ("cluster", "<u2")]
)
BINARY_V3 = np.dtype(BINARY_V2.descr + [("preview", "<u2", 2)])


def write_binary_data(
    output_dir,
    snapped_coords,
    raw_tsne_coords,
    atlas_data,
    cluster_ids,
    preview_atlas_data=None,
):
    """Write binary layout data. v2=24 bytes, v3=28 bytes (with preview UVs)."""
    is_v3 = preview_atlas_data is not None
    records = np.zeros(len(snapped_coords), dtype=BINARY_V3 if is_v3 else BINARY_V2)
    records["snap"] = snapped_coords
    records["raw"] = raw_tsne_coords
    records["atlas"] = atlas_data
    clusters = np.asarray(cluster_ids)
    records["cluster"] = np.where(clusters < 0, 65535, np.minimum(clusters, 65534))
    if is_v3:
        records["preview"] = np.asarray(preview_atlas_data)[:, 1:]

    output_path = os.path.join(output_dir, "data.bin")
    records.tofile(output_path)
    print(f"  Binary data (v{'3' if is_v3 else '2'}): {records.nbytes / 1024:.1f} KB")
    return output_path


def data_build_id(output_dir):
    """Short hash of the data files.

    The viewer adds it to every data URL, so a rebuilt site never mixes new files
    with old ones of the same name from a browser or host cache.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(output_dir).iterdir()):
        if path.is_file() and path.name != "manifest.json" and not path.name.startswith("."):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def write_manifest(
    output_dir,
    count,
    atlas_count,
    thumb_size=THUMB_SIZE,
    atlas_size=ATLAS_SIZE,
    preview_atlas_count=None,
    preview_thumb_size=PREVIEW_SIZE,
    provenance=None,
    overview=None,
):
    """Write manifest.json for the viewer, after every other data file."""
    is_hd = preview_atlas_count is not None
    manifest = {
        "count": count,
        "atlasCount": atlas_count,
        "thumbSize": thumb_size,
        "atlasSize": atlas_size,
        "bytesPerImage": 28 if is_hd else 24,
        "version": 3 if is_hd else 2,
        "atlasFormat": "webp",
        "build": data_build_id(output_dir),
        "provenance": provenance or {},
    }
    if is_hd:
        manifest["hasPreviewAtlases"] = True
        manifest["previewThumbSize"] = preview_thumb_size
        manifest["previewAtlasCount"] = preview_atlas_count
    if overview:
        manifest["overview"] = overview
    output_path = os.path.join(output_dir, "manifest.json")
    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Manifest (v{'3' if is_hd else '2'}): {output_path}")


def write_analysis_config(output_dir, config):
    """Write the complete, machine-readable analysis provenance contract."""
    output_path = os.path.join(output_dir, "analysis_config.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"  analysis_config.json: {output_path}")


def write_metadata_csv(
    output_dir,
    images,
    cluster_ids,
    timestamps,
    colors,
    external_metadata=None,
    image_features=None,
    outlier_scores=None,
    cluster_confidence=None,
):
    """Write metadata.csv with image info, merging with external metadata if provided."""
    output_path = os.path.join(output_dir, "metadata.csv")

    def hue_to_name(h):
        names = [
            (0.0, "red"),
            (0.05, "orange"),
            (0.12, "yellow"),
            (0.2, "yellow-green"),
            (0.33, "green"),
            (0.45, "teal"),
            (0.5, "cyan"),
            (0.58, "blue"),
            (0.7, "indigo"),
            (0.8, "purple"),
            (0.9, "magenta"),
            (1.0, "red"),
        ]
        for threshold, name in names:
            if h <= threshold:
                return name

    extra_cols = []
    if external_metadata:
        for fname, row in external_metadata.items():
            extra_cols = [c for c in row.keys() if c.lower() != "filename"]
            break

    base_cols = ["id", "filename", "cluster", "timestamp", "dominant_color"]
    feature_cols = []
    if image_features:
        feature_cols.extend(["brightness", "complexity", "edge_density"])
    if outlier_scores is not None:
        feature_cols.append("outlier_score")
    if cluster_confidence is not None:
        feature_cols.append("cluster_confidence")
    all_cols = base_cols + feature_cols + extra_cols

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(all_cols)
        matched = 0
        for i, img_path in enumerate(images):
            h, s, l = colors[i] if i < len(colors) else (0, 0, 0)
            color_name = hue_to_name(h) if s > 0.1 else "gray"
            row = [
                i,
                img_path.name,
                int(cluster_ids[i]),
                timestamps[i] if timestamps[i] > 0 else "",
                color_name,
            ]
            # Append computed features
            if image_features:
                row.append(image_features["brightness"][i])
                row.append(image_features["complexity"][i])
                row.append(image_features["edge_density"][i])
            if outlier_scores is not None:
                row.append(outlier_scores[i])
            if cluster_confidence is not None:
                row.append(cluster_confidence[i])
            if external_metadata:
                ext = external_metadata.get(img_path.name, {})
                if ext:
                    matched += 1
                for col in extra_cols:
                    row.append(ext.get(col, ""))
            writer.writerow(row)

    if external_metadata:
        print(f"  Metadata: merged {matched}/{len(images)} rows")
    else:
        print(f"  Metadata: {output_path}")


def refresh_metadata_clusters(metadata_path, cluster_ids, cluster_confidence):
    """Refresh analysis fields during --relayout without discarding metadata."""
    with open(metadata_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    # Remove the deprecated post-clustering nearest assignment from older outputs.
    if "display_cluster" in fieldnames:
        fieldnames.remove("display_cluster")
        for row in rows:
            row.pop("display_cluster", None)

    for name in ("cluster", "cluster_confidence"):
        if name not in fieldnames:
            insert_at = fieldnames.index("cluster") + 1 if "cluster" in fieldnames else len(fieldnames)
            fieldnames.insert(insert_at, name)

    updated = 0
    for position, row in enumerate(rows):
        try:
            image_id = int(row.get("id", position))
        except (TypeError, ValueError):
            image_id = position
        if not 0 <= image_id < len(cluster_ids):
            continue
        row["cluster"] = str(int(cluster_ids[image_id]))
        row["cluster_confidence"] = str(cluster_confidence[image_id])
        updated += 1

    temp_path = f"{metadata_path}.tmp"
    with open(temp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp_path, metadata_path)
    print(f"  Metadata: refreshed cluster fields for {updated}/{len(rows)} rows")


def read_external_metadata(metadata_path):
    """Read external metadata CSV as dict: filename -> {col: val}."""
    lookup = {}
    with open(metadata_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row.get("filename", "")
            if fname:
                lookup[fname] = {k: v for k, v in row.items() if k != "filename"}
    print(f"  Read {len(lookup)} entries from external metadata")
    return lookup


def _find_viewer_shell():
    """Locate the bundled viewer app shell (index.html + assets/ + favicon.svg).

    Resolution order:
      1. <repo>/imagespace_viewer_shell/viewer_shell — when run from a repo
         clone via `python scripts/imagespace.py` (dev workflow). The shell
         lives in the installable data package so pip installs and dev runs
         share one copy.
      2. The installed `imagespace_viewer_shell` package — when installed via
         `pip install .` (the shell ships as package data).
    Returns a Path to the shell directory, or None if not found.
    """
    # 1. Repo layout: scripts/../imagespace_viewer_shell/viewer_shell
    local = Path(__file__).resolve().parent.parent / "imagespace_viewer_shell" / "viewer_shell"
    if (local / "index.html").is_file():
        return local
    # 2. Installed package data.
    try:
        import importlib.resources as ir
        try:
            ref = ir.files("imagespace_viewer_shell")
            root = Path(str(ref)) if hasattr(ref, "__fspath__") else Path(ref.anchor)
        except Exception:
            return None
        cand = root / "viewer_shell"
        if (cand / "index.html").is_file():
            return cand
    except Exception:
        pass
    return None


def read_existing_atlases(data_dir, count):
    """Read the atlas packing of an earlier run, for --relayout.

    Returns (atlas_data, preview_atlas_data or None, overview or None), or None
    when data.bin is missing or belongs to a different number of images.
    """
    bin_path = Path(data_dir) / "data.bin"
    if not bin_path.exists():
        return None
    size = bin_path.stat().st_size
    layout = {BINARY_V2.itemsize: BINARY_V2, BINARY_V3.itemsize: BINARY_V3}.get(size / count)
    if layout is None:
        return None
    records = np.fromfile(bin_path, dtype=layout)
    atlas_data = records["atlas"].astype(np.int64)
    preview = None
    if layout is BINARY_V3:
        preview = np.column_stack([atlas_data[:, 0], records["preview"]])
    manifest_path = Path(data_dir) / "manifest.json"
    overview = None
    if manifest_path.exists():
        overview = json.loads(manifest_path.read_text()).get("overview")
    return atlas_data, preview, overview


# ── Main Pipeline ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="ImageSpace — Transform images into an interactive visualization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_pos",
        nargs="?",
        help="Directory containing images (positional shortcut; see also -i/--input)",
    )
    parser.add_argument(
        "-i", "--input", dest="input",
        help="Directory containing images",
    )
    parser.add_argument("--output", "-o", required=True, help="Output directory")
    parser.add_argument(
        "--min-cluster-size", type=int, default=None,
        help="HDBSCAN min_cluster_size (default: about 1%% of the collection, "
             "rounded to the nearest 10, minimum 10)",
    )
    parser.add_argument(
        "--hdbscan-min-samples", type=int, default=5,
        help="HDBSCAN min_samples (default: 5)",
    )
    parser.add_argument(
        "--hdbscan-selection-method", choices=("leaf", "eom"), default="leaf",
        help="HDBSCAN cluster selection method (default: leaf)",
    )
    parser.add_argument(
        "--umap-neighbors", type=int, default=UMAP_LAYOUT_NEIGHBORS,
        help=f"UMAP n_neighbors for the 2-D layout (default: {UMAP_LAYOUT_NEIGHBORS})",
    )
    parser.add_argument(
        "--umap-min-dist", type=float, default=UMAP_LAYOUT_MIN_DIST,
        help=f"UMAP min_dist for the 2-D layout (default: {UMAP_LAYOUT_MIN_DIST})",
    )
    parser.add_argument(
        "--cluster-neighbors", type=int, default=UMAP_CLUSTER_NEIGHBORS,
        help=f"UMAP n_neighbors for the clustering space (default: {UMAP_CLUSTER_NEIGHBORS})",
    )
    parser.add_argument(
        "--cluster-dims", type=int, default=UMAP_CLUSTER_DIMS,
        help=f"UMAP dimensions of the space HDBSCAN clusters in (default: {UMAP_CLUSTER_DIMS})",
    )
    parser.add_argument(
        "--clip-model", default=DEFAULT_CLIP_MODEL,
        help=f"Hugging Face CLIP model id (default: {DEFAULT_CLIP_MODEL})",
    )
    parser.add_argument(
        "--label-column",
        help="Metadata column used to name clusters (e.g. style). Each cluster is "
             "named after its most common value; without it, clusters stay numbered",
    )
    parser.add_argument(
        "--label-mixed-threshold", type=float,
        default=DEFAULT_LABEL_MIXED_THRESHOLD,
        help="Flag a cluster as mixed when its most common value covers less than "
             "this share of the cluster (default: 0.5)",
    )
    parser.add_argument(
        "--thumb-size", type=int, default=128, help="Thumbnail size in pixels (128)"
    )
    parser.add_argument(
        "--atlas-size",
        type=int,
        default=ATLAS_SIZE,
        help=f"Atlas side in pixels (default {ATLAS_SIZE})",
    )
    parser.add_argument(
        "--quality", type=int, default=60, help="WebP quality 1-100 (default 60)"
    )
    parser.add_argument("--metadata", help="External metadata CSV to merge")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for UMAP reproducibility. Default: none "
             "(fully random each run). Pass a fixed seed (e.g. --seed 42) to "
             "make the layout reproducible.",
    )
    parser.add_argument(
        "--cache-dir",
        help="Directory to cache embeddings (skip re-extraction if cached)",
    )
    parser.add_argument(
        "--relayout",
        action="store_true",
        help="Skip atlas generation, only re-run UMAP/HDBSCAN (reuses --cache-dir embeddings if given)",
    )
    parser.add_argument(
        "--hd",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write 64px preview atlases alongside 128px ones, so zooming in downloads "
             "less. ON by default; pass --no-hd for one resolution at --thumb-size.",
    )
    parser.add_argument(
        "--preview-quality",
        type=int,
        default=40,
        help="WebP quality for preview atlases (default 40)",
    )
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Emit only the data/ folder (skip the viewer app shell). "
             "Useful for relayout/seed-sweep workflows. Default emits a full site.",
    )
    args = parser.parse_args()
    if args.umap_neighbors < 2 or args.cluster_neighbors < 2:
        parser.error("--umap-neighbors and --cluster-neighbors must be at least 2")
    if not 0 <= args.umap_min_dist <= 1:
        parser.error("--umap-min-dist must be between 0 and 1")
    if args.cluster_dims < 1:
        parser.error("--cluster-dims must be at least 1")
    if args.hdbscan_min_samples < 1:
        parser.error("--hdbscan-min-samples must be at least 1")
    if args.min_cluster_size is not None and args.min_cluster_size < 2:
        parser.error("--min-cluster-size must be at least 2")
    if not 0 <= args.label_mixed_threshold <= 1:
        parser.error("--label-mixed-threshold must be between 0 and 1")
    if args.label_column and not args.metadata and not args.relayout:
        parser.error("--label-column needs a metadata CSV (--metadata your.csv)")
    # Allow `imagespace -i imgs -o out` or `imagespace imgs -o out` (positional).
    input_path = args.input if args.input else args.input_pos
    if not input_path:
        parser.error("an input directory is required (use -i/--input, or pass it as a "
                     "positional argument)")
    input_dir = Path(input_path).resolve()
    output_dir = Path(args.output).resolve()

    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        sys.exit(1)

    # --hd requires 128px thumbnails; --no-hd keeps the caller's thumb size.
    if args.hd:
        args.thumb_size = 128

    os.makedirs(output_dir, exist_ok=True)
    # Pipeline-generated viewer data lives in <out>/data/ so the output dir is a
    # self-contained static site (index.html + assets/ + data/).
    data_dir = output_dir / "data"
    os.makedirs(data_dir, exist_ok=True)
    # Embeddings cache: only written when --cache-dir is given (power-user
    # seed-sweep workflow). Default runs never write embeddings to the output.
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    total_start = time.time()

    print(f"\n{'=' * 60}")
    print(
        f"  ImageSpace Pipeline {'(Relayout Mode)' if args.relayout else '(Fast Mode)'}"
    )
    print(f"{'=' * 60}")

    # Stage 1
    print(f"\n[1/6] Discovering images...")
    images = discover_images(input_dir)
    if not images:
        print("  No images found!")
        sys.exit(1)
    print(f"  Found {len(images)} images")
    input_fingerprint = corpus_fingerprint(images, input_dir)

    # Relayout keeps the existing atlases and reads their packing back.
    if args.relayout:
        existing = read_existing_atlases(data_dir, len(images))
        if existing is None:
            print(f"  Error: no usable data.bin for these images in {data_dir}")
            sys.exit(1)
        atlas_data, preview_atlas_data, overview = existing
        print(f"  Relayout: keeping the existing atlases")

    # The embeddings cache is opt-in via --cache-dir; default runs never
    # persist embeddings to disk (keeps output lean).
    embeddings = None
    if cache_dir is not None:
        emb_cache = os.path.join(str(cache_dir), "embeddings.npy")
        emb_meta_path = os.path.join(str(cache_dir), "embeddings.json")
    else:
        emb_cache = None
        emb_meta_path = None
    if emb_cache and os.path.exists(emb_cache):
        embedding_meta = {}
        if os.path.exists(emb_meta_path):
            with open(emb_meta_path, encoding="utf-8") as f:
                embedding_meta = json.load(f)
        cached_model = embedding_meta.get("modelId", DEFAULT_CLIP_MODEL)
        cached_fingerprint = embedding_meta.get("corpusFingerprint")
        if cached_model != args.clip_model:
            raise RuntimeError(
                f"Embedding cache uses {cached_model}, but --clip-model requests "
                f"{args.clip_model}. Use a different --cache-dir."
            )
        if cached_fingerprint and cached_fingerprint != input_fingerprint:
            raise RuntimeError(
                "Embedding cache belongs to a different input corpus. "
                "Use a separate --cache-dir or remove the stale cache."
            )
        print(f"  Using cached embeddings from {emb_cache}")
        embeddings = np.load(emb_cache)
        if embeddings.shape[0] != len(images):
            raise RuntimeError(
                f"Embedding cache has {embeddings.shape[0]} rows for {len(images)} images. "
                "Use a separate --cache-dir or remove the stale cache."
            )
        embedding_backend = embedding_meta.get("backend", "unknown-cached")

    # Stage 2/3 — one decode pass feeds the atlases, CLIP, colors, and features.
    meta_csv_path = os.path.join(str(data_dir), "metadata.csv")
    skip_metadata = (
        args.relayout and os.path.exists(meta_csv_path) and not args.metadata
    )
    print(f"\n[2/6] Reading images...")
    if embeddings is not None and skip_metadata:
        print("  Skipped: everything needed is already saved")
    else:
        needs_embeddings = embeddings is None
        embed = None
        if needs_embeddings and args.clip_model == DEFAULT_CLIP_MODEL:
            embed, embedding_backend = load_clip(len(images))
        thumbs, small, exif_years, new_embeddings = prepare_images(
            images, args.thumb_size, embed, scratch_dir=str(data_dir)
        )
        if embed:
            embeddings = new_embeddings
            embed = None  # release the model before UMAP
        elif needs_embeddings:  # custom models use their own preprocessing
            embeddings, embedding_backend = extract_embeddings(images, args.clip_model)
        if needs_embeddings and emb_cache:
            np.save(emb_cache, embeddings)
            with open(emb_meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "modelId": args.clip_model,
                        "backend": embedding_backend,
                        "count": len(images),
                        "dimensions": int(embeddings.shape[1]),
                        "corpusFingerprint": input_fingerprint,
                    },
                    f,
                    indent=2,
                )
                f.write("\n")
            print(f"  Cached embeddings to {emb_cache}")
    
    # Stage 4
    print(f"\n[3/6] Neighbors, UMAP (layout + clustering space), HDBSCAN...")
    knn = exact_knn(embeddings, max(10, args.umap_neighbors - 1, args.cluster_neighbors - 1))
    mcs = args.min_cluster_size
    if mcs is None:
        mcs = auto_min_cluster_size(len(images))
        print(f"  Auto min_cluster_size={mcs} for {len(images)} images")
    (
        tsne_coords,
        raw_tsne_coords,
        cluster_ids,
        _cluster_space,
        cluster_probs,
        analysis,
    ) = reduce_dimensions(
        embeddings,
        mcs,
        layout_neighbors=args.umap_neighbors,
        thumb_size=args.thumb_size,
        seed=args.seed,
        cluster_dims=args.cluster_dims,
        hdbscan_min_samples=args.hdbscan_min_samples,
        hdbscan_selection_method=args.hdbscan_selection_method,
        layout_min_dist=args.umap_min_dist,
        cluster_neighbors=args.cluster_neighbors,
        knn=knn,
    )

    # The viewer's similar images: ten nearest in the full CLIP space, not in UMAP
    knn_indices, knn_distances = knn[0][:, 1:11], knn[1][:, 1:11]
    analysis["neighbors"] = {
        "k": int(knn_indices.shape[1]),
        "space": "clip-embedding",
        "dimensions": int(embeddings.shape[1]),
        "metric": "cosine",
    }
    write_neighbors_bin(str(data_dir), knn_indices, knn_distances)
    outlier_scores = compute_outlier_scores(knn_distances)

    # Stage 2b — atlases are packed in map order, so a zoomed-in view needs few files.
    if not args.relayout:
        print(f"\n[4/6] Writing atlases (quality={args.quality})...")
        for stale in data_dir.glob("atlas_*.webp"):
            stale.unlink()
        order = hilbert_order(raw_tsne_coords)
        images_per_atlas = (args.atlas_size // args.thumb_size) ** 2
        atlas_data, _ = write_atlases(
            thumbs, order, str(data_dir), args.thumb_size, images_per_atlas,
            args.atlas_size, args.quality,
        )
        preview_atlas_data = None
        if args.hd:
            preview_atlas_data, _ = write_atlases(
                thumbs, order, str(data_dir), PREVIEW_SIZE, images_per_atlas,
                args.atlas_size, args.preview_quality, suffix="_preview",
            )
        overview = write_overview(thumbs, str(data_dir))
        del thumbs
    atlas_count = int(np.asarray(atlas_data)[:, 0].max()) + 1
    preview_atlas_count = atlas_count if preview_atlas_data is not None else None

    # Stage 5
    if skip_metadata:
        print(f"\n[5/6] Keeping existing metadata")
        timestamps = None
        colors = None
        external_metadata = None
        image_features = None
    else:
        print(f"\n[5/6] Years, colors, and image features...")
        timestamps = extract_timestamps(images, exif_years)
        colors = extract_dominant_colors(small)
        image_features = compute_image_features(small)
        print(f"  Years found: {sum(1 for t in timestamps if t > 0)}/{len(images)}")

        external_metadata = None
        if args.metadata:
            meta_src = Path(args.metadata).resolve()
            if meta_src.exists():
                external_metadata = read_external_metadata(str(meta_src))
            else:
                print(f"  WARNING: External metadata not found: {meta_src}")

    # Stage 5b: cluster names from a metadata column (no model involved)
    cluster_labels = {}
    if args.label_column:
        print(f"\n  Cluster labels from metadata column '{args.label_column}'...")
        label_values = label_values_for_images(
            images, args.label_column,
            external_metadata=external_metadata,
            metadata_csv=meta_csv_path if skip_metadata else None,
        )
        cluster_labels = generate_cluster_labels(
            cluster_ids, label_values, args.label_column,
            mixed_threshold=args.label_mixed_threshold,
        )
    else:
        print(f"  No --label-column given; clusters stay numbered")
    cluster_labels_path = data_dir / "cluster_labels.json"
    if cluster_labels:
        write_cluster_labels(str(data_dir), cluster_labels)
    elif cluster_labels_path.exists():
        cluster_labels_path.unlink()

    # Stage 6
    print(f"\n[6/6] Writing output files...")
    write_binary_data(
        str(data_dir),
        tsne_coords,
        raw_tsne_coords,
        atlas_data,
        cluster_ids,
        preview_atlas_data,
    )
    analysis_config = {
        "schemaVersion": 1,
        "software": {"name": "ImageSpace", "version": SOFTWARE_VERSION},
        "corpus": {
            "imageCount": len(images),
            "fingerprint": input_fingerprint,
        },
        "embedding": {
            "modelId": args.clip_model,
            "backend": embedding_backend,
            "dimensions": int(embeddings.shape[1]),
        },
        **analysis,
        "labels": {
            "source": "metadata" if cluster_labels else "none",
            "column": args.label_column if cluster_labels else None,
            "mixedThreshold": args.label_mixed_threshold,
            "topValuesStored": LABEL_TOP_VALUES,
        },
    }
    write_analysis_config(str(data_dir), analysis_config)
    # Normalize cluster confidence to 0-100 scale
    cluster_confidence = (
        (cluster_probs * 100).round(1) if cluster_probs is not None else None
    )
    if timestamps is not None:
        write_metadata_csv(
            str(data_dir),
            images,
            cluster_ids,
            timestamps,
            colors,
            external_metadata,
            image_features,
            outlier_scores,
            cluster_confidence,
        )
    elif skip_metadata:
        refresh_metadata_clusters(
            meta_csv_path,
            cluster_ids,
            cluster_confidence,
        )
    write_manifest(
        str(data_dir),
        len(images),
        atlas_count,
        args.thumb_size,
        args.atlas_size,
        preview_atlas_count=preview_atlas_count,
        provenance=analysis_config,
        overview=overview,
    )

    # Stage 7 — copy the bundled viewer app shell so the output dir is a
    # self-contained, uploadable static site (index.html + assets/ + data/).
    # Skip with --data-only (relayout/seed-sweep workflows).
    if not args.data_only:
        shell_src = _find_viewer_shell()
        if shell_src is not None:
            for name in ("index.html", "favicon.svg", ".nojekyll"):
                src_file = shell_src / name
                if src_file.exists():
                    shutil.copy2(src_file, output_dir / name)
            assets_src = shell_src / "assets"
            if assets_src.is_dir():
                shutil.copytree(assets_src, output_dir / "assets", dirs_exist_ok=True)
            print(f"  Copied viewer app shell into {output_dir}")
        else:
            print(
                f"  WARNING: viewer shell not found. Run scripts/build_viewer_shell.sh "
                f"to bundle the viewer, or pip install with the shell package. "
                f"Output contains data/ only."
            )

    elapsed = time.time() - total_start
    print(f"\n{'=' * 60}")
    print(f"  ✓ {len(images)} images → {output_dir}")
    print(f"  ✓ {atlas_count} atlas textures (WebP)")
    print(f"  ✓ Total time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
