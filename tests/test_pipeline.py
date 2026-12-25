"""Network-free unit tests for the ImageSpace numeric pipeline.

These exercise the dependency-sensitive core (UMAP, HDBSCAN, k-NN, image
features, binary/CSV writers) without downloading models or building the
frontend, so they can run fast across a matrix of Python and dependency
versions. The heavy end-to-end contract lives in tests/run_checks.py.
"""

import json
import struct

import numpy as np


# ── Dimensionality reduction + clustering ────────────────────
def test_reduce_dimensions_shapes_and_provenance(ispace, embeddings):
    coords, raw, clusters, space, probs, analysis = ispace.reduce_dimensions(
        embeddings, min_cluster_size=5, layout_neighbors=8, seed=42,
        cluster_dims=5, hdbscan_min_samples=2, hdbscan_selection_method="leaf",
    )
    n = len(embeddings)
    assert coords.shape == (n, 2) and coords.dtype == np.float32
    assert raw.shape == (n, 2)
    assert clusters.shape == (n,) and clusters.dtype == np.int32
    assert space.shape == (n, 5)
    assert probs.shape == (n,)
    assert analysis["layout"]["method"] == "umap"
    assert analysis["layout"]["metric"] == "cosine"
    assert analysis["layout"]["nNeighbors"] == 8
    assert analysis["layout"]["seed"] == 42
    assert analysis["clusterSpace"]["dimensions"] == 5
    assert analysis["clusterSpace"]["minDist"] == 0.0
    assert "pca" not in analysis and "tsne" not in analysis
    assert analysis["hdbscan"]["minSamples"] == 2
    assert analysis["hdbscan"]["selectionMethod"] == "leaf"
    assert analysis["hdbscan"]["noisePolicy"] == "preserve-unassigned"


def test_auto_min_cluster_size_scales_with_collection(ispace):
    assert ispace.auto_min_cluster_size(48) == 10
    assert ispace.auto_min_cluster_size(500) == 10
    assert ispace.auto_min_cluster_size(5000) == 50
    assert ispace.auto_min_cluster_size(49585) == 500


def test_umap_settings_clamped_to_available(ispace, embeddings):
    # Requesting more neighbors/dims than the corpus allows must clamp, not crash.
    _, _, _, space, _, analysis = ispace.reduce_dimensions(
        embeddings, min_cluster_size=5, layout_neighbors=999, seed=1,
        cluster_dims=999, cluster_neighbors=999,
    )
    n = len(embeddings)
    assert space.shape[1] == analysis["clusterSpace"]["dimensions"] <= n - 2
    assert analysis["clusterSpace"]["requestedDimensions"] == 999
    assert analysis["layout"]["nNeighbors"] <= n - 1
    assert analysis["layout"]["requestedNNeighbors"] == 999


def test_layout_is_deterministic_under_fixed_seed(ispace, embeddings):
    a = ispace.reduce_dimensions(embeddings, min_cluster_size=5, layout_neighbors=8, seed=7)
    b = ispace.reduce_dimensions(embeddings, min_cluster_size=5, layout_neighbors=8, seed=7)
    assert np.array_equal(a[0], b[0])  # snapped coords
    assert np.array_equal(a[2], b[2])  # cluster ids


def test_noise_is_preserved_as_negative_one(ispace, embeddings):
    # Tiny clusters + strict min_samples should leave some points unassigned.
    _, _, clusters, _, probs, analysis = ispace.reduce_dimensions(
        embeddings, min_cluster_size=5, layout_neighbors=8, seed=42,
        hdbscan_min_samples=4, hdbscan_selection_method="leaf",
    )
    noise = clusters == -1
    assert analysis["hdbscan"]["noiseCount"] == int(noise.sum())
    # Noise probability is zeroed; no reassignment to a nearest cluster.
    assert np.all(probs[noise] == 0.0)


# ── k-NN + outliers ──────────────────────────────────────────
def test_compute_knn_excludes_self(ispace, embeddings):
    idx, dist = ispace.compute_knn(embeddings, k=5)
    n = len(embeddings)
    assert idx.shape == (n, 5) and idx.dtype == np.uint32
    assert dist.shape == (n, 5) and dist.dtype == np.float32
    for i in range(n):
        assert i not in idx[i]           # self removed
    assert np.all(np.diff(dist, axis=1) >= -1e-6)  # sorted ascending


def test_exact_knn_lists_self_first_despite_duplicates(ispace, embeddings):
    doubled = np.vstack([embeddings, embeddings])
    n = len(embeddings)
    idx, dist = ispace.exact_knn(doubled, k=5)
    assert np.array_equal(idx[:, 0], np.arange(2 * n))
    assert np.array_equal(idx[:n, 1], np.arange(n, 2 * n))  # the duplicate comes next
    assert np.allclose(dist[:, :2], 0, atol=1e-6)


def test_compute_knn_uses_cosine_distance(ispace, embeddings):
    # Cosine distance is invariant to vector length; Euclidean is not.
    idx_a, dist_a = ispace.compute_knn(embeddings, k=5)
    scaled = embeddings * np.linspace(0.5, 3.0, len(embeddings))[:, None]
    idx_b, dist_b = ispace.compute_knn(scaled.astype(np.float32), k=5)
    assert np.array_equal(idx_a, idx_b)
    assert np.allclose(dist_a, dist_b, atol=1e-5)
    assert np.all(dist_a >= -1e-6) and np.all(dist_a <= 2.0 + 1e-6)


def test_outlier_scores_normalized_0_100(ispace, embeddings):
    _, dist = ispace.compute_knn(embeddings, k=5)
    scores = ispace.compute_outlier_scores(dist)
    assert scores.shape == (len(embeddings),)
    assert scores.min() >= 0.0 and scores.max() <= 100.0


# ── Metadata cluster labels ──────────────────────────────────
def test_metadata_labels_name_top_value_with_shares(ispace):
    clusters = np.array([0, 0, 0, 0, 1, 1, -1, -1])
    values = ["Ukiyo-e", "Ukiyo-e", "Ukiyo-e", "Baroque", "Baroque", "Rococo", "Ukiyo-e", ""]
    labels = ispace.generate_cluster_labels(clusters, values, "style")
    assert set(labels) == {0, 1}  # noise (-1) is never labeled
    top = labels[0]["top"][0]
    assert labels[0]["label"] == "Ukiyo-e 75%, Baroque 25%" and labels[0]["column"] == "style"
    assert labels[1]["label"] == "Baroque 50%, Rococo 50%"
    assert top["count"] == 3 and top["clusterShare"] == 0.75
    assert top["categoryShare"] == 0.75  # 3 of the 4 Ukiyo-e images, noise included
    assert labels[0]["mixed"] is False


def test_metadata_labels_flag_mixed_clusters(ispace):
    clusters = np.array([0, 0, 0, 0])
    values = ["A", "B", "C", "D"]
    labels = ispace.generate_cluster_labels(clusters, values, "style", mixed_threshold=0.5, top_n=3)
    assert labels[0]["mixed"] is True and len(labels[0]["top"]) == 3
    assert labels[0]["label"] == "A 25%, B 25%, C 25%, Other 25%"
    assert len(ispace.generate_cluster_labels(np.zeros(6, int), list("ABCDEF"), "style")[0]["top"]) == 5
    strict = ispace.generate_cluster_labels(clusters, values, "style", mixed_threshold=0.2)
    assert strict[0]["mixed"] is False


def test_metadata_labels_require_known_column(ispace, tmp_path):
    from pathlib import Path
    images = [Path("a.jpg"), Path("b.jpg")]
    ext = {"a.jpg": {"style": "Baroque"}, "b.jpg": {"style": ""}}
    assert ispace.label_values_for_images(images, "style", external_metadata=ext) == ["Baroque", ""]
    import pytest
    with pytest.raises(ValueError):
        ispace.label_values_for_images(images, "genre", external_metadata=ext)
    assert ispace.generate_cluster_labels(np.array([0, 0]), ["", None], "style") == {}


# ── Binary + manifest writers ────────────────────────────────
def test_binary_data_v3_encodes_noise_sentinel(ispace, tmp_path):
    n = 4
    coords = np.zeros((n, 2), dtype=np.float32)
    atlas = [(0, 0, 0)] * n
    preview = [(0, 0, 0)] * n
    clusters = np.array([0, -1, 2, -1], dtype=np.int32)
    ispace.write_binary_data(str(tmp_path), coords, coords, atlas, clusters, preview)

    raw = (tmp_path / "data.bin").read_bytes()
    stride = 28
    assert len(raw) == n * stride
    encoded = [struct.unpack_from("<H", raw, i * stride + 22)[0] for i in range(n)]
    assert encoded == [0, 65535, 2, 65535]


def test_binary_data_v2_without_previews(ispace, tmp_path):
    n = 3
    coords = np.zeros((n, 2), dtype=np.float32)
    atlas = [(0, 0, 0)] * n
    clusters = np.zeros(n, dtype=np.int32)
    ispace.write_binary_data(str(tmp_path), coords, coords, atlas, clusters, None)
    assert len((tmp_path / "data.bin").read_bytes()) == n * 24


def test_manifest_v3_and_v2(ispace, tmp_path):
    ispace.write_manifest(str(tmp_path), 10, 2, 128, 4096,
                          preview_atlas_count=2, preview_thumb_size=64)
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["version"] == 3 and m["bytesPerImage"] == 28 and m["hasPreviewAtlases"]

    ispace.write_manifest(str(tmp_path), 10, 2, 64, 4096)
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["version"] == 2 and m["bytesPerImage"] == 24


def test_manifest_build_id_follows_the_data_files(ispace, tmp_path):
    def build():
        ispace.write_manifest(str(tmp_path), 1, 1)
        return json.loads((tmp_path / "manifest.json").read_text())["build"]

    (tmp_path / "data.bin").write_bytes(b"one")
    first = build()
    assert build() == first  # rewriting the manifest alone changes nothing
    (tmp_path / "data.bin").write_bytes(b"two")
    assert build() != first


def test_neighbors_bin_roundtrip(ispace, tmp_path):
    idx = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.uint32)
    dist = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32)
    ispace.write_neighbors_bin(str(tmp_path), idx, dist)
    raw = (tmp_path / "neighbors.bin").read_bytes()
    count, k = struct.unpack_from("<II", raw, 0)
    assert count == 3 and k == 2


# ── Image-derived features (uses PIL, no network) ────────────
def test_image_features_and_colors(ispace, sample_images):
    _, small, _, _ = ispace.prepare_images(sample_images, thumb_size=16)
    feats = ispace.compute_image_features(small)
    for key in ("brightness", "complexity", "edge_density"):
        arr = feats[key]
        assert len(arr) == len(sample_images)
        assert arr.min() >= 0.0 and arr.max() <= 100.0
    assert np.all(feats["edge_density"] == 0)  # solid colors have no edges
    colors = ispace.extract_dominant_colors(small)
    assert len(colors) == len(sample_images)
    assert all(len(c) == 3 for c in colors)


def test_prepare_images_reads_each_file_once_for_everything(ispace, tmp_path):
    from PIL import Image

    # A 40x20 photo, red on the left, stored sideways with an EXIF date.
    upright = Image.new("RGB", (40, 20), (0, 0, 255))
    upright.paste((255, 0, 0), (0, 0, 20, 20))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to display
    exif[0x8769] = {36867: "2019:05:04 10:00:00"}  # DateTimeOriginal
    photo, broken = tmp_path / "photo.png", tmp_path / "broken.jpg"
    upright.rotate(90, expand=True).save(photo, exif=exif)
    broken.write_bytes(b"not an image")

    seen = []

    def embed(batch):
        seen.append(batch.shape)
        return batch.reshape(len(batch), -1)[:, :8] + 1.0

    thumbs, small, years, embeddings = ispace.prepare_images([photo, broken], 16, embed)
    assert seen == [(2, 3, 224, 224)]
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)
    assert thumbs[0][8, 1].tolist() == [255, 0, 0] and thumbs[0][8, 14].tolist() == [0, 0, 255]
    assert years == [2019, None]
    assert np.all(thumbs[1] == 128) and np.all(small[1] == 0)  # unreadable: gray, no features
    assert ispace.extract_timestamps([photo, broken], years) == [2019, 0]


# ── Atlases ──────────────────────────────────────────────────
def test_hilbert_order_keeps_neighbors_together(ispace):
    side = 16
    grid = np.array([(x, y) for x in range(side) for y in range(side)], dtype=float)
    order = ispace.hilbert_order(grid)
    assert sorted(order) == list(range(side * side))
    steps = np.linalg.norm(np.diff(grid[order], axis=0), axis=1)
    assert steps.max() == 1.0  # every step along the curve is to an adjacent cell


def test_atlases_and_overview_hold_every_image(ispace, tmp_path):
    from PIL import Image

    n, cell = 10, 32
    shades = np.linspace(0, 240, n).astype(np.uint8)
    thumbs = np.broadcast_to(shades[:, None, None, None], (n, cell, cell, 3))
    order = np.arange(n)[::-1]
    placement, count = ispace.write_atlases(
        thumbs, order, str(tmp_path), cell, images_per_atlas=4, atlas_size=64, quality=90
    )
    assert count == 3
    sheets = [np.asarray(Image.open(tmp_path / f"atlas_{a}.webp").convert("RGB")) for a in range(count)]
    assert sheets[2].shape == (32, 64, 3)  # the last atlas is cropped to what it holds
    for i, (a, u, v) in enumerate(placement):
        assert abs(int(sheets[a][v + 16, u + 16, 0]) - int(shades[i])) <= 3

    overview = ispace.write_overview(thumbs, str(tmp_path))
    assert overview == {"tile": 32, "columns": 4}
    sheet = np.asarray(Image.open(tmp_path / "overview.webp").convert("RGB"))
    assert sheet.shape == (96, 128, 3)
    for i in range(n):
        assert abs(int(sheet[i // 4 * 32 + 16, i % 4 * 32 + 16, 0]) - int(shades[i])) <= 3


def test_relayout_reads_back_the_atlas_packing(ispace, tmp_path):
    coords = np.zeros((3, 2), dtype=np.float32)
    atlas = [(0, 0, 0), (0, 128, 0), (1, 0, 128)]
    preview = [(0, 0, 0), (0, 64, 0), (1, 0, 64)]
    ispace.write_binary_data(str(tmp_path), coords, coords, atlas, [0, -1, 1], preview)
    ispace.write_manifest(str(tmp_path), 3, 2, preview_atlas_count=2,
                          overview={"tile": 64, "columns": 2})
    got_atlas, got_preview, overview = ispace.read_existing_atlases(tmp_path, 3)
    assert got_atlas.tolist() == [list(a) for a in atlas]
    assert got_preview.tolist() == [list(p) for p in preview]
    assert overview == {"tile": 64, "columns": 2}
    assert ispace.read_existing_atlases(tmp_path, 4) is None  # a different collection


# ── Discovery + fingerprint + relayout refresh ───────────────
def test_discover_images_and_fingerprint_stable(ispace, sample_images, tmp_path):
    found = ispace.discover_images(tmp_path)
    assert len(found) == len(sample_images)
    fp1 = ispace.corpus_fingerprint(found, tmp_path)
    fp2 = ispace.corpus_fingerprint(found, tmp_path)
    assert fp1 == fp2 and len(fp1) == 64


def test_extract_timestamps_ignores_years_inside_longer_numbers(ispace, tmp_path):
    names = [
        "rembrandt_not_detected_220255.jpg",
        "gustav-klimt_not_detected_191524-1918.jpg",
        "nicholas-roerich_monhigan-fairytale-1922.jpg",
        "untitled.jpg",
    ]
    paths = [tmp_path / n for n in names]
    assert ispace.extract_timestamps(paths, [None] * 4) == [0, 1918, 1922, 0]
    # The file name wins over EXIF, which holds the scan date of an artwork.
    assert ispace.extract_timestamps(paths, [2011] * 4) == [2011, 1918, 1922, 2011]


def test_refresh_metadata_drops_legacy_display_cluster(ispace, tmp_path):
    path = tmp_path / "metadata.csv"
    path.write_text(
        "id,filename,cluster,display_cluster\n"
        "0,a.png,0,1\n1,b.png,-1,0\n"
    )
    ispace.refresh_metadata_clusters(
        str(path),
        np.array([2, -1], dtype=np.int32),
        np.array([50.0, 0.0], dtype=np.float32),
    )
    text = path.read_text()
    assert "display_cluster" not in text
    assert "cluster_confidence" in text
