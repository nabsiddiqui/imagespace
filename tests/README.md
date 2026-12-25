# ImageSpace tests

Two complementary layers verify the pipeline. The unit suite runs in CI
(`.github/workflows/ci.yml`); the end-to-end contract runs locally.

## 1. Network-free numeric suite (`test_pipeline.py`)

Fast unit tests for the dependency-sensitive core of the pipeline: UMAP
(layout + clustering space), HDBSCAN, cosine k-nearest-neighbors, outlier scoring, image reading
(including rotation, EXIF years, and unreadable files), atlas packing, image-feature extraction, metadata-based cluster names, and the binary/CSV/manifest writers.
No models are downloaded and no frontend build is required, so the suite runs
in a second or two and can be exercised across many environments.

```bash
pip install ".[test]"
pytest
```

**Cross-version / cross-dependency robustness.** CI runs this suite on Python
3.10, 3.11, and 3.12, plus a "minimum dependencies" leg that installs the
oldest supported versions from [`constraints-min.txt`](../constraints-min.txt).
This is the evidence that the pipeline keeps working as the underlying
software and its dependencies change over time.

| Leg | Python | Dependencies |
| --- | --- | --- |
| latest  | 3.10 / 3.11 / 3.12 | newest resolvable |
| minimum | 3.10 | pinned floors (`constraints-min.txt`) |

## 2. End-to-end acceptance contract (`run_checks.py`)

A single command that runs the whole pipeline on the first 48 images of the
bundled WikiArt sample (`--fixture-size`) and asserts stronger, integration-level
invariants: a seeded run and a seeded `--relayout` from the cached embeddings
produce **byte-identical** layouts, provenance/manifest records agree, HDBSCAN noise is
preserved and encoded consistently across CSV and binary, cluster names come from
the chosen metadata column with their top-3 value shares, the frontend bundle
builds and wires up the Methods panel, and the wheel ships the viewer shell.

```bash
pip install ".[full]"     # onnxruntime + torch + transformers
# plus Node.js for the frontend build
python tests/run_checks.py --seed 42
```

This contract needs model weights (first run downloads the CLIP ONNX model) and
Node.js, so it is the local/full-environment check rather than part of the fast
matrix. Run it before committing pipeline changes.
