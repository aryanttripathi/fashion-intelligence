# Low-Level Design — Fashion Intelligence Spike

Companion to [HLD.md](HLD.md). This doc is the module/function-level map of
`src/pipeline.py`, `src/api.py`, and the data artifacts they pass between each
other. Read this before the code deep-dive.

## 1. Module dependency graph

Every function in `pipeline.py` does exactly one step; nothing is re-derived
twice. `api.py` never touches the dataset or the model — it only reads what
the pipeline already saved.

```mermaid
flowchart TD
    subgraph pipeline.py
        fetch_dataset --> embed_images
        embed_images --> cluster_embeddings
        cluster_embeddings --> name_archetypes
        cluster_embeddings --> purity_against
        name_archetypes --> save_artifacts
        embed_images --> save_artifacts
        cluster_embeddings --> save_artifacts
        save_artifacts --> load_artifacts
        load_artifacts --> recommend_similar
        load_artifacts --> onboard_pick
        load_artifacts --> plot_umap
    end

    subgraph api.py
        api_load["load_artifacts (module-level, once at import)"] --> ep1["/archetypes"]
        api_load --> ep2["/onboard/{cluster_id}"]
        api_load --> ep3["/recommend/{item_id}"]
        api_load --> ep4["/image/{item_id}"]
        ep2 -.calls.-> onboard_pick
        ep3 -.calls.-> recommend_similar
    end

    save_artifacts -.writes.-> npz[("artifacts.npz")]
    save_artifacts -.writes.-> parquet[("metadata.parquet")]
    save_artifacts -.writes.-> json[("archetypes.json")]
    npz -.reads.-> api_load
    parquet -.reads.-> api_load
    json -.reads.-> api_load
```

## 2. Function reference

### `fetch_dataset(n_items=3000) -> pd.DataFrame`
Streams `ashraq/fashion-product-images-small` from Hugging Face (no auth,
`streaming=True` so it never downloads the full 44k-item set). For each of the
first `n_items` rows: downsizes the image to a 224×224 thumbnail, saves it to
`data/images/{id}.jpg`, and collects the tag columns into a row. Drops rows
missing `baseColour`/`usage` (a handful of catalog entries have nulls — those
can't be validated against later, so they're dropped up front rather than
silently corrupting a purity calculation downstream). Returns the metadata
DataFrame and writes it to `metadata.parquet`.

### `embed_images(df) -> np.ndarray`
Loads `clip-ViT-B-32` once, encodes every image in the DataFrame in batches of
64. Returns a `(n_items, 512)` float array, row-aligned with `df`. This is the
only step that's meaningfully slow (≈3 min for 3,000 images on CPU) — it's
also the only step `api.py` never has to re-run, because the result is cached
to disk.

### `cluster_embeddings(embeddings, k=12) -> (labels, kmeans_model, silhouette)`
Plain `sklearn.cluster.KMeans`. Returns the per-item cluster assignment, the
fitted model (unused downstream but returned for completeness/debuggability),
and the silhouette score as a single cohesion number.

### `name_archetypes(df, labels) -> dict`
For each cluster id, takes the **mode** of `baseColour`, `articleType`,
`usage`, `gender` within that cluster and builds a human-readable label like
`"Casual Black Kurtas"`. This is purely a legibility layer — the clustering
itself never sees these labels, they're computed *after* the fact so Product/
Content get something to point at instead of a bare integer.

### `purity_against(df, labels, attr) -> float`
For each cluster, what fraction of its members share the cluster's own
dominant value of `attr`? This is the validation metric: run it on an
attribute the clustering never used as a training signal (color, type, usage,
gender are all metadata columns — KMeans only ever saw pixels) to check
whether the visual clusters line up with something real.

```python
# conceptually:
for cluster in clusters:
    mode_value = cluster[attr].mode()
    purity += (cluster[attr] == mode_value).sum()
purity /= total_items
```

### `save_artifacts` / `load_artifacts`
The only I/O boundary between the offline pipeline and everything downstream
(serving, notebook). Three files, each a different granularity — see the data
schema below. `api.py` calls `load_artifacts()` exactly once, at import time,
not per-request.

### `recommend_similar(item_id, df, embeddings, k=6) -> DataFrame`
Cosine similarity between one item's embedding and every other row, sorted
descending, top-k excluding itself. `O(n)` — fine at 3,000 items, **not** the
design for a real catalog (see HLD → Production Scoping: this is the function
a vector index replaces).

### `onboard_pick(cluster_id, df, embeddings, k=6) -> DataFrame`
Same similarity mechanism as `recommend_similar`, but the query vector is the
**centroid of the chosen cluster** instead of a single item's embedding — i.e.
"give me the items that most represent the archetype this user just picked,"
not "give me items similar to one specific product."

### `plot_umap(embeddings, df, archetypes, save_path=None)`
2D UMAP projection purely for human inspection — not used by any
clustering/serving logic. Colors points by cluster so a reviewer can see by
eye whether clusters are tight/separated or mushed together, which is the
qualitative counterpart to the silhouette score.

## 3. Data schema (the three artifact files)

```mermaid
erDiagram
    METADATA_PARQUET {
        int id
        string gender
        string masterCategory
        string subCategory
        string articleType
        string baseColour
        string usage
        string productDisplayName
        string image_path
        int cluster
    }
    ARTIFACTS_NPZ {
        float embeddings "shape (n, 512), row i = metadata row i"
        int labels "shape (n,), row i = metadata row i"
    }
    ARCHETYPES_JSON {
        int cluster_id
        string label
        int size
        string dominant_colour
        string dominant_type
        string dominant_usage
        string dominant_gender
        array sample_ids
    }
    METADATA_PARQUET ||--|| ARTIFACTS_NPZ : "row index aligned (not joined by id)"
    ARTIFACTS_NPZ }o--|| ARCHETYPES_JSON : "labels value = cluster_id"
```

**The one sharp edge in this schema**: `metadata.parquet` and the arrays in
`artifacts.npz` are aligned by **row position**, not by `id`. Any code that
filters or re-sorts `df` before indexing into `embeddings` with a plain
integer position (rather than `df.index`) will silently misalign the two —
every function above is careful to index via `df.index` / boolean masks on the
original frame for exactly this reason (see `recommend_similar` and
`onboard_pick`, both of which pull `.index.to_numpy()` before touching
`embeddings`).

## 4. API layer (`src/api.py`)

Thin FastAPI wrapper, four routes, no business logic of its own — every route
is a direct call into a `pipeline.py` function plus an HTTP status mapping
(`KeyError` → 404).

| Route | Pipeline call | Purpose |
|---|---|---|
| `GET /archetypes` | reads `archetypes` dict (loaded at startup) | Onboarding quiz tile data |
| `GET /onboard/{cluster_id}?k=6` | `onboard_pick` | Seeded Day-0 feed after a tile pick |
| `GET /recommend/{item_id}?k=6` | `recommend_similar` | "More like this" for the content feed |
| `GET /image/{item_id}` | DataFrame lookup + `FileResponse` | Serves the actual product photo |

Artifacts are loaded **once**, at module import (`df, embeddings, labels,
archetypes = load_artifacts()` at the top of `api.py`), not per-request — the
in-memory numpy arrays are shared across all requests to one process. This is
also why the API has no write endpoints: it's read-only over a snapshot the
offline pipeline produced; refreshing the catalog means re-running
`pipeline.py` and restarting the API process, not a live update path (that
tradeoff is explicit in HLD → Production Scoping).
