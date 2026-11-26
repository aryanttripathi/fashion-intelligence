# Code Walkthrough — line by line

Companion to [HLD.md](HLD.md) / [LLD.md](LLD.md), which cover architecture and
function contracts. This doc goes *inside* each function, line by line, in
plain language. Read top to bottom — `pipeline.py` first, then `api.py`.

---

## `src/pipeline.py`

### Lines 1–8 — module docstring

```python
"""
Fashion Intelligence pipeline: ...
ponytail: style-archetype count (N_CLUSTERS) and sample size (N_ITEMS) are fixed
constants, not tuned via elbow/silhouette search. ...
"""
```
- Says what the file does, up front, and **flags a known shortcut on purpose**:
  the number of clusters (12) and sample size (3,000) were picked for
  convenience, not tuned. This is a deliberate note-to-self (and to a
  reviewer) so nobody mistakes a quick spike for a tuned production choice.

### Lines 9–18 — imports

```python
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
```
- `json` — to write `archetypes.json`.
- `Path` — filesystem paths that work the same on Mac/Linux/Windows, instead of hand-building strings with slashes.
- `numpy` (`np`) — the array/math library. Embeddings are numpy arrays; almost every calculation (similarity, averaging) is numpy.
- `pandas` (`pd`) — the DataFrame library. Holds the catalog metadata (one row per item, one column per tag) like a spreadsheet you can query in code.
- `PIL.Image` — opens/resizes/saves actual image files.
- `datasets.load_dataset` — Hugging Face's loader; this is what streams the public catalog without you downloading a huge file up front.
- `SentenceTransformer` — the library wrapping CLIP; turns an image into a number-vector in one call.
- `KMeans`, `silhouette_score` — the clustering algorithm and its quality metric, both from scikit-learn.

### Lines 20–30 — constants

```python
OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
ARTIFACTS = DATA_DIR / "artifacts.npz"
META_PARQUET = DATA_DIR / "metadata.parquet"

N_ITEMS = 3000
N_CLUSTERS = 12
SEED = 42
```
- `Path(__file__).resolve().parent.parent` — "take this file's own location, go up two folders" (`src/pipeline.py` → `src/` → project root). This makes all the paths below work no matter what directory you ran the script *from*, which is why `api.py` can `cd src && uvicorn api:app` and still find the right files.
- `N_ITEMS = 3000` — how many catalog items to pull. A constant, not a config system — there's exactly one place to change it.
- `N_CLUSTERS = 12` — how many archetype groups KMeans should produce.
- `SEED = 42` — a "random seed." KMeans and UMAP both start from random positions; fixing the seed means **re-running the script gives you the identical result every time**, instead of slightly different clusters on every run. Critical for being able to say "the silhouette score is 0.130" as a reproducible fact.

### Lines 33–60 — `fetch_dataset`

```python
def fetch_dataset(n_items: int = N_ITEMS) -> pd.DataFrame:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("ashraq/fashion-product-images-small", split="train", streaming=True)
```
- Creates the `data/images/` folder if it doesn't exist yet (`exist_ok=True` means "don't error if it's already there").
- `streaming=True` is the important part: instead of downloading the entire 44,000-item dataset file to disk first, this opens a *stream* you can read item-by-item, like a generator. You can `break` out early (next block) without ever downloading the other ~41,000 items.

```python
    rows = []
    for i, row in enumerate(ds):
        if i >= n_items:
            break
```
- Loop over the stream. `enumerate` gives you both the index `i` and the `row`. Stop as soon as you've seen `n_items` (3,000).

```python
        img: Image.Image = row["image"].convert("RGB")
        img.thumbnail((224, 224))
        path = IMG_DIR / f"{row['id']}.jpg"
        img.save(path, "JPEG", quality=85)
```
- `.convert("RGB")` — some catalog images are grayscale or have a transparency channel; forcing RGB means every image has the same shape going into CLIP later (CLIP expects 3-channel color images).
- `.thumbnail((224, 224))` — shrink the image so its longest side is at most 224 pixels. This is purely to save disk space and speed up loading later; CLIP will resize it again internally anyway.
- Saves the shrunk copy to `data/images/{id}.jpg` at 85% JPEG quality (a reasonable size/quality tradeoff, not analyzed further — another "good enough for a spike" choice).

```python
        rows.append({
            "id": row["id"],
            "gender": row["gender"],
            ...
            "image_path": str(path.relative_to(ROOT)),
        })
```
- Build a plain Python dictionary of just the tag columns we care about (skipping whatever other columns the raw dataset has), plus the path we just saved the thumbnail to, stored *relative to the project root* — so the data folder stays portable if someone else clones the repo to a different absolute path.

```python
    df = pd.DataFrame(rows).dropna(subset=["baseColour", "usage"]).reset_index(drop=True)
    df.to_parquet(META_PARQUET)
    return df
```
- Turn the list of dicts into one DataFrame (one row per item).
- `.dropna(subset=["baseColour", "usage"])` — drop any row where those two specific columns are empty. A handful of catalog items have missing tags; keeping them would quietly corrupt every purity calculation later (an item with no color can't be checked against "does its color match its cluster's dominant color").
- `.reset_index(drop=True)` — after dropping rows, pandas' row numbers (the "index") would have gaps (0, 1, 3, 4...). This renumbers them cleanly (0, 1, 2, 3...) — important because later code indexes into the embeddings array by row position, and gaps would misalign everything (see the schema note in LLD.md).
- Saves to disk as a **Parquet** file — a binary, compressed, typed table format (like CSV but faster to read/write and preserves data types), and returns the DataFrame so the caller can keep using it without re-reading from disk.

### Lines 63–73 — `embed_images`

```python
def embed_images(df: pd.DataFrame) -> np.ndarray:
    model = SentenceTransformer("clip-ViT-B-32")
    images = []
    for p in df["image_path"]:
        with Image.open(ROOT / p) as img:
            images.append(img.convert("RGB"))
    embeddings = model.encode(images, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    return embeddings
```
- `SentenceTransformer("clip-ViT-B-32")` — downloads (first time only, then caches) and loads the pretrained CLIP model. One line, because `sentence-transformers` wraps all the preprocessing (resizing, normalizing pixel values) CLIP needs internally.
- The loop (not a one-line list comprehension, on purpose): `Image.open()` is **lazy** — it opens a file handle and keeps it open, without reading the actual pixel data, until something forces a decode. The original version of this code was `images = [Image.open(ROOT / p) for p in df["image_path"]]`, which opens all 3,000 files *simultaneously* and keeps every handle open — past the OS's per-process open-file limit, it crashes with `OSError: [Errno 24] Too many open files`. The fix: open one file inside a `with` block, call `.convert("RGB")` (which forces PIL to actually decode the pixels into a new, file-independent `Image` object), *then* let the `with` block close that file handle before moving to the next one. At any moment, at most one file is open.
- `[Image.open(...) for p in df["image_path"]]` → now a loop, still processed in the *same row order* as `df`. This order match is what keeps embeddings row-aligned with the metadata later.
- `model.encode(...)` — the actual embedding step. `batch_size=64` processes 64 images at a time (faster than one-by-one, gentler on memory than all 3,000 at once). `show_progress_bar=True` just prints a progress bar to the terminal. `convert_to_numpy=True` returns a plain numpy array instead of the library's internal tensor format, which is easier for the rest of the code (which only knows numpy/pandas) to work with.
- Returns a `(3000, 512)` array: 3,000 rows (one per item), 512 numbers per row.

### Lines 76–80 — `cluster_embeddings`

```python
def cluster_embeddings(embeddings: np.ndarray, k: int = N_CLUSTERS):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = km.fit_predict(embeddings)
    sil = silhouette_score(embeddings, labels)
    return labels, km, sil
```
- `KMeans(n_clusters=k, random_state=SEED, n_init=10)` — configure the algorithm: make `k` groups (12), fixed random seed for reproducibility, and `n_init=10` means "run the whole random-start process 10 separate times and keep the best one" — KMeans can land in a mediocre local arrangement depending on where it randomly started, so running it 10 times and keeping the best reduces that luck factor.
- `.fit_predict(embeddings)` — does the actual clustering (the iterate-until-stable loop described in the plain-language explanation) and immediately returns which cluster (0–11) every row landed in.
- `silhouette_score(embeddings, labels)` — one number summarizing how well-separated the clusters are overall (explained conceptually in LLD.md / the plain-language answer above).
- Returns all three: the labels (what you actually need downstream), the fitted model object `km` (returned for completeness/debuggability, not used elsewhere in this codebase), and the silhouette score.

### Lines 83–104 — `name_archetypes`

```python
def name_archetypes(df: pd.DataFrame, labels: np.ndarray) -> dict:
    df = df.copy()
    df["cluster"] = labels
```
- `.copy()` — work on a copy of the DataFrame, not the caller's original, so this function can't accidentally mutate data the caller still needs untouched. (A general good habit in pandas, since DataFrames are mutable and easy to modify by accident.)
- Add a new `cluster` column: row `i`'s cluster is `labels[i]` — this only works correctly because `df` and `labels` are in the same row order (the alignment point flagged earlier).

```python
    archetypes = {}
    for c in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == c]
```
- Loop over each distinct cluster id (0 through 11, sorted so the output is predictable).
- `df[df["cluster"] == c]` — pandas' filtering syntax: "give me only the rows where the cluster column equals `c`." `sub` is now just that one cluster's rows.

```python
        top_color = sub["baseColour"].mode().iat[0]
        top_type = sub["articleType"].mode().iat[0]
        top_usage = sub["usage"].mode().iat[0]
        top_gender = sub["gender"].mode().iat[0]
```
- `.mode()` — the statistical mode: the most frequent value in that column, within this cluster's rows. `.iat[0]` grabs the first (most common) result as a plain value instead of a tiny pandas Series.

```python
        archetypes[int(c)] = {
            "label": f"{top_usage} {top_color} {top_type}".title(),
            "size": int(len(sub)),
            ...
            "sample_ids": sub["id"].head(6).tolist(),
        }
    return archetypes
```
- Build the human-readable record for this cluster: a label like `"Casual Black Shirts"` (built from the three most-common tags, `.title()` capitalizes each word), how many items are in it, each dominant tag individually (for later analysis), and the IDs of 6 example items (`.head(6)` = first six rows, `.tolist()` turns the pandas column into a plain Python list so it can be saved as JSON later — pandas/numpy types don't serialize to JSON directly).
- `int(c)` / `int(len(sub))` — explicit conversion from numpy's integer types to plain Python `int`. This matters because numpy integers *also* don't serialize to JSON cleanly; skipping this would crash `json.dump` later in `save_artifacts`.

### Lines 107–118 — `purity_against`

```python
def purity_against(df: pd.DataFrame, labels: np.ndarray, attr: str) -> float:
    df = df.copy()
    df["cluster"] = labels
    total, correct = 0, 0
    for _, sub in df.groupby("cluster"):
        mode_val = sub[attr].mode().iat[0]
        correct += (sub[attr] == mode_val).sum()
        total += len(sub)
    return correct / total
```
- `df.groupby("cluster")` — pandas' version of "split into one group per distinct cluster value," handing you `(cluster_id, that_cluster's_rows)` pairs. The `_` throws away the cluster id since this function doesn't need it by name.
- For each cluster: find the dominant value of `attr` (same `.mode()` trick as above), then `(sub[attr] == mode_val).sum()` — a boolean comparison across the whole column, summed (`True` counts as 1) — counts how many rows in this cluster actually have that dominant value.
- Accumulate `correct` (rows matching their own cluster's dominant value) and `total` (all rows) across every cluster, then return the overall fraction. This is the purity number: "what fraction of all items are the 'typical' value for their cluster, on an attribute the clustering never saw."

### Lines 121–135 — `save_artifacts` / `load_artifacts`

```python
def save_artifacts(df, embeddings, labels, archetypes):
    np.savez(ARTIFACTS, embeddings=embeddings, labels=labels)
    df_out = df.copy()
    df_out["cluster"] = labels
    df_out.to_parquet(META_PARQUET)
    with open(DATA_DIR / "archetypes.json", "w") as f:
        json.dump(archetypes, f, indent=2)
```
- `np.savez` — numpy's own multi-array file format; saves `embeddings` and `labels` into one `.npz` file under those names, so `load_artifacts` can pull them back out by name.
- Re-save `metadata.parquet`, this time *with* the `cluster` column baked in — so any later code reading the parquet file doesn't need to separately load and re-attach labels.
- Write `archetypes.json` as plain readable JSON (`indent=2` just makes it human-readable if you open the file directly) — this is the one artifact file you could open and read yourself without any code.

```python
def load_artifacts():
    arr = np.load(ARTIFACTS)
    df = pd.read_parquet(META_PARQUET)
    with open(DATA_DIR / "archetypes.json") as f:
        archetypes = json.load(f)
    return df, arr["embeddings"], arr["labels"], archetypes
```
- The exact mirror image of `save_artifacts` — reload all three files, pull the two named arrays back out of the `.npz`, and hand back the same four values any caller (the notebook, `api.py`) needs to pick up exactly where the pipeline left off, with zero recomputation.

### Lines 138–149 — `recommend_similar`

```python
def recommend_similar(item_id: int, df: pd.DataFrame, embeddings: np.ndarray, k: int = 6):
    idx = df.index[df["id"] == item_id]
    if len(idx) == 0:
        raise KeyError(f"item_id {item_id} not found")
    idx = idx[0]
```
- `df.index[df["id"] == item_id]` — find the row position(s) where the `id` column matches the requested item. `df.index` (not a plain Python list search) returns pandas' actual row labels, which is what you need to index into `embeddings` correctly.
- If nothing matched, raise a clear error instead of silently returning garbage — this is what `api.py` catches and turns into an HTTP 404.
- `idx = idx[0]` — take the first (and only, since `id` is unique) match as a single number.

```python
    vec = embeddings[idx]
    sims = embeddings @ vec / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(vec) + 1e-9)
```
- `vec = embeddings[idx]` — the 512-number embedding of the one item we're querying.
- `embeddings @ vec` — matrix-vector multiply: this single line computes the dot product between `vec` and *every row* of `embeddings` at once (3,000 dot products in one vectorized operation, instead of writing a loop — this is the kind of thing numpy makes fast).
- Dividing by `np.linalg.norm(...)` of each side converts those raw dot products into **cosine similarity** (dot product of two vectors, divided by the product of their lengths, gives you the cosine of the angle between them — a number between -1 and 1, where 1 means "pointing in exactly the same direction").
- `+ 1e-9` — a tiny number added purely to avoid a division-by-zero crash in the extremely unlikely case an embedding were all zeros.

```python
    order = np.argsort(-sims)
    order = order[order != idx][:k]
    return df.iloc[order][...]
```
- `np.argsort(-sims)` — `argsort` normally sorts ascending; negating `sims` first flips that to descending, so the first result is the *most* similar item.
- `order[order != idx][:k]` — remove the query item itself from its own results (it would always be the single most "similar" item to itself, which is useless), then keep only the top `k`.
- `df.iloc[order][...]` — pull those rows out of the DataFrame by position, selecting only the columns worth returning to a caller (not every raw column).

### Lines 152–164 — `onboard_pick`

```python
def onboard_pick(cluster_id: int, df: pd.DataFrame, embeddings: np.ndarray, k: int = 6):
    sub = df[df["cluster"] == cluster_id]
    if sub.empty:
        raise KeyError(f"cluster {cluster_id} not found")
    sub_idx = sub.index.to_numpy()
    centroid = embeddings[sub_idx].mean(axis=0)
```
- Filter to just the rows in the requested cluster, same pattern as `name_archetypes`.
- `embeddings[sub_idx].mean(axis=0)` — average all the embeddings in this cluster together, column-by-column (`axis=0` means "average down the rows, one result per column") — this gives you a single 512-number vector representing the "center" of that whole cluster. This is conceptually the same centroid KMeans already computed internally, recalculated here directly from the data rather than reaching into the `KMeans` object (which this function never received).

```python
    sims = embeddings[sub_idx] @ centroid / (
        np.linalg.norm(embeddings[sub_idx], axis=1) * np.linalg.norm(centroid) + 1e-9
    )
    order = sub_idx[np.argsort(-sims)][:k]
    return df.loc[order][...]
```
- Exactly the same cosine-similarity-then-sort pattern as `recommend_similar`, except the comparison is against the cluster's centroid instead of one specific item, and it's restricted to `sub_idx` (only items already in this cluster — no point recommending an item that doesn't belong to the archetype the user picked).
- `df.loc[order]` (not `.iloc`) — because `sub_idx` already holds the real pandas index labels (from `.index.to_numpy()` above), not plain positions, so `.loc` (label-based lookup) is the correct one here, versus `.iloc` (position-based) in `recommend_similar`. Small but easy-to-get-wrong distinction in pandas — worth knowing cold for an interview.

### Lines 167–190 — `plot_umap`

```python
def plot_umap(embeddings, df, archetypes, save_path=None):
    import matplotlib.pyplot as plt
    import umap

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED)
    coords = reducer.fit_transform(embeddings)
```
- The two visualization-only imports are deliberately placed *inside* the function, not at the top of the file — they're only needed if you actually call `plot_umap`; keeping them local means `pipeline.py` can still be imported (e.g. by `api.py`) in an environment that doesn't even have `matplotlib`/`umap` installed, without crashing.
- `umap.UMAP(n_neighbors=15, min_dist=0.1, ...)` — UMAP's two main tuning knobs: `n_neighbors` controls how "local" vs "global" the shrunk picture tries to stay faithful to (15 is the library's own recommended default); `min_dist` controls how tightly points are allowed to pack together in the 2D result. Neither was tuned for this project — library defaults, used as-is.
- `.fit_transform(embeddings)` — the actual dimensionality reduction: 512 numbers per item in, 2 numbers per item out.

```python
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap("tab20")
    for c in sorted(archetypes.keys()):
        c_int = int(c)
        mask = df["cluster"] == c_int
        ax.scatter(coords[mask, 0], coords[mask, 1], s=6, color=cmap(c_int % 20),
                   label=f"{c}: {archetypes[c]['label']}", alpha=0.6)
```
- Standard matplotlib scatter plot, one `scatter()` call per cluster so each gets its own color and its own legend entry.
- `mask = df["cluster"] == c_int` — a boolean mask (True/False per row); `coords[mask, 0]` then picks out just that cluster's x-coordinates (and `coords[mask, 1]` the y-coordinates) using numpy's boolean indexing.
- `cmap(c_int % 20)` — `tab20` is a 20-color palette; `% 20` just guards against crashing if there were ever more than 20 clusters (there aren't, here, but it's a one-token safety net).
- `alpha=0.6` — 60% opacity, so overlapping points in a dense area are still somewhat visible instead of one fully opaque dot hiding everything behind it.

```python
    ax.set_title(...); ax.set_xlabel(...); ax.set_ylabel(...)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, markerscale=2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, coords
```
- Labeling. `bbox_to_anchor=(1.02, 1)` pushes the legend just outside the right edge of the plot so it doesn't cover any data points (12 legend entries would otherwise overlap the scatter itself).
- `fig.savefig(..., dpi=150, bbox_inches="tight")` only runs if a `save_path` was given — this is how `outputs/umap_clusters.png` gets written when the script runs standalone, but the notebook can call the same function and just display the figure inline without saving a duplicate file.

### Lines 193–211 — the `__main__` block

```python
if __name__ == "__main__":
    ...
```
- This whole block only runs when you execute `python3 src/pipeline.py` directly — it does **not** run when another file does `from pipeline import load_artifacts` (which is exactly what `api.py` does). This is the standard Python idiom for "this file is both an importable library of functions *and* a runnable script," without the script part firing off every time something just wants to borrow a function.
- The body is a straight-line narration of the whole pipeline: fetch → embed → cluster → print the silhouette score → name archetypes → print each one → print purity for all four tag columns → save everything → make and save the UMAP plot. Every step prints a short status line, which is why the terminal log you can show an interviewer reads like a clear progress report rather than silence followed by a result.

---

## `src/api.py`

### Lines 1–9 — docstring + imports

```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pipeline import ROOT, load_artifacts, onboard_pick, recommend_similar
```
- Imports only what's actually used from `pipeline.py` — four names, explicitly, rather than `import pipeline` and prefixing everything — makes it obvious at a glance exactly how much this file depends on the pipeline module.
- `HTTPException` — FastAPI's way of returning a proper HTTP error (status code + message) instead of letting a raw Python exception leak out as an ugly 500 error.
- `FileResponse` — tells FastAPI "stream this file back as the response body" (used for serving product photos).

### Lines 11–12 — app setup

```python
app = FastAPI(title="Fashion Intelligence API")
df, embeddings, labels, archetypes = load_artifacts()
```
- `FastAPI(title=...)` — creates the application object; the title shows up on the auto-generated `/docs` Swagger page.
- **This line runs exactly once**, the moment the module is imported (i.e. when `uvicorn api:app` starts up) — not once per request. That's deliberate: loading a parquet file and a numpy array from disk takes a fraction of a second, but doing it on *every single HTTP request* would make the API needlessly slow and would also mean re-reading disk under concurrent load. Load once, keep it in memory, serve many requests from that one copy.

### Lines 15–18 — `/archetypes`

```python
@app.get("/archetypes")
def get_archetypes():
    return archetypes
```
- `@app.get("/archetypes")` — a decorator: "wire up a GET request to this URL path to call the function right below it." This is FastAPI's whole design — you write a plain Python function, decorate it, and the framework handles the HTTP plumbing (parsing the request, matching the route, serializing the return value to JSON).
- The function body is one line because there's nothing to compute — `archetypes` was already loaded into memory at startup; this endpoint just hands it back as JSON. FastAPI automatically converts the Python dict to a JSON HTTP response — no manual serialization code needed.

### Lines 21–27 — `/onboard/{cluster_id}`

```python
@app.get("/onboard/{cluster_id}")
def onboard(cluster_id: int, k: int = 6):
    try:
        recs = onboard_pick(cluster_id, df, embeddings, k=k)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return recs.to_dict(orient="records")
```
- `{cluster_id}` in the path — a **path parameter**: whatever the caller puts in that position of the URL (e.g. `/onboard/5`) gets passed into the function as `cluster_id`. FastAPI also reads the Python type hint (`cluster_id: int`) and automatically validates/converts it — if someone requests `/onboard/banana`, FastAPI rejects it before your function even runs.
- `k: int = 6` — a **query parameter** with a default: `/onboard/5` uses `k=6`, `/onboard/5?k=3` overrides it to 3. Again, purely from the type hint and default value — no manual request-parsing code.
- `try/except KeyError` — catches the specific error `onboard_pick` raises when the cluster doesn't exist, and turns it into a proper `404 Not Found` HTTP response instead of letting the exception crash the request into an unhelpful `500 Internal Server Error`.
- `recs.to_dict(orient="records")` — `onboard_pick` returns a pandas DataFrame, but HTTP/JSON doesn't know what a DataFrame is. `orient="records"` converts it into the JSON shape a frontend actually wants: a list of objects, one per row, e.g. `[{"id": 123, "productDisplayName": "...", ...}, {...}]`.

### Lines 30–36 — `/recommend/{item_id}`

```python
@app.get("/recommend/{item_id}")
def recommend(item_id: int, k: int = 6):
    try:
        recs = recommend_similar(item_id, df, embeddings, k=k)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return recs.to_dict(orient="records")
```
- Identical shape to `/onboard`, just calling `recommend_similar` instead — worth pointing out in an interview that these two endpoints are almost line-for-line the same *because* the underlying operation (cosine similarity + sort + top-k) really is the same mechanism with a different starting vector. The API layer mirrors that symmetry rather than hiding it.

### Lines 39–44 — `/image/{item_id}`

```python
@app.get("/image/{item_id}")
def image(item_id: int):
    row = df[df["id"] == item_id]
    if row.empty:
        raise HTTPException(404, "not found")
    return FileResponse(ROOT / row.iloc[0]["image_path"])
```
- No helper function in `pipeline.py` for this one — it's simple enough to inline: filter the DataFrame to the matching row, and if nothing matched (`row.empty`), 404.
- `row.iloc[0]["image_path"]` — `row` could in theory have more than one match (it won't, `id` is unique, but pandas doesn't know that), so `.iloc[0]` explicitly takes the first row before pulling out the `image_path` column value.
- `FileResponse(ROOT / ...)` — rebuilds the full absolute path (the stored path is relative to `ROOT`, exactly as saved back in `fetch_dataset`) and hands it to FastAPI, which streams the actual JPEG bytes back with the correct `Content-Type` header automatically.

---

## The one thing to say if asked "what would you change about this code"

Be ready to volunteer, unprompted, the things already flagged honestly in the
comments and docs rather than waiting to be caught:
- No automated tests — zero test coverage right now, a real gap for anything beyond a spike.
- `k=12` and `n_items=3000` are hardcoded constants, not swept/tuned (flagged in the docstring on purpose).
- The linear-scan similarity search in `recommend_similar`/`onboard_pick` is `O(n)` — fine at 3,000 items, would need a real vector index at catalog scale (see README → Production Scoping).
