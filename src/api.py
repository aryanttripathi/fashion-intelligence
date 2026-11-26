"""
FastAPI app: serves the onboarding/recommend prototype (archetypes, onboard,
recommend, image) AND a demo console at "/" that can run the pipeline steps
live, stream logs, and reset the generated data -- so the whole spike can be
driven from a browser instead of the terminal.

Not production infra: see README's Production Scoping section for what that
upgrade actually looks like.
"""
import shutil
import threading
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # plot_umap runs on a background thread; GUI backends (macosx) are main-thread-only

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

import pipeline

STATIC_DIR = Path(__file__).resolve().parent / "static"
TMP_EMBEDDINGS = pipeline.DATA_DIR / "_embeddings_tmp.npy"

app = FastAPI(title="Fashion Intelligence API")

# ---------------------------------------------------------------------------
# Lazy-loaded serving state. The pipeline may not have been run yet (fresh
# clone, or just hit Reset), so we never assume artifacts exist at import time.
# ---------------------------------------------------------------------------
_state = {"df": None, "embeddings": None, "labels": None, "archetypes": None, "loaded": False}


def _ensure_loaded(force: bool = False):
    if _state["loaded"] and not force:
        return
    if not pipeline.ARTIFACTS.exists():
        raise FileNotFoundError("Pipeline hasn't been run yet -- click 'Run Full Pipeline' first.")
    df, embeddings, labels, archetypes = pipeline.load_artifacts()
    _state.update(df=df, embeddings=embeddings, labels=labels, archetypes=archetypes, loaded=True)


# ---------------------------------------------------------------------------
# Demo runner: executes pipeline steps on a background thread so the server
# stays responsive, logs each step for the browser to poll, one job at a time.
# ---------------------------------------------------------------------------
_demo_lock = threading.Lock()
_demo_status = {"running": False, "error": None}
_demo_logs: list[str] = []


def _log(msg: str):
    _demo_logs.append(f"[{time.strftime('%H:%M:%S')}] {msg}")


def _do_fetch(n_items: int) -> pd.DataFrame:
    _log(f"Fetching {n_items} items from ashraq/fashion-product-images-small (HF, streaming)...")
    df = pipeline.fetch_dataset(n_items)
    _log(f"Fetched {len(df)} items with photos saved to data/images/.")
    return df


def _do_embed(df: pd.DataFrame):
    _log("Loading CLIP ViT-B/32 and embedding images (this is the slow step)...")
    embeddings = pipeline.embed_images(df)
    import numpy as np
    np.save(TMP_EMBEDDINGS, embeddings)
    _log(f"Embedded {len(df)} images -> {embeddings.shape[1]}-dim vectors.")
    return embeddings


def _do_cluster(df: pd.DataFrame, embeddings):
    _log(f"Clustering into {pipeline.N_CLUSTERS} groups (KMeans)...")
    labels, _km, sil = pipeline.cluster_embeddings(embeddings)
    _log(f"Done. Silhouette score: {sil:.3f}")
    archetypes = pipeline.name_archetypes(df, labels)
    for cid, a in sorted(archetypes.items(), key=lambda kv: int(kv[0])):
        _log(f"  archetype {cid}: {a['label']} (n={a['size']})")
    for attr in ["baseColour", "articleType", "usage", "gender"]:
        purity = pipeline.purity_against(df, labels, attr)
        _log(f"  purity vs {attr}: {purity:.3f}")
    pipeline.save_artifacts(df, embeddings, labels, archetypes)
    _log("Saved artifacts.npz / metadata.parquet / archetypes.json.")
    if TMP_EMBEDDINGS.exists():
        TMP_EMBEDDINGS.unlink()
    pipeline.OUTPUTS.mkdir(exist_ok=True)
    pipeline.plot_umap(embeddings, df.assign(cluster=labels), archetypes,
                        save_path=pipeline.OUTPUTS / "umap_clusters.png")
    _log("Saved UMAP plot to outputs/umap_clusters.png.")
    _ensure_loaded(force=True)
    _log("Reloaded into memory -- /archetypes, /onboard, /recommend are live.")


def _run_step(step: str, n_items: int):
    try:
        if step == "fetch":
            _do_fetch(n_items)
        elif step == "embed":
            if not pipeline.META_PARQUET.exists():
                raise RuntimeError("No metadata.parquet yet -- run 'Fetch Dataset' first.")
            df = pd.read_parquet(pipeline.META_PARQUET)
            _do_embed(df)
        elif step == "cluster":
            if not pipeline.META_PARQUET.exists() or not TMP_EMBEDDINGS.exists():
                raise RuntimeError("No embeddings yet -- run 'Fetch Dataset' then 'Embed Images' first.")
            import numpy as np
            df = pd.read_parquet(pipeline.META_PARQUET)
            embeddings = np.load(TMP_EMBEDDINGS)
            _do_cluster(df, embeddings)
        elif step == "full":
            df = _do_fetch(n_items)
            embeddings = _do_embed(df)
            _do_cluster(df, embeddings)
        else:
            raise RuntimeError(f"unknown step: {step}")
        _log("Step complete.")
    except Exception as e:
        _demo_status["error"] = str(e)
        _log(f"ERROR: {e}")
    finally:
        _demo_status["running"] = False


@app.post("/demo/run")
def demo_run(step: str, n_items: int = pipeline.N_ITEMS):
    if step not in ("fetch", "embed", "cluster", "full"):
        raise HTTPException(400, "step must be one of: fetch, embed, cluster, full")
    if not _demo_lock.acquire(blocking=False):
        raise HTTPException(409, "A step is already running.")
    try:
        if step in ("fetch", "full"):
            _demo_logs.clear()
        _demo_status["running"] = True
        _demo_status["error"] = None
        threading.Thread(target=_run_step, args=(step, n_items), daemon=True).start()
        return {"status": "started", "step": step}
    finally:
        _demo_lock.release()


@app.get("/demo/logs")
def demo_logs(since: int = 0):
    return {
        "logs": _demo_logs[since:],
        "total": len(_demo_logs),
        "running": _demo_status["running"],
        "error": _demo_status["error"],
    }


@app.post("/demo/reset")
def demo_reset():
    if _demo_status["running"]:
        raise HTTPException(409, "A step is running -- wait for it to finish first.")
    shutil.rmtree(pipeline.IMG_DIR, ignore_errors=True)
    for f in [pipeline.ARTIFACTS, pipeline.META_PARQUET, pipeline.DATA_DIR / "archetypes.json",
              TMP_EMBEDDINGS, pipeline.OUTPUTS / "umap_clusters.png"]:
        f.unlink(missing_ok=True)
    _state.update(df=None, embeddings=None, labels=None, archetypes=None, loaded=False)
    _demo_logs.clear()
    _demo_status.update(running=False, error=None)
    _log("Reset complete -- all generated data cleared.")
    return {"status": "reset"}


@app.get("/")
def demo_page():
    return FileResponse(STATIC_DIR / "demo.html")


# ---------------------------------------------------------------------------
# Prototype endpoints (archetypes / onboard / recommend / image)
# ---------------------------------------------------------------------------
@app.get("/archetypes")
def get_archetypes():
    """Day-0 quiz tiles: one representative style-archetype per cluster."""
    try:
        _ensure_loaded()
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    return _state["archetypes"]


@app.get("/items")
def list_items(offset: int = 0, limit: int = 60, cluster: int | None = None):
    """Paginated browse over the whole catalog, optionally filtered to one
    archetype -- so the UI isn't limited to the 6-12 items onboard/recommend
    return at a time."""
    try:
        _ensure_loaded()
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    df = _state["df"]
    if cluster is not None:
        df = df[df["cluster"] == cluster]
    total = len(df)
    page = df.iloc[offset: offset + limit]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "items": page[["id", "productDisplayName", "baseColour", "articleType", "cluster"]].to_dict(orient="records"),
    }


@app.get("/onboard/{cluster_id}")
def onboard(cluster_id: int, k: int = 6):
    try:
        _ensure_loaded()
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    try:
        recs = pipeline.onboard_pick(cluster_id, _state["df"], _state["embeddings"], k=k)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return recs.to_dict(orient="records")


@app.get("/recommend/{item_id}")
def recommend(item_id: int, k: int = 6):
    try:
        _ensure_loaded()
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    try:
        recs = pipeline.recommend_similar(item_id, _state["df"], _state["embeddings"], k=k)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return recs.to_dict(orient="records")


@app.get("/image/{item_id}")
def image(item_id: int):
    try:
        _ensure_loaded()
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    df = _state["df"]
    row = df[df["id"] == item_id]
    if row.empty:
        raise HTTPException(404, "not found")
    return FileResponse(pipeline.ROOT / row.iloc[0]["image_path"])
