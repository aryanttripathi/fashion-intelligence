"""
Fashion Intelligence pipeline: pull a public fashion catalog, embed images with CLIP,
cluster into visual "style archetypes", and expose a recommend/onboard function.

ponytail: style-archetype count (N_CLUSTERS) and sample size (N_ITEMS) are fixed
constants, not tuned via elbow/silhouette search. Good enough for a Day-0
exploration; revisit with a proper k-sweep before shipping to production.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMG_DIR = DATA_DIR / "images"
ARTIFACTS = DATA_DIR / "artifacts.npz"
META_PARQUET = DATA_DIR / "metadata.parquet"

N_ITEMS = 3000
N_CLUSTERS = 12
SEED = 42


def fetch_dataset(n_items: int = N_ITEMS) -> pd.DataFrame:
    """Pull n_items from the public ashraq/fashion-product-images-small HF dataset,
    save thumbnails to disk, return metadata DataFrame."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("ashraq/fashion-product-images-small", split="train", streaming=True)
    rows = []
    for i, row in enumerate(ds):
        if i >= n_items:
            break
        img: Image.Image = row["image"].convert("RGB")
        img.thumbnail((224, 224))
        path = IMG_DIR / f"{row['id']}.jpg"
        img.save(path, "JPEG", quality=85)
        rows.append({
            "id": row["id"],
            "gender": row["gender"],
            "masterCategory": row["masterCategory"],
            "subCategory": row["subCategory"],
            "articleType": row["articleType"],
            "baseColour": row["baseColour"],
            "season": row["season"],
            "usage": row["usage"],
            "productDisplayName": row["productDisplayName"],
            "image_path": str(path.relative_to(ROOT)),
        })
    df = pd.DataFrame(rows).dropna(subset=["baseColour", "usage"]).reset_index(drop=True)
    df.to_parquet(META_PARQUET)
    return df


def embed_images(df: pd.DataFrame) -> np.ndarray:
    """CLIP ViT-B/32 image embeddings. Captures silhouette/color/pattern, not just
    tagged attributes -- that's the point: structure CLIP finds unsupervised is the
    signal we don't already have in the metadata columns."""
    model = SentenceTransformer("clip-ViT-B-32")
    images = []
    for p in df["image_path"]:
        with Image.open(ROOT / p) as img:
            images.append(img.convert("RGB"))  # forces pixel data to load before the file handle closes
    embeddings = model.encode(images, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


def cluster_embeddings(embeddings: np.ndarray, k: int = N_CLUSTERS):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = km.fit_predict(embeddings)
    sil = silhouette_score(embeddings, labels)
    return labels, km, sil


def name_archetypes(df: pd.DataFrame, labels: np.ndarray) -> dict:
    """Name each cluster from its dominant metadata attributes -- turns an opaque
    cluster id into something Content/Product can act on."""
    df = df.copy()
    df["cluster"] = labels
    archetypes = {}
    for c in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == c]
        top_color = sub["baseColour"].mode().iat[0]
        top_type = sub["articleType"].mode().iat[0]
        top_usage = sub["usage"].mode().iat[0]
        top_gender = sub["gender"].mode().iat[0]
        archetypes[int(c)] = {
            "label": f"{top_usage} {top_color} {top_type}".title(),
            "size": int(len(sub)),
            "dominant_colour": top_color,
            "dominant_type": top_type,
            "dominant_usage": top_usage,
            "dominant_gender": top_gender,
            "sample_ids": sub["id"].head(6).tolist(),
        }
    return archetypes


def purity_against(df: pd.DataFrame, labels: np.ndarray, attr: str) -> float:
    """Weighted-mode purity: for each cluster, what fraction of items share the
    cluster's dominant value of `attr`? Proxy for 'do visual clusters line up with a
    tagged attribute we didn't train on'."""
    df = df.copy()
    df["cluster"] = labels
    total, correct = 0, 0
    for _, sub in df.groupby("cluster"):
        mode_val = sub[attr].mode().iat[0]
        correct += (sub[attr] == mode_val).sum()
        total += len(sub)
    return correct / total


def save_artifacts(df: pd.DataFrame, embeddings: np.ndarray, labels: np.ndarray, archetypes: dict):
    np.savez(ARTIFACTS, embeddings=embeddings, labels=labels)
    df_out = df.copy()
    df_out["cluster"] = labels
    df_out.to_parquet(META_PARQUET)
    with open(DATA_DIR / "archetypes.json", "w") as f:
        json.dump(archetypes, f, indent=2)


def load_artifacts():
    arr = np.load(ARTIFACTS)
    df = pd.read_parquet(META_PARQUET)
    with open(DATA_DIR / "archetypes.json") as f:
        archetypes = json.load(f)
    return df, arr["embeddings"], arr["labels"], archetypes


def recommend_similar(item_id: int, df: pd.DataFrame, embeddings: np.ndarray, k: int = 6):
    """Nearest-neighbor recs in CLIP embedding space -- same mechanism onboarding
    and content-feed ranking would both call."""
    idx = df.index[df["id"] == item_id]
    if len(idx) == 0:
        raise KeyError(f"item_id {item_id} not found")
    idx = idx[0]
    vec = embeddings[idx]
    sims = embeddings @ vec / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(vec) + 1e-9)
    order = np.argsort(-sims)
    order = order[order != idx][:k]
    return df.iloc[order][["id", "productDisplayName", "baseColour", "articleType", "cluster", "image_path"]]


def onboard_pick(cluster_id: int, df: pd.DataFrame, embeddings: np.ndarray, k: int = 6):
    """Day-0 onboarding step: user picked a style-archetype tile -> return a feed
    seeded from that cluster's centroid neighborhood."""
    sub = df[df["cluster"] == cluster_id]
    if sub.empty:
        raise KeyError(f"cluster {cluster_id} not found")
    sub_idx = sub.index.to_numpy()
    centroid = embeddings[sub_idx].mean(axis=0)
    sims = embeddings[sub_idx] @ centroid / (
        np.linalg.norm(embeddings[sub_idx], axis=1) * np.linalg.norm(centroid) + 1e-9
    )
    order = sub_idx[np.argsort(-sims)][:k]
    return df.loc[order][["id", "productDisplayName", "baseColour", "articleType", "cluster", "image_path"]]


def plot_umap(embeddings: np.ndarray, df: pd.DataFrame, archetypes: dict, save_path: Path = None):
    """2D UMAP projection of CLIP embeddings, colored by cluster -- the one plot
    that shows whether 'style archetype' clusters are visually separated or mush."""
    import matplotlib.pyplot as plt
    import umap

    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED)
    coords = reducer.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap("tab20")
    for c in sorted(archetypes.keys()):
        c_int = int(c)
        mask = df["cluster"] == c_int
        ax.scatter(coords[mask, 0], coords[mask, 1], s=6, color=cmap(c_int % 20),
                   label=f"{c}: {archetypes[c]['label']}", alpha=0.6)
    ax.set_title("Style archetypes in CLIP embedding space (UMAP projection)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, markerscale=2)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig, coords


if __name__ == "__main__":
    print("fetching dataset...")
    df = fetch_dataset()
    print(f"{len(df)} items")
    print("embedding...")
    embeddings = embed_images(df)
    print("clustering...")
    labels, km, sil = cluster_embeddings(embeddings)
    print(f"silhouette={sil:.3f}")
    archetypes = name_archetypes(df, labels)
    for c, a in archetypes.items():
        print(c, a["label"], a["size"])
    for attr in ["baseColour", "articleType", "usage", "gender"]:
        print(attr, "purity:", round(purity_against(df, labels, attr), 3))
    save_artifacts(df, embeddings, labels, archetypes)
    print("saved artifacts.")
    OUTPUTS.mkdir(exist_ok=True)
    plot_umap(embeddings, df.assign(cluster=labels), archetypes, save_path=OUTPUTS / "umap_clusters.png")
    print("saved umap plot.")
