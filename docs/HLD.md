# High-Level Design — Fashion Intelligence Spike

## 1. The question, restated

The brief asks for a research spike, not a shippable model: use a "Fashion
Intelligence" ML layer to reshape Day-0 onboarding and give Content/Product teams
a vocabulary for social fashion patterns. Deliverables are a notebook/API
prototype + a README that a non-technical stakeholder can act on, covering
problem framing, data sourcing, pattern analysis, metrics, implementation, and
production scoping.

The hard part isn't the ML — it's that there's **no internal data on Day 0**.
Everything has to work from a cold start: no behavioral signal, no labeled
"style" taxonomy, possibly no budget to train anything from scratch.

## 2. Mental model used to start

Before touching code, the questions that shaped every later decision:

1. **What's the riskiest assumption, and how do I test it cheaply?**
   The core bet a "Fashion Intelligence" layer rests on: *product photos alone
   contain enough signal to infer a meaningful style grouping, without any
   behavioral data.* If that's false, the whole onboarding idea collapses back
   to a plain category picker. So the spike is designed to **falsify or support
   that one bet first**, not to build a polished feature.
2. **What does "early-stage startup" actually constrain?** No internal data →
   use public data that mimics the real shape of the problem (product photo +
   sparse tags), not a convenient but unrealistic dataset (e.g. a fully
   human-labeled style dataset, which no early-stage catalog has).
3. **Where can I get a free reality check?** Unsupervised clustering produces
   *something* no matter what — the only way to know if it's signal or noise is
   to validate against data the model never saw. The catalog's own tags
   (color, article type, usage, gender) become a proxy ground truth, purely
   because they happen to exist in this public dataset and *wouldn't* exist as
   training labels in a real early-stage pipeline.
4. **Budget the ambition.** 2–3 days, tight scope: one embedding model (don't
   train one), one clustering pass (don't build an ensemble), one validated
   finding reported honestly (don't chase a clean story if the data doesn't
   support it).
5. **Write for two audiences at once.** Product/Content need the plain-language
   translation; a technical reviewer needs the metrics and the code. The README
   and this doc set are written for the first audience; the notebook/code are
   for the second.

## 3. What we picked, and why

| Decision | Why |
|---|---|
| **Data**: `ashraq/fashion-product-images-small` (HF mirror of the Kaggle Fashion Product Images set) | No auth gate, loads directly via `datasets.load_dataset`, and — critically — ships with tags (color/category/usage/gender) that double as a held-out validation signal. Most public fashion sets have photos but no attributes to check against. |
| **Embedding**: CLIP ViT-B/32 via `sentence-transformers` | Pretrained — zero training data needed on Day 0. Captures visual semantics (shape, pattern, color) beyond what a classifier trained on the catalog's own tags would give you "for free." Runs fine on CPU for a spike of this size. |
| **Clustering**: KMeans, fixed k=12 | Onboarding needs a *fixed, presentable* number of quiz tiles — a variable cluster count (e.g. HDBSCAN) would change every data refresh. Documented as a shortcut, not a tuned choice (see `pipeline.py`'s `ponytail:` comment) — a real launch needs a silhouette/elbow sweep. |
| **Validation**: purity against tags the clustering never saw + silhouette score | The only way to know unsupervised structure isn't noise. We don't get to claim "style archetypes" just because KMeans produced 12 groups. |
| **One embedding space for both onboarding *and* recommendations** | Archetype inference (which tile a user picks) and item similarity (feed ranking) are the *same* nearest-neighbor operation over the *same* vectors. One bet, two product surfaces, no second model to build or keep in sync. |
| **Report the negative result** | Clusters turned out to track article type far more than color. Instead of reframing the experiment to hide that, the finding is reported directly and the product pitch is adjusted to match what's actually true (see README → Findings). This is the "intuitive approach to finding signal in an early-stage environment" the brief asks for — it includes knowing when the first hypothesis was wrong. |

## 4. Architecture

Three stages share one artifact store: an **offline pipeline** that does the
expensive work once, a **serving layer** (FastAPI) that reads the saved
artifacts and answers requests cheaply, and a **notebook** that narrates the
same artifacts for human review. Nothing in Serving or Analysis re-computes
embeddings — that's the whole point of separating "batch" from "online."

```mermaid
flowchart LR
    subgraph Offline["Offline Pipeline — src/pipeline.py (run once / on refresh)"]
        A["HF Dataset<br/>ashraq/fashion-product-images-small"] -->|fetch_dataset| B["3,000 product photos + tags"]
        B -->|"embed_images<br/>(CLIP ViT-B/32)"| C["512-dim embeddings"]
        C -->|"cluster_embeddings<br/>(KMeans k=12)"| D["Cluster labels"]
        D -->|name_archetypes| E["archetypes.json<br/>(human-readable labels)"]
        D -->|purity_against| F["Validation metrics<br/>(silhouette, purity)"]
        C --> G[("artifacts.npz<br/>embeddings + labels")]
        D --> G
        B --> H[("metadata.parquet<br/>tags + cluster id")]
    end

    subgraph Online["Serving — src/api.py (FastAPI, loads artifacts at startup)"]
        G --> I[load_artifacts]
        H --> I
        E --> I
        I --> J["GET /archetypes<br/>onboarding quiz tiles"]
        I --> K["GET /onboard/{cluster_id}<br/>seeded Day-0 feed"]
        I --> L["GET /recommend/{item_id}<br/>'more like this'"]
        I --> M["GET /image/{id}<br/>static product photo"]
    end

    subgraph Analysis["notebooks/fashion_intelligence.ipynb"]
        G -.->|load_artifacts| N["Narrated walkthrough:<br/>archetype gallery, UMAP plot,<br/>purity tables, sub-cluster experiment"]
        H -.-> N
    end
```

## 5. Request flow (how a user actually experiences this)

```mermaid
sequenceDiagram
    participant U as New user (Day 0)
    participant APP as App (onboarding UI)
    participant API as FastAPI (src/api.py)
    participant ART as In-memory artifacts

    U->>APP: Opens app for the first time
    APP->>API: GET /archetypes
    API->>ART: read archetypes.json
    ART-->>API: 12 archetype tiles (label + sample photo)
    API-->>APP: tiles
    APP-->>U: Visual quiz — pick the tile that looks like you

    U->>APP: Taps tile (cluster_id = 5)
    APP->>API: GET /onboard/5
    API->>ART: onboard_pick(5, df, embeddings)
    ART-->>API: top-k items nearest the cluster centroid
    API-->>APP: seeded feed
    APP-->>U: Day-0 feed, pre-biased toward the chosen archetype

    U->>APP: Likes an item (item_id = X)
    APP->>API: GET /recommend/X
    API->>ART: recommend_similar(X, df, embeddings)
    ART-->>API: nearest neighbors in CLIP embedding space
    API-->>APP: "more like this"
```

## 6. What's deliberately out of scope here

See the README's **Production Scoping** section for the full list (vector
index at catalog scale, per-user embedding aggregation, re-fit cadence, A/B
framework, drift monitoring, cost). This doc is the architecture of the
*spike*, not of the eventual production system — conflating the two would
misrepresent how far 3,000 items and a fixed k=12 actually generalize.
