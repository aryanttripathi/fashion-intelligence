# Fashion Intelligence — Day-0 Onboarding & Content Strategy Exploration

A deep-dive, not a shipped model: explores whether a lightweight "style archetype"
layer — built from nothing but product images — can make Day-0 onboarding feel
personalized instantly, and give Content a vocabulary for what's trending.

## Problem framing

New users land with zero signal. Standard onboarding asks demographic questions
(size, gender, categories) that say nothing about *taste*. A fashion app's edge is
visual: two "Women's Casual Tops" can be aesthetically opposite. If we can infer a
user's style archetype from one tap on a single appealing image, onboarding becomes
a taste quiz instead of a form — and the same embedding space tells Content which
archetypes are under-served.

**Core bet going in:** CLIP image embeddings cluster fashion items into visually
coherent "style archetypes" that are *more* than a restatement of catalog tags
(category, color) — i.e., clustering on pixels finds structure the metadata doesn't
already give us for free. **Partially right** — see [Findings](#findings): the
clusters mostly rediscover article type, but that's still a real, catalog-driven
onboarding primitive, just a narrower one than "style" implied.

## Data sources

Public, no auth required: [`ashraq/fashion-product-images-small`](https://huggingface.co/datasets/ashraq/fashion-product-images-small)
on Hugging Face — a mirror of the well-known Kaggle "Fashion Product Images"
dataset (~44k catalog items, each with a product photo + tags: gender,
masterCategory, subCategory, articleType, baseColour, season, usage,
productDisplayName).

Used as a stand-in for an early-stage startup's own catalog/upload data — same
shape (product photo + sparse tags), same constraint (no behavioral/engagement
data yet on Day 0). Sampled **3,000 items** for this exploration — see
[Production Scoping](#production-scoping) for scaling to the full catalog.

Why this one, not DeepFashion/Polyvore: no account/license gate, loads directly via
`datasets.load_dataset` in streaming mode, and the tag columns double as a *held-out
validation signal* for the unsupervised clusters (see Metric Framework) — most
public fashion sets have images but no attribute labels to check against.

## Approach

1. **Embed**: CLIP ViT-B/32 (`sentence-transformers`) on each product photo. CLIP's
   training objective (image ↔ natural-language caption) makes it pick up style
   dimensions — silhouette, pattern, color harmony, formality — that a plain
   classifier trained on the catalog's own tags would miss.
2. **Cluster**: KMeans, k=12, on raw CLIP embeddings.
3. **Name**: label each cluster by its dominant tag combo (e.g. "Casual Navy Blue
   Shirts") so Product/Content get something legible, not "cluster 7".
4. **Validate**: check cluster purity against tags CLIP never saw as labels
   (color/category/usage/gender) — high purity on an attribute the model wasn't
   fitted to is evidence the visual clusters aren't noise.
5. **Prototype**: an onboarding flow (`/archetypes` → pick a tile → `/onboard/{id}`
   returns a seeded feed) and a content-feed primitive (`/recommend/{item_id}` —
   nearest neighbors in embedding space), both served from one FastAPI app.

## Design decisions

- **KMeans over HDBSCAN**: fixed k gives a fixed, presentable set of onboarding
  tiles (Product needs a stable number of quiz options, not a variable count that
  changes every data refresh). Revisit if archetypes need to grow organically.
- **CLIP over a custom-trained embedding**: zero training data available Day 0;
  CLIP is pretrained and "good enough" to validate the bet before investing in a
  bespoke model.
- **k=12, n=3,000 fixed, not swept**: this is a feasibility spike, not a tuned
  model — see `src/pipeline.py` `ponytail:` comment. A real launch needs a
  silhouette/elbow sweep and a sample size driven by catalog size, not a constant.
- **One shared embedding space for onboarding *and* content**: the whole pitch is
  that archetype inference (onboarding) and item similarity (feed ranking) are the
  *same* nearest-neighbor mechanism over the *same* vectors — no separate
  recommender model to build and keep in sync later.

## Metric framework

**ML metrics** (computed in the notebook, see `outputs/`):
- *Silhouette score* — cluster cohesion/separation in embedding space.
- *Attribute purity* — for each cluster, the fraction matching its dominant tag, on
  attributes the clustering never saw (color, type, usage, gender). This is the
  real test of the core bet: purity meaningfully above random chance = CLIP found
  structure that lines up with (but isn't identical to) human-tagged style.
- *Retrieval quality* — for `/recommend`, do top-k neighbors share the queried
  item's category/color more often than a random item would? Proxy for "would a
  user find these actually similar."

**Product metrics** (what we'd instrument once this is live, not computable from a
static catalog):
- *Onboarding completion rate* — does a one-tap visual quiz beat a multi-field form
  (fewer drop-offs before first session)?
- *Time-to-first-save/like* — does archetype-seeded Day-0 feed shorten this vs. a
  generic trending feed?
- *Day-7/Day-30 retention lift*, segmented by inferred archetype — are some
  archetypes systematically under-engaged (a content-supply gap, not a user
  problem)?
- *Archetype coverage in content calendar* — does Content's publishing mix match
  where users actually cluster, or skew toward whatever's easiest to shoot?

## Findings

Run on 3,000 catalog items, CLIP ViT-B/32, KMeans k=12. Full walkthrough with plots in
[`notebooks/fashion_intelligence.ipynb`](notebooks/fashion_intelligence.ipynb).

- **Silhouette score 0.130** — clusters are real but not sharply separated; expected for
  12-way KMeans on 512-dim embeddings, not a red flag by itself.
- **Clusters align almost 1:1 with `articleType`** (purity 0.44 — and each cluster's samples
  are visibly one product family: kurtas, casual shoes, shirts, handbags, bras, heels,
  sunglasses, belts...). `usage` (0.80) and `gender` (0.73) purity are high too, but mostly
  *because* article type predicts them, not independent signal. **`baseColour` purity is low
  (0.24)** — close to what you'd see if color weren't a major clustering axis.
  - **Read**: raw CLIP embeddings over a mixed catalog cluster primarily by "what object is
    this," not "what's the aesthetic." A flat archetype layer like this is closer to a visual
    category browser than a taste profile.
- **Residual check — re-clustered within 3 of the largest single-category clusters** to see
  if color/style signal shows up once category is held fixed. Result was *mixed*, not a clean
  win: `baseColour` purity rose for shoes (0.24 → 0.41 — sub-clusters split cleanly into
  white-sole sneakers vs. black formal/casual shoes) but *fell* for kurtas (→0.16) and shirts
  (→0.20). Inspecting those sub-clusters: the "kurta" cluster's sub-groups are actually
  garment *subtype* (sarees/dupattas vs. tops vs. night suits), and the "shirt" cluster's
  sub-groups mix in sweatshirts — CLIP is clustering by **silhouette**, again, at the second
  level too, not color.
  - **Revised read**: CLIP embeddings on this catalog encode shape/silhouette strongly at
    every granularity; color is a weak, inconsistent axis throughout — not just a top-level
    confound that disappears once you condition on category. Shoes are the exception because
    a shoe photo's dominant visual variance genuinely is color/material, not silhouette.
- **Product implication**: don't position this as a general "style/color" quiz — position it
  as a **silhouette/garment-family tile picker**, which is honestly still useful for Day-0 (it's
  a much richer first tap than a text category list, and it's catalog-driven so it updates
  itself as inventory changes). A color-based *second* tile is worth testing specifically for
  low-silhouette-variance categories (shoes, bags, watches, sunglasses) where it clearly adds
  signal — a targeted, testable call, not a blanket two-level design across the whole catalog.
- **Onboarding/recommend prototype works end-to-end** on the same embedding space (see
  notebook §5): picking an archetype tile seeds a coherent feed; item-to-item "more like this"
  returns visually/tag-consistent neighbors.

## Functional implementation

- `src/pipeline.py` — end-to-end: fetch → embed → cluster → name → validate → save
  artifacts.
- `notebooks/fashion_intelligence.ipynb` — the same pipeline, narrated, with plots
  (UMAP projection, cluster composition, archetype gallery).
- `src/api.py` — FastAPI prototype: `GET /archetypes`, `GET /onboard/{cluster_id}`,
  `GET /recommend/{item_id}`, `GET /image/{item_id}`.

### How to run

```bash
cd fashion-intelligence
python3 src/pipeline.py          # fetches data, embeds, clusters, saves artifacts/
jupyter notebook notebooks/fashion_intelligence.ipynb   # narrated walkthrough + plots
uvicorn src.api:app --reload --app-dir src               # serves the prototype API
```

## Production scoping

What changes going from this spike to real scale:

- **Embedding pipeline**: batch job (e.g. on catalog ingestion / nightly) computing
  CLIP embeddings for new items; cache by item id, never recompute unchanged items.
- **Vector index**: swap the in-memory cosine-similarity scan (`numpy`, fine for
  3k items) for a proper ANN index (pgvector, Pinecone, FAISS) once catalog size
  makes a linear scan too slow.
- **User embedding, not just item embedding**: a user's "style vector" = running
  average (or small learned aggregator) of embeddings of items they engaged with —
  this is what actually powers post-Day-0 personalization, onboarding is just the
  cold-start seed for it.
- **Archetype re-fit cadence**: re-cluster periodically (e.g. monthly) as the
  catalog grows/shifts; version archetype IDs so historical analytics don't break
  when cluster 7 stops meaning the same thing.
- **A/B framework**: ship the archetype-quiz onboarding as a flag against the
  current flow; measure the product metrics above before full rollout.
- **Monitoring**: embedding/cluster drift (are archetypes still well-separated as
  the catalog grows?), silhouette score over time as an alarm signal, not just a
  one-time number.
- **Cost**: CLIP inference is the dominant cost — batch it, cache aggressively,
  consider a distilled/smaller CLIP variant once validated at scale.
