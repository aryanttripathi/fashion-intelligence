# Interview Prep — likely questions, why they'd ask, and how to answer

Organized by theme. Each entry: **the question**, **why an interviewer asks
it** (what they're actually probing for), **how to answer** using this
project, and **alternatives/related concepts** worth name-dropping to show
range.

---

## Theme 1: Why this approach at all

### Q: "Why clustering, and not a supervised model?"
- **Why asked**: tests whether you understand the difference between
  supervised and unsupervised learning, and whether you picked a technique
  that matched the actual constraint (no labels) rather than reaching for
  whatever's trendy.
- **Answer**: supervised learning needs labeled examples of the thing you're
  predicting ("this user likes streetwear"). On Day 0 there's no such label —
  no behavioral data exists yet. Clustering is unsupervised: it finds
  structure in the data itself, no labels required. That's the only category
  of technique that's even possible to use with zero user data.
- **Alternatives to mention**: HDBSCAN / DBSCAN (density-based clustering —
  don't require picking `k` up front, can mark outliers as noise instead of
  forcing them into a cluster); hierarchical clustering (builds a tree of
  clusters at every granularity, useful if you want "zoom in/out" archetypes
  instead of one fixed level); Gaussian Mixture Models (soft clustering — an
  item gets a probability of belonging to *each* cluster, instead of one hard
  assignment, which might suit fashion better since an item can genuinely be
  "a bit of both").

### Q: "Why KMeans specifically, not one of those?"
- **Why asked**: checks if you know KMeans' tradeoffs, not just its name.
- **Answer**: needed a **fixed, presentable** number of onboarding tiles —
  KMeans is the standard way to force a fixed `k`. HDBSCAN would've been more
  "correct" about whether clean clusters even exist, but it produces a
  variable number of clusters depending on the data, which doesn't map well
  to a stable quiz UI.
- **Honest caveat to volunteer**: KMeans assumes clusters are roughly
  spherical/similar-sized and sensitive to the initial random placement —
  mitigated here with `n_init=10` (10 random restarts, keep the best) and a
  fixed seed for reproducibility, but not swept across different `k` values.

### Q: "How did you pick k=12? Why not 8, or 20?"
- **Why asked**: this is the question that catches people who didn't actually
  think about it — a great chance to be upfront.
- **Answer**: didn't tune it — picked 12 as a reasonable number of onboarding
  quiz tiles, documented explicitly as a shortcut in the code
  (`pipeline.py`'s docstring). The correct way: run KMeans at several `k`
  values, plot the **elbow method** (inertia vs. k, look for where it stops
  dropping fast) or sweep silhouette score, pick where quality plateaus.
  Didn't do it because the spike was time-boxed and k's *product* constraint
  (how many tiles fit a UI) mattered more than finding a mathematically
  optimal k for this particular dataset slice.

---

## Theme 2: Embeddings and CLIP

### Q: "What is an embedding, and why did you use CLIP instead of training your own model?"
- **Why asked**: fundamental ML literacy check, plus — did you understand *why* pretrained made sense for this specific situation (no training data)?
- **Answer**: an embedding is a fixed-length vector of numbers that represents
  an image's content such that visually/semantically similar images get
  numerically close vectors. Training a good embedding model from scratch
  needs a large labeled or paired dataset and real compute budget — neither
  exists on Day 0 of a startup. CLIP is pretrained on hundreds of millions of
  image-caption pairs already, so it comes with a general sense of visual
  concepts for free. Using it as-is (no fine-tuning) gets a working signal
  immediately, which is the right tradeoff for a feasibility spike.

### Q: "What are the downsides of using CLIP off-the-shelf instead of fine-tuning it on fashion data?"
- **Why asked**: tests whether you understand pretrained-vs-fine-tuned
  tradeoffs, not just that pretrained models exist.
- **Answer**: CLIP was trained on general internet images/captions, not
  fashion specifically — it may not capture fashion-specific nuance (e.g.
  subtle differences in cut, fabric texture, designer "hand") as well as a
  model fine-tuned on fashion data would. Once there's enough internal data
  (user engagement, purchase history, even just a labeled style taxonomy),
  fine-tuning CLIP's image encoder — or training a smaller adapter layer on
  top of frozen CLIP features — would likely sharpen the fashion-specific
  signal. That's a natural next iteration, not something to do on Day 0 with
  no data to fine-tune on.

### Q: "Why CLIP and not a plain image classifier like ResNet, or a vision transformer trained on ImageNet?"
- **Why asked**: tests breadth — do you know there's more than one way to turn an image into a vector?
- **Answer**: ImageNet-trained models (ResNet, ViT) learn to distinguish
  1,000 object categories — their internal features are optimized for "what
  object is this" classification accuracy, not for a general notion of visual
  *similarity* or *style*. CLIP's training objective is explicitly about
  matching images to free-text descriptions, which pushes its embedding space
  toward capturing descriptive concepts (color, pattern, style words) in a
  way an ImageNet classifier's features aren't directly optimized for. Also
  practically: CLIP embeddings are a known-good default for "give me a
  general-purpose semantic image vector," which is exactly the ambiguous,
  not-yet-defined task here.

### Q: "Your embeddings are 512-dimensional. What does that number mean, and does it matter?"
- **Why asked**: checks you're not just calling library functions without
  understanding what comes out.
- **Answer**: each image becomes a list of 512 floating-point numbers — the
  size is fixed by the CLIP ViT-B/32 architecture's design, not something we
  chose. It matters because: (1) it's the dimensionality every downstream
  calculation operates on (cosine similarity, clustering all happen in
  512-D), (2) higher-dimensional spaces are more expensive to search/cluster
  at scale — a bigger model (ViT-L) gives richer, higher-dim embeddings at
  higher compute cost, which is a real accuracy-vs-latency/cost tradeoff to
  make deliberately, not accidentally.

---

## Theme 3: Validating an unsupervised result (the heart of this project)

### Q: "How do you know your clusters are actually meaningful and not just an artifact of the algorithm?"
- **Why asked**: THE key question for any unsupervised-learning project —
  separates people who understand validation from people who just ran
  `.fit()` and trusted the output.
- **Answer**: two separate checks. (1) **Silhouette score** — a purely
  geometric measure of whether points are closer to their own cluster's
  center than to other clusters' centers; ours was 0.130, modest but
  real. (2) **Purity against held-out tags** — the catalog happened to come
  with tags (color, article type, usage, gender) that the clustering *never
  saw*; checking whether clusters line up with those tags is the actual
  validity test, because random noise wouldn't correlate with anything. We
  got high purity on article type (0.44) and usage (0.80), low on color
  (0.24) — a real, structured, if not uniformly surprising, result.

### Q: "Your clusters basically just rediscovered the article-type tag. Doesn't that mean your approach failed?"
- **Why asked**: tests intellectual honesty under pushback — a genuinely hard
  question an interviewer might press on specifically because the README
  admits this.
- **Answer**: it means the *initial framing* ("style archetypes" = a
  color/pattern taste profile) was too ambitious for what raw CLIP embeddings
  over a mixed catalog actually deliver. It does **not** mean clustering
  found nothing — it found a real, validated signal, just a narrower one
  (visual category/silhouette) than originally hoped. Ran a follow-up
  experiment specifically to test whether that was a top-level artifact: clustered
  *within* single-category clusters to see if color signal would surface once
  category was held fixed. Result was mixed (color signal did emerge for
  shoes, not for kurtas/shirts) — which is more informative than either a
  clean win or a clean failure would've been, and it directly reshaped the
  product recommendation (silhouette tile-picker, with a color-based second
  tile only for categories where it's shown to help).

### Q: "What's the difference between silhouette score and purity? Why do you need both?"
- **Why asked**: checks you're not treating metrics as interchangeable boxes to check.
- **Answer**: silhouette score only looks at *geometry* — are clusters tight
  and separated in embedding space — and says nothing about whether that
  geometric structure corresponds to anything a human would call meaningful.
  Purity checks *semantic* alignment against real-world tags. A clustering
  could have great silhouette score and terrible purity (tight, clean
  clusters that are meaningless noise correlated with nothing real) — you
  need both, one for "is the shape good" and one for "does the shape mean
  anything."

### Q: "Purity against a known tag sounds like you're grading unsupervised learning with supervised labels. Isn't that contradictory?"
- **Why asked**: a sharper version of the above, tests if you understand *why*
  this isn't actually a contradiction.
- **Answer**: the clustering algorithm itself never used those tags as input
  or as a training signal — it only ever saw raw pixels. The tags are used
  *after the fact*, purely as an evaluation tool, the same way you'd use a
  held-out test set to evaluate a supervised model without letting it train
  on that set. It's not contradictory; it's the standard pattern for
  validating unsupervised output when you happen to have *some* side
  information, even if that information wasn't the training target.

---

## Theme 4: The recommendation/onboarding mechanism

### Q: "Walk me through how `/recommend/{item_id}` actually computes similarity."
- **Why asked**: can you explain your own code's math, not just that it works.
- **Answer**: pulls the query item's 512-number embedding, computes the
  cosine similarity (dot product normalized by vector lengths) against every
  other item's embedding in one vectorized numpy operation, sorts descending,
  drops the query item itself, returns the top k. See
  [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md) for the line-by-line version.

### Q: "Why cosine similarity and not Euclidean distance?"
- **Why asked**: standard ML-fundamentals question; tests if you know there's
  a choice here at all.
- **Answer**: cosine similarity measures the *angle* between two vectors,
  ignoring their magnitude — appropriate when what matters is *direction*
  in embedding space (which concepts an embedding leans toward), not how
  "large" the vector happens to be. CLIP embeddings' useful signal lives in
  direction, which is also why CLIP itself is typically trained and compared
  using cosine similarity. Euclidean distance would additionally penalize
  magnitude differences that may not carry real meaning here.

### Q: "Your system only works for items already in the catalog. How would you recommend something to a brand-new user who hasn't picked anything yet?"
- **Why asked**: this is the classic "cold start problem" — tests whether you know the term and the real solution, not just this spike's workaround.
- **Answer**: that's exactly what the onboarding quiz step solves — a brand
  new user has no history, so instead of needing a personalized vector built
  from behavior, they pick one archetype tile, and we use *that cluster's
  centroid* as a stand-in starting vector. It's a deliberate, minimal
  cold-start solution: one tap of signal instead of zero. Longer-term (see
  README → Production Scoping), a real user embedding would be built as a
  running average (or small learned aggregator) of the embeddings of
  everything they engage with over time — the onboarding pick is just the
  seed for that running average, not the final personalization mechanism.

### Q: "This does a brute-force comparison against every item. What happens when the catalog has a million items?"
- **Why asked**: scaling / systems-design literacy — can you reason past the happy path of a 3,000-item spike?
- **Answer**: the current approach is `O(n)` per query — fine at 3,000 items (a few milliseconds), would become a real bottleneck at catalog scale. The fix is an **approximate nearest neighbor (ANN) index** — FAISS, pgvector, Pinecone, or similar — built once over the embeddings, queried in roughly logarithmic time instead of scanning everything. Covered explicitly in README → Production Scoping as the first thing that has to change.

---

## Theme 5: Metrics and product thinking

### Q: "How would you know if this feature actually worked, once it's live?"
- **Why asked**: can you connect an ML artifact to a real product outcome, not just model metrics?
- **Answer**: split deliberately into two tiers in the README. ML metrics
  (silhouette, purity, retrieval quality) tell you the *model* is doing
  something structured — they're necessary but don't by themselves prove
  product value. Product metrics — onboarding completion rate, time-to-first-
  like, Day-7/Day-30 retention segmented by archetype, and content-calendar
  coverage vs. archetype size — are what you'd actually instrument once live,
  via an A/B test against the current onboarding flow, before any full
  rollout.

### Q: "What's a risk this approach could make the product worse, not better?"
- **Why asked**: tests whether you only think about upside, or also about
  failure modes — a sign of product maturity.
- **Answer**: a few: (1) if clusters are mostly category, not taste, the
  "personalized" framing could feel hollow/gimmicky to a user who expected
  real style matching — reputational/trust risk if oversold. (2) Content
  team could over-index on whichever archetype is biggest in the *current*
  catalog, reinforcing existing bias rather than surfacing genuinely
  underserved tastes. (3) A fixed k=12 that's never re-tuned will drift out
  of sync with the catalog as it grows, quietly degrading tile quality with
  no obvious failure signal unless silhouette/purity are monitored over time.

---

## Theme 6: General ML literacy, in case they probe deeper

### Q: "What's the difference between supervised, unsupervised, and self-supervised learning — and where does CLIP fit?"
- **Supervised**: learns from labeled input→output pairs (e.g. image → "this
  is a shoe").
- **Unsupervised**: learns structure from unlabeled data alone (what KMeans
  does here).
- **Self-supervised**: a model generates its *own* training signal from the
  structure of the data itself, without human-provided labels — CLIP is
  self-supervised: it learns by matching naturally co-occurring image-caption
  pairs scraped from the internet, where the "label" (the caption) came free
  with the data, not from manual annotation.

### Q: "What's overfitting, and is it a risk anywhere in this project?"
- **Answer**: overfitting is when a model fits the specific data it trained
  on so closely that it fails to generalize to new, unseen data. Classic
  framing doesn't directly apply here since nothing in this pipeline was
  *trained* (CLIP was frozen/pretrained, KMeans doesn't "overfit" the same
  way a neural net does) — but there's an analogous risk: a `k=12` KMeans fit
  on this specific 3,000-item sample might not generalize well if the full
  44,000-item catalog has different cluster structure. That's part of why
  the limitation is flagged rather than presented as a general result.

### Q: "What would you do differently with two more weeks?"
- **Why asked**: open-ended, tests priorities and whether you can scope sensibly.
- **Answer, roughly in priority order**: (1) sweep `k` properly (elbow/
  silhouette) and run on the full catalog, not a 3,000-item sample; (2)
  investigate the two-level archetype idea (coarse silhouette tile, then a
  color/style sub-tile) specifically for the categories where the residual
  check showed real signal (shoes, likely bags/watches/sunglasses too); (3)
  add a minimal test suite — right now there's zero automated test coverage;
  (4) swap the linear-scan similarity search for a real ANN index so the
  demo also proves out the production path, not just the offline numbers.

---

## Theme 7: "Tell me about a bug you ran into"

### Q, if asked for a concrete debugging story
- **The bug**: `embed_images` originally built its image list as
  `[Image.open(ROOT / p) for p in df["image_path"]]` — a one-line list
  comprehension. At 3,000 items, this crashed with `OSError: [Errno 24] Too
  many open files`.
- **Why it happened**: `PIL.Image.open()` is lazy — it opens a file handle
  immediately but doesn't read the actual pixel data (or close the handle)
  until something forces a decode. The list comprehension opened all 3,000
  files *before* `model.encode()` ever touched any of them, holding every
  file descriptor open simultaneously — well past the OS's default per-
  process limit.
- **The fix**: loop over the paths one at a time, open each inside a `with`
  block, call `.convert("RGB")` (which forces PIL to decode the pixels into a
  new, file-independent object), and let the `with` block close that file
  before moving to the next. At most one file descriptor open at any moment.
- **Why this answer is worth having ready**: it's a real example of (1)
  understanding *why* an error happened, not just making it go away (raising
  the OS's file-descriptor limit would have "fixed" the symptom without
  touching the actual resource leak), and (2) a concrete case of lazy
  evaluation (`Image.open` not reading data until needed) causing a resource
  problem that only shows up at scale — the same code worked fine in early
  testing with a handful of images and only broke once run against the full
  3,000-item batch.
