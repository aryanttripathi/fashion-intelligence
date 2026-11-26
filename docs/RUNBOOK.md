# Runbook — run it locally, and how to demo it to an interviewer

## 1. One-time setup

```bash
git clone https://github.com/aryanttripathi/fashion-intelligence.git
cd fashion-intelligence
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you already have the repo locally (as you do), skip `git clone` and just
make sure `requirements.txt` is installed in whatever Python you're using.

## 2. Generate the data + model artifacts

The repo does **not** commit `data/` (it's gitignored — regenerable, and the
images alone are ~12MB). Two ways to generate it:

**Option A — demo console (recommended, especially for showing an interviewer)**:
see step 4 below, then click "Run Full Pipeline" in the browser and watch the
logs stream live. No terminal needed after that.

**Option B — terminal**:
```bash
python3 src/pipeline.py
```

What happens, and how long each part takes (same for either option):
- Downloads 3,000 product photos + tags from a public Hugging Face dataset (~1-2 min, needs internet).
- Embeds every photo with CLIP (~3 min on CPU).
- Clusters into 12 groups, prints silhouette score + purity numbers to your terminal (or the demo console's log panel).
- Saves everything to `data/artifacts.npz`, `data/metadata.parquet`, `data/archetypes.json`.
- Saves a UMAP scatter plot to `outputs/umap_clusters.png`.

You only need to run this once. Everything else (notebook, API, demo console) reads the saved files.

## 3. Open the notebook

```bash
jupyter notebook notebooks/fashion_intelligence.ipynb
```

It's already been executed once (outputs are baked in, so you can look at it
without running anything), but if you want to re-run cells yourself, you can —
it just reads the artifacts from step 2.

## 4. Run the API + demo console

```bash
cd src
uvicorn api:app --reload --port 8000
```

Open **`http://127.0.0.1:8000/`** — this is the demo console: buttons to run
each pipeline step (or all of them) with a live log panel, a Reset button,
an archetype-tile gallery you can click through to see the onboarding feed,
and a "find similar" box for the recommender. **This is the single best thing
to show an interviewer** — the whole pipeline and both product surfaces, live,
with zero curl/terminal explanation needed.

The raw API is still there underneath, if you'd rather drive it directly:
```bash
curl http://127.0.0.1:8000/archetypes
curl "http://127.0.0.1:8000/onboard/5?k=3"
curl "http://127.0.0.1:8000/recommend/13486?k=3"
```
Or `http://127.0.0.1:8000/docs` for FastAPI's auto-generated Swagger page.

## 5. Suggested demo script for an interviewer (5–7 minutes)

1. **Open with the question** (30s): "I was asked to explore whether a visual
   ML layer could improve Day-0 onboarding, without any user data to work
   with — this is the research spike I built to test that."
2. **Show the README** (1 min): point at Problem Framing and the Findings
   section — lead with the honest negative result, not a sales pitch.
3. **Open the demo console** (2–3 min): click "Run Full Pipeline" (or skip to
   the archetype gallery if it's already been run) — narrate each log line as
   it streams: fetch, embed, cluster, silhouette score, purity numbers. Click
   an archetype tile, show the seeded feed. Type an item id into "Recommend,"
   show "more like this."
4. **Show the notebook** (2 min): scroll to the archetype gallery image, the
   purity table, and the within-category sub-cluster experiment — this is
   where you demonstrate you went back and tested your own hypothesis rather
   than taking the first result at face value.
5. **Close with production scoping** (1 min): name the three things that
   change at real scale — vector index instead of a linear scan, user
   embeddings aggregated from behavior instead of a one-time quiz pick, and a
   re-fit cadence as the catalog grows.

## 6. The demo console's own endpoints (for reference)

| Endpoint | What it does |
|---|---|
| `GET /` | The demo console page itself. |
| `POST /demo/run?step=fetch\|embed\|cluster\|full` | Starts that pipeline step on a background thread (one at a time). `full` runs all three in order. Optional `&n_items=N` to override the 3,000 default (useful for a quick test run). |
| `GET /demo/logs?since=N` | Polled every second by the page while a step is running; returns new log lines since index `N`, plus `running`/`error` status. |
| `POST /demo/reset` | Deletes all generated photos/embeddings/clusters so you can demo the pipeline from a clean slate. Refuses while a step is running. |

## 7. If something breaks during the demo

- **`ModuleNotFoundError`**: you're not in the venv, or `pip install -r
  requirements.txt` didn't finish. Re-run step 1.
- **API won't start / `FileNotFoundError` for artifacts.npz**: you skipped
  step 2. The API loads artifacts at import time and has nothing to serve
  without them.
- **Internet-dependent step (`fetch_dataset`) fails**: Hugging Face Hub is
  down or rate-limiting unauthenticated requests — wait a minute and retry, or
  mention you already have `data/` generated from a prior run.
- **Notebook cell errors on re-run**: make sure your kernel is the same
  Python environment as `requirements.txt`, not a different system Python.
- **Demo console buttons stuck disabled / "A step is already running"**: a
  previous run's background thread is still going — check the log panel, it
  finishes on its own. The console only allows one pipeline step at a time.
- **"Pipeline hasn't been run yet" on `/archetypes`**: expected on a fresh
  clone or right after Reset — run the pipeline (step 2/4) first.
