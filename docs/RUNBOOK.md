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
images alone are ~12MB). You have to generate it once:

```bash
python3 src/pipeline.py
```

What happens, and how long each part takes:
- Downloads 3,000 product photos + tags from a public Hugging Face dataset (~1-2 min, needs internet).
- Embeds every photo with CLIP (~3 min on CPU).
- Clusters into 12 groups, prints silhouette score + purity numbers to your terminal.
- Saves everything to `data/artifacts.npz`, `data/metadata.parquet`, `data/archetypes.json`.
- Saves a UMAP scatter plot to `outputs/umap_clusters.png`.

You only need to run this once. Everything else (notebook, API) reads the saved files.

## 3. Open the notebook

```bash
jupyter notebook notebooks/fashion_intelligence.ipynb
```

It's already been executed once (outputs are baked in, so you can look at it
without running anything), but if you want to re-run cells yourself, you can —
it just reads the artifacts from step 2.

## 4. Run the API

```bash
cd src
uvicorn api:app --reload --port 8000
```

Then in another terminal, or a browser:

```bash
curl http://127.0.0.1:8000/archetypes
curl "http://127.0.0.1:8000/onboard/5?k=3"
curl "http://127.0.0.1:8000/recommend/13486?k=3"
```

Or open `http://127.0.0.1:8000/docs` in a browser — FastAPI auto-generates an
interactive Swagger page where you can click "Try it out" on each endpoint.
**This is the single best thing to show an interviewer** — it's live, it's
clickable, and it needs zero explanation of curl syntax.

## 5. Suggested demo script for an interviewer (5–7 minutes)

1. **Open with the question** (30s): "I was asked to explore whether a visual
   ML layer could improve Day-0 onboarding, without any user data to work
   with — this is the research spike I built to test that."
2. **Show the README** (1 min): point at Problem Framing and the Findings
   section — lead with the honest negative result, not a sales pitch.
3. **Show `/docs` Swagger page** (2 min): hit `/archetypes` live, show the 12
   tiles; hit `/onboard/{id}` for one of them, show the seeded feed; hit
   `/recommend/{item_id}`, show "more like this."
4. **Show the notebook** (2 min): scroll to the archetype gallery image, the
   purity table, and the within-category sub-cluster experiment — this is
   where you demonstrate you went back and tested your own hypothesis rather
   than taking the first result at face value.
5. **Close with production scoping** (1 min): name the three things that
   change at real scale — vector index instead of a linear scan, user
   embeddings aggregated from behavior instead of a one-time quiz pick, and a
   re-fit cadence as the catalog grows.

## 6. If something breaks during the demo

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
