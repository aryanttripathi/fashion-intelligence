"""
Thin FastAPI wrapper over the pipeline artifacts -- demonstrates how the onboarding
quiz and recommender would be served. Not production infra: see README's
Production Scoping section for what that upgrade actually looks like.
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from pipeline import ROOT, load_artifacts, onboard_pick, recommend_similar

app = FastAPI(title="Fashion Intelligence API")
df, embeddings, labels, archetypes = load_artifacts()


@app.get("/archetypes")
def get_archetypes():
    """Day-0 quiz tiles: one representative style-archetype per cluster."""
    return archetypes


@app.get("/onboard/{cluster_id}")
def onboard(cluster_id: int, k: int = 6):
    try:
        recs = onboard_pick(cluster_id, df, embeddings, k=k)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return recs.to_dict(orient="records")


@app.get("/recommend/{item_id}")
def recommend(item_id: int, k: int = 6):
    try:
        recs = recommend_similar(item_id, df, embeddings, k=k)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return recs.to_dict(orient="records")


@app.get("/image/{item_id}")
def image(item_id: int):
    row = df[df["id"] == item_id]
    if row.empty:
        raise HTTPException(404, "not found")
    return FileResponse(ROOT / row.iloc[0]["image_path"])
