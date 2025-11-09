from fastapi import FastAPI, HTTPException

from graph import build_graph
from models import ReviewRequest, ReviewResponse

app = FastAPI(title="Smart Code Reviewr - Multi Agent")

graph = build_graph()


@app.post("/analyse", response_model=ReviewResponse)
def review_code(req: ReviewRequest):
    try:
        result = graph.invoke({"filename": req.filename})
        final = result["final_review"]
        return ReviewResponse(**final)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
