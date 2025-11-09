from fastapi import FastAPI, HTTPException

from graph import build_graph
from models import ReviewRequest, ReviewResponse

app = FastAPI(title="Smart Code Reviewer - Multi Agent")

graph = build_graph()


@app.post("/analyse", response_model=ReviewResponse)
def review_code(req: ReviewRequest):
    try:
        print(f"🚀 Received request to analyse: {req.filename}")

        initial_state = {
            "messages": [],
            "filename": req.filename,
            "code": "",
            "bug_report": None,
            "refactor_report": None,
            "doc_report": None,
            "final_review": None,
        }

        result = graph.invoke(initial_state)

        final_review = result["final_review"]

        print("✅ Graph execution complete. Returning response.")

        return ReviewResponse(**final_review.model_dump())

    except FileNotFoundError as e:
        print("❌ File not found:", e)
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        print("💥 Unexpected error:", e)
        raise HTTPException(status_code=500, detail=str(e))
