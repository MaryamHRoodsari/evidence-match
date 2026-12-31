"""Read-only local service. Models rank candidate records, never authorize new claims."""

import json
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from match import audit, candidates, verify_proposal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from retrieval import rank_evidence

ROOT = Path(__file__).parent
sample = json.loads((ROOT / "examples/case.json").read_text(encoding="utf-8"))
jobs = {j["id"]: j for j in sample["jobs"]}
facts = sample["facts"]
app = FastAPI(title="Evidence Match", version="2.0.0")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Reference(Strict):
    job: Literal["api", "weather", "vision"]
    index: int = Field(ge=0, le=3)
    id: str = Field(min_length=1, max_length=64)


Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)
]


class Passage(Strict):
    id: Text
    text: Text


class Search(Strict):
    query: Text
    passages: list[Passage] = Field(min_length=1, max_length=64)
    method: Literal["tfidf", "minilm", "rrf"] = "minilm"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}


@app.get("/metrics")
def metrics():
    return json.loads((ROOT / "retrieval_metrics.json").read_text())


@app.post("/search")
def search(request: Search):
    """Rank untrusted text for human review. This route cannot mark a claim verified."""
    if len({p.id for p in request.passages}) != len(request.passages):
        raise HTTPException(422, "Duplicate passage IDs")
    ranked = rank_evidence(request.query, [p.model_dump() for p in request.passages])
    ranked.sort(key=lambda r: (-r[request.method], r["id"]))
    return {"status": "review", "method": request.method, "matches": ranked}


@app.get("/audit/{job}")
def review(job: Literal["api", "weather", "vision"]):
    """Run the closed demonstration on a server-owned, fictional evidence set."""
    record = jobs[job]
    result = audit(facts, record)
    for i, (req, row) in enumerate(zip(record["requirements"], result["trace"])):
        ranked = rank_evidence(req["label"], candidates(facts, req))
        row["ranked"] = sorted(ranked, key=lambda r: (-r["minilm"], r["id"]))
        row["eligible"] = [r["id"] for r in row["ranked"]]
        row["source"] = (
            verify_proposal(facts, record, {"index": i, "id": row["eligible"][0]})
            if ranked
            else None
        )
    return result


@app.post("/verify")
def verify(request: Reference):
    try:
        return verify_proposal(
            facts, jobs[request.job], request.model_dump(exclude={"job"})
        )
    except ValueError as exc:
        raise HTTPException(422, "Reference does not support this requirement") from exc
