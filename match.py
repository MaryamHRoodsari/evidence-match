"""Audit structured skill requirements and verify proposed evidence references."""
import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).parent


def tags(values):
    if not isinstance(values, list) or not values:
        raise ValueError("Provide at least one skill")
    if any(not isinstance(s, str) or not s.strip() for s in values):
        raise ValueError("Empty or invalid skill")
    return {s.strip().casefold() for s in values}


def validate(facts):
    if not isinstance(facts, list):
        raise ValueError("Facts must be a list")
    seen = set()
    for f in facts:
        if not isinstance(f, dict) or set(f) != {"id", "role", "text", "skills", "verified"}:
            raise ValueError("Invalid evidence schema")
        if type(f["verified"]) is not bool or any(
            not isinstance(f[k], str) or not f[k].strip() for k in ("id", "role", "text")
        ):
            raise ValueError("Invalid evidence")
        if f["id"] in seen:
            raise ValueError("Duplicate evidence ID")
        seen.add(f["id"])
        tags(f["skills"])


def candidates(facts, req):
    if not isinstance(req, dict) or set(req) - {"any", "all", "label", "optional"}:
        raise ValueError("Unknown requirement format")
    if type(req.get("optional", False)) is not bool:
        raise ValueError("Invalid optional flag")
    if not isinstance(req.get("label"), str) or not req["label"].strip():
        raise ValueError("Missing label")
    if ("all" in req) == ("any" in req):
        raise ValueError("Use exactly one of all or any")
    mode = "all" if "all" in req else "any"
    wanted = tags(req[mode])
    valid = []
    for fact in facts:
        if fact["verified"] is not True:
            continue
        overlap = wanted & tags(fact["skills"])
        if overlap and (mode == "any" or overlap == wanted):
            valid.append(fact)
    return valid


def rank(facts, req):
    """Text similarity only breaks ties between already supported claims."""
    eligible = sorted(candidates(facts, req), key=lambda f: f["id"])
    if len(eligible) < 2:
        return eligible
    texts = [req["label"]] + [f["text"] for f in eligible]
    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(texts)
    scores = (vectors[1:] @ vectors[0].T).toarray().ravel()
    return [f for _, f in sorted(zip(scores, eligible), key=lambda p: (-p[0], p[1]["id"]))]


def audit(facts, job):
    validate(facts)
    reqs = job["requirements"]
    if not isinstance(reqs, list) or not reqs:
        raise ValueError("Missing requirements")
    trace = []
    for req in reqs:
        options = rank(facts, req)
        trace.append({"label": req["label"], "optional": req.get("optional", False),
                      "status": "supported" if options else "review",
                      "eligible": [f["id"] for f in options],
                      "source": options[0] if options else None})
    required = [r for r in trace if not r["optional"]]
    return {"job": job["id"], "title": job["title"], "required": len(required),
            "supported": sum(r["source"] is not None for r in required), "trace": trace}


def verify_proposal(facts, job, proposal):
    """Accept only a requirement index and a source ID. Render trusted text locally."""
    validate(facts)
    if not isinstance(proposal, dict) or set(proposal) != {"index", "id"}:
        raise ValueError("Only evidence references are permitted")
    i = proposal["index"]
    if type(i) is not int or not 0 <= i < len(job["requirements"]):
        raise ValueError("Invalid requirement")
    options = candidates(facts, job["requirements"][i])
    for f in options:
        if f["id"] == proposal["id"]:
            return {k: f[k] for k in ("id", "role", "text")}
    raise ValueError("Unsupported reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", type=Path, default=ROOT / "examples/case.json")
    args = parser.parse_args()
    case = json.loads(args.case.read_text(encoding="utf-8"))
    reports = [audit(case["facts"], job) for job in case["jobs"]]
    print(json.dumps(reports, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
