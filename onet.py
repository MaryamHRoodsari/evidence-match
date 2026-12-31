"""Zero-shot task-to-activity retrieval over the O*NET 30.0 reference set."""

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from assets import asset
from retrieval import REVISION, ordering, similarities

ROOT = Path(__file__).parent
GROUPS = {
    "15": "Computing and mathematics",
    "17": "Architecture and engineering",
    "19": "Life, physical and social science",
}


def corpus():
    path = asset(
        "https://www.onetcenter.org/dl_files/database/db_30_0_text.zip",
        "b7388aadeb3edef2a59fd292ac4e9b72d3e9266c65a136b7b8cc42b23003ce5a",
    )
    with zipfile.ZipFile(path) as z:

        def table(name):
            with z.open(f"db_30_0_text/{name}.txt") as raw:
                yield from csv.DictReader(
                    io.TextIOWrapper(raw, encoding="utf-8-sig"), delimiter="\t"
                )

        activities = {r["DWA ID"]: r["DWA Title"] for r in table("DWA Reference")}
        labels = defaultdict(set)
        for r in table("Tasks to DWAs"):
            labels[r["O*NET-SOC Code"], r["Task ID"]].add(r["DWA ID"])
        rows = []
        excluded = 0
        titles = {v.casefold().strip().rstrip(".") for v in activities.values()}
        for r in table("Task Statements"):
            key = r["O*NET-SOC Code"], r["Task ID"]
            if key[0][:2] not in GROUPS:
                continue
            if not labels[key] or r["Task"].casefold().strip().rstrip(".") in titles:
                excluded += 1
                continue
            if not labels[key] <= activities.keys():
                raise ValueError("Unresolved O*NET reference")
            rows.append((key, r["Task"], labels[key]))
    return dict(sorted(activities.items())), sorted(rows), excluded


def first_hit(order, relevant):
    positions = np.empty_like(order)
    positions[np.arange(len(order))[:, None], order] = np.arange(order.shape[1]) + 1
    return np.array(
        [min(positions[i, list(matches)]) for i, matches in enumerate(relevant)]
    )


def metrics(ranks):
    return {
        "n": len(ranks),
        "hit_at_1": float(np.mean(ranks == 1)),
        "hit_at_5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1 / ranks)),
    }


def benchmark():
    docs, rows, excluded = corpus()
    ids = {k: i for i, k in enumerate(docs)}
    print(len(docs), len(rows), excluded, flush=True)
    relevant = [{ids[k] for k in row[2]} for row in rows]
    scores = similarities(list(docs.values()), [r[1] for r in rows])
    summary = {
        "release": "O*NET 30.0",
        "checkpoint": REVISION,
        "candidates": len(docs),
        "excluded": excluded,
        "metrics": {},
        "examples": [],
    }
    groups = np.array([r[0][0][:2] for r in rows])
    for method, s in scores.items():
        order = ordering(s)
        ranks = first_hit(order, relevant)
        summary["metrics"][method] = {
            "all": metrics(ranks),
            **{g: metrics(ranks[groups == g]) for g in GROUPS},
        }
        print(method, summary["metrics"][method]["all"], flush=True)
        if method == "rrf":
            # Publish identifiers only. No raw third-party text or candidate profiles.
            docids = list(docs)
            for k in (1, 5, 50):
                idx = np.flatnonzero(ranks >= k)
                if len(idx):
                    i = int(idx[0])
                    summary["examples"].append(
                        {
                            "soc": rows[i][0][0],
                            "task": rows[i][0][1],
                            "top": docids[order[i, 0]],
                            "expected": sorted(rows[i][2]),
                            "rank": int(ranks[i]),
                        }
                    )
    (ROOT / "retrieval_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    benchmark()
