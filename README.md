# Evidence Match

**A verifier for AI-assisted CV drafting.** A drafting agent can propose a source ID. The verifier checks the requirement and returns the original quote or refuses the reference. A reviewer can inspect every decision.

![Python and SQL appear in separate records so the combined claim needs review](results/preview.svg)

[Read the six example records](examples/case.json) · [Inspect the audit trail](results/audit.json) · [Review the verifier](match.py)

Open **demo.html** locally to explore all three fictional jobs. No API key, account or network is needed.

## What the verifier catches

| Synthetic role | Required items supported | What still needs review |
|---|---:|---|
| Forecasting engineer | 3 / 3 | Optional deep learning experience appears only in unverified notes |
| Backend engineer | 2 / 3 | Python and SQL occur in separate records |
| Vision research engineer | 1 / 3 | No verified deep learning or computer vision record |

The counts describe the fixture. They are neither estimates of hiring probability nor a ranking of people.

## How it works

1. The input supplies structured requirements and records whose verification status is set by a trusted reviewer. Each requirement contains one skill group. An **any** group accepts alternatives, while **all** requires a single record supporting every tag. Two records from the same role still require manual review for a combined claim.
2. Exact, case-normalized tags determine eligibility. Character-level TF-IDF and cosine similarity rank eligible records. Text similarity cannot authorize unsupported skills.
3. An optional drafting system can propose a zero-based requirement index and evidence ID. The verifier rejects free-form claims, invented IDs, invalid indices and mismatches. Output text comes directly from the trusted source.
4. The audit preserves every eligible reference and flags missing evidence. Optional items appear separately from required coverage.

## Run locally

Use Python 3.12 in a clean virtual environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python match.py
python report.py
```

The report reads the checked-in synthetic audit. To regenerate it after editing the synthetic fixture, run `python -c "import subprocess,sys,pathlib; pathlib.Path('results/audit.json').write_bytes(subprocess.check_output([sys.executable,'match.py']))"` and then rerun the report script.

## Try a proposal in Python

```python
import json
from match import ROOT, verify_proposal

case = json.loads((ROOT / "examples/case.json").read_text())
job = case["jobs"][1]
print(verify_proposal(case["facts"], job, {"index": 0, "id": "E04"}))
# E04 supports FastAPI and Docker together.
# Changing the index to 2 asks for Python and SQL and raises ValueError.
```

## Boundaries

This prototype checks references against curated tags. It has no live LLM, role parser, automatic truth verification or application submission. A wrong tag can still produce a misleading match. The [tests](tests/test_match.py) include unverified input, unsupported combinations, deceptive text, malformed proposals and source integrity. Keep personal records out of this public example. Generated reports embed the supplied data.

**Maryam Roodsari** · Applied NLP and reliable AI workflows
