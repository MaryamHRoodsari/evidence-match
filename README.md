# Evidence Match

**Can a small, local Transformer retrieve relevant work activities while keeping unsupported CV claims out of a draft?**

On 3,242 O*NET task queries, MiniLM retrieved a mapped activity in the first five results **42.5%** of the time. Character TF-IDF reached **30.4%**. The verifier separately requires a trusted source record before it can return a quote.

[Retrieval model](retrieval.py) · [Benchmark](onet.py) · [Results by occupation group](retrieval_metrics.json) · [Verifier](match.py) · [FastAPI service](api.py)

![Local demo searching fictional work samples and showing benchmark results](app-preview.png)

## Real occupational data

Given a task statement, rank all 2,087 detailed work activity titles. The reference links come from the O*NET 30.0 Tasks to DWAs file. The evaluation covers computing and mathematics, architecture and engineering, and life, physical and social science (SOC groups 15, 17 and 19). The script excludes unmapped queries and exact title matches. No rows met either exclusion in this snapshot.

| Method | Hit@1 | Hit@5 | Mean reciprocal rank |
|---|---:|---:|---:|
| Character TF-IDF | 13.6% | 30.4% | 0.223 |
| Quantized MiniLM | **20.2%** | **42.5%** | **0.309** |
| Reciprocal rank fusion | 19.3% | 41.2% | 0.303 |

Hit@k counts any mapped activity in the first k results. Reciprocal rank uses the first correct result per query. TF-IDF fits only on activity titles. MiniLM uses mask-weighted pooling, L2 normalization and cosine similarity. Fusion sums reciprocal ranks with offset 60, excluding nonpositive similarities. The aggregate winner still missed every linked activity in over half of top-five lists. Results measure English task retrieval. They cannot establish CV accuracy, French performance, hiring suitability or fairness.

**Sources.** Derived from the [O*NET 30.0 Database](https://www.onetcenter.org/db_releases.html) by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). O*NET® is a trademark of USDOL/ETA. The benchmark filters occupations, joins task mappings and computes ranks. USDOL/ETA has not approved, endorsed or tested these modifications.

The [MiniLM checkpoint](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9) is an Apache-2.0 ONNX conversion of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). First use downloads the model and tokenizer with pinned hashes. Inference is local. Inputs truncate at 128 tokens. Scores can vary slightly with quantization and batch composition.

## Run the application

Use a fresh Python 3.12 environment. The container downloads the pinned encoder during the build. A local Python run downloads it on the first semantic request.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m unittest -v test_service
python -m uvicorn api:app --host 127.0.0.1 --port 8001 --no-access-log
```

Open [the interface](http://127.0.0.1:8001/) or [interactive API docs](http://127.0.0.1:8001/docs). The service also exposes `/health` and `/metrics`. To use Docker instead, run these commands from the repository root.

```bash
docker build -t evidence-match .
docker run --rm -p 127.0.0.1:8001:8000 evidence-match
```

Run `python onet.py` to download the versioned O*NET archive, verify the checksum and rebuild the benchmark report. The report stores metrics and example identifiers. The source data and model cache stay local.

| Endpoint | Contract |
|---|---|
| `POST /search` | Rank up to 64 passages with TF-IDF, MiniLM or fusion. Each result requires review. |
| `GET /audit/weather` | Filter fictional records by trusted tags before ranking and returning eligible quotes. Also try `/audit/api` and `/audit/vision`. |
| `POST /verify` | Accept only a demo job ID, requirement index and evidence ID. Reject extra text or unsupported references. |

Try this JSON in the `/search` form in the API docs.

```json
{"query":"Forecast wind from sensor data","passages":[{"id":"a","text":"Modelled wind speed from weather stations."},{"id":"b","text":"Built a database reporting API."}],"method":"minilm"}
```

The example verifier uses only server-owned fictional records. Keep private CVs out of public demos. The API has no built-in authentication and is intended for local evaluation.

## Deterministic evidence audit

**A verifier for AI-assisted CV drafting.** A drafting agent can propose a source ID. The verifier checks the requirement and returns the original quote or refuses the reference. A reviewer can inspect every decision.

![Python and SQL appear in separate records so the combined claim needs review](results/preview.svg)

[Read the six example records](examples/case.json) · [Inspect the audit trail](results/audit.json) · [Review the verifier](match.py)

Open **demo.html** locally to explore all three fictional jobs. No API key, account or network is needed.

### What the verifier catches

| Synthetic role | Required items supported | What still needs review |
|---|---:|---|
| Forecasting engineer | 3 / 3 | Optional deep learning experience appears only in unverified notes |
| Backend engineer | 2 / 3 | Python and SQL occur in separate records |
| Vision research engineer | 1 / 3 | No verified deep learning or computer vision record |

The counts describe the fixture. They are neither estimates of hiring probability nor a ranking of people.

### How the offline audit works

1. The input supplies structured requirements and records whose verification status is set by a trusted reviewer. Each requirement contains one skill group. An **any** group accepts alternatives, while **all** requires a single record supporting every tag. Two records from the same role still require manual review for a combined claim.
2. Exact, case-normalized tags determine eligibility. Character-level TF-IDF and cosine similarity rank eligible records. Text similarity cannot authorize unsupported skills.
3. An optional drafting system can propose a zero-based requirement index and evidence ID. The verifier rejects free-form claims, invented IDs, invalid indices and mismatches. Output text comes directly from the trusted source.
4. The audit preserves every eligible reference and flags missing evidence. Optional items appear separately from required coverage.

### Run the offline verifier

Use Python 3.12 in a clean virtual environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python match.py
python report.py
```

The report reads the checked-in synthetic audit. To regenerate it after editing the synthetic fixture, run `python -c "import subprocess,sys,pathlib; pathlib.Path('results/audit.json').write_bytes(subprocess.check_output([sys.executable,'match.py']))"` and then rerun the report script.

### Try a proposal in Python

```python
import json
from match import ROOT, verify_proposal

case = json.loads((ROOT / "examples/case.json").read_text())
job = case["jobs"][1]
print(verify_proposal(case["facts"], job, {"index": 0, "id": "E04"}))
# E04 supports FastAPI and Docker together.
# Changing the index to 2 asks for Python and SQL and raises ValueError.
```

### Verifier limits

This prototype checks references against curated tags. It has no live LLM, role parser, automatic truth verification or application submission. A wrong tag can still produce a misleading match. The [tests](tests/test_match.py) include unverified input, unsupported combinations, deceptive text, malformed proposals and source integrity. Keep personal records out of this public example. Generated reports embed the supplied data.

**Maryam Roodsari** · Applied NLP and reliable AI workflows
