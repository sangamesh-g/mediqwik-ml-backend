# MediQwik

MediQwik is a local research prototype that retrieves possible disease classes with a semantic multi-prototype classifier and screens explicit medicine proposals against available safety evidence. The FastAPI service runs from this repository root. Clinical decisions require independent professional review and validation.

## Start in this workspace

The Windows workspace already contains the MPNet snapshot and trained artifacts from this build. With the project virtual environment active, start MediQwik directly. Startup uses the workspace's `.hf-cache` and the encoder revision recorded in the artifacts. Set `HF_HOME` or `HF_HUB_CACHE` to use a different cache.

```powershell
Set-Location 'D:\mediqwik model'
python -m uvicorn main:app --host 127.0.0.1 --port 8001 --no-access-log
```

Open [Swagger UI](http://127.0.0.1:8001/docs). Check model status through `GET /health`. Both classifiers load once on startup and share an encoder. An artifact whose encoder or representation differs from the configured encoder fails startup validation.

## Reproduce the build

Use Python 3.14 for parity with the checked run. A fresh checkout also needs the locally supplied source files to reproduce training. The source inventory records their paths and hashes. Keep restricted source data and model artifacts outside Git.

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-mpnet-base-v2', revision='e8c3b32edf5434bc2275fc9bab85f82640a19130', allow_patterns=['*.json','*.txt','model.safetensors'])"
$env:MEDIQWIK_ENCODER_REVISION = 'e8c3b32edf5434bc2275fc9bab85f82640a19130'
python -m mediqwik.audit
python -m mediqwik.training --task both
python -m mediqwik.training --task disease --disease-source ddxplus
python -m pytest -q
python -m scripts.smoke_api
```

Set `MEDIQWIK_DISEASE_ARTIFACT=disease_ddxplus` to load the separate synthetic DDXPlus experiment. The default service uses the Symptom2Disease artifacts. A disease artifact with the `_contextual` suffix accompanies each trained disease model. Set `MEDIQWIK_DEVICE=cuda` on a host with compatible PyTorch and CUDA. Training options include `--batch-size`, `--encoder`, and `--validation-only`.

The Docker image contains the application and dependencies. Mount authorized inputs as read-only and supply the same encoder revision used for the artifacts. Example PowerShell commands from the repository root follow.

```powershell
docker build -t mediqwik .
docker run --rm -p 127.0.0.1:8000:8000 -e HF_HOME=/hf -v "${PWD}/.hf-cache:/hf:ro" -v "${PWD}/data:/app/data:ro" -v "${PWD}/models:/app/models:ro" -v "${PWD}/reports:/app/reports:ro" mediqwik
```

## API

| Method | Route | Purpose |
| --- | --- | --- |
| POST | `/predict` | Evidence extraction, urgency, disease candidates, and medicine checks |
| POST | `/predict/diseases` | Disease candidates above their class thresholds, with cosine similarity scores |
| POST | `/predict/medicines` | Indication retrieval and medicine checks |
| POST | `/extract/symptoms` | English symptom mentions and context |
| POST | `/assess/severity` | Rule-based referral assessment |
| POST | `/check/interactions` | Check submitted products and return known-positive evidence |
| GET | `/classes/diseases`, `/classes/medicines` | Threshold-supported labels |
| GET | `/models/info`, `/datasets/info`, `/health` | Model metadata, dataset inventory, and readiness |

```powershell
$body = @{
    symptom_text = 'My arms and legs have red, itchy, dry scaly patches.'
    top_k = 5
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8001/predict -ContentType application/json -Body $body
```

`top_k` limits returned candidates after thresholding. Cosine similarity measures embedding alignment. Optional medical attributes accept `null` for unknown. Evidence groups describe symptom patterns. Competing candidates and potentially coexisting candidates remain hypotheses for review. Clients can supply clinician-reviewed conditions in `reviewed_disease_candidates` for medicine indication matching. An emergency result returns before classification.

## Reports

| Deliverable | Path |
| --- | --- |
| Reproducible data inventory and audit | [Dataset registry](reports/dataset_registry.json), [Dataset audit](reports/dataset_audit.md) |
| Held-out and validation results, supported and unsupported disease labels | [Narrative model](reports/disease_evaluation.json), [DDXPlus model](reports/disease_ddxplus_evaluation.json) |
| U.S. label catalog and calibration coverage | [Medicine indications](reports/medicine_indications.json), [Medicine evaluation](reports/medicine_evaluation.json) |
| Research methods and limitations | [Methodology](reports/methodology.md) |
| Requests and actual responses | [API examples](reports/api_examples.json) |
| Local trained prototypes | `models/*.npz` |
| Split manifests and permitted synthetic profiles | `data/processed/*_splits.json` |

## Runtime controls

`.env.example` lists environment variables. The application reads them from the process environment. By default, origins are restricted by the browser's same-origin policy. An optional process-wide POST limit uses `MEDIQWIK_REQUESTS_PER_SECOND`. A shared deployment needs an authenticated TLS ingress and a shared quota across workers. Avoid request-body logging and storage at the ingress. If model files are absent, extraction, urgency and explicit interaction checks remain available.
