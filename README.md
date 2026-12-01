# MEDIQWIK AI

Research prototype for single-submission symptom screening and closed-set condition ranking. Use fictional inputs. Medication output is disabled in the HTTP API.

## Run locally

From the project root with Python 3.14:

    python -m venv .venv
    .venv/Scripts/python -m pip install -r requirements-dev.txt
    .venv/Scripts/python -m uvicorn app.main:app --env-file .env --host 127.0.0.1 --port 8000 --no-access-log

The original workspace includes the trained research model and SQLite reference index under artifacts. Use /ready to check the artifact pins and /docs for OpenAPI. The existing 1/Scripts/python environment can run the research scripts if its dependencies are present. Create .env from .env.example if the file is missing, then set a local research key for protected endpoints. The command above loads the file. Docker Compose supplies service settings separately.

    python -m pytest
    python -m scripts.smoke_local
    python -m scripts.train_models
    python -m scripts.structured_experiments ed
    python -m scripts.structured_experiments ddx

The smoke test requires a local redis-server executable. Deployment uses hash-pinned artifacts. After a deliberate rebuild, verify the generated checksums and deliberately update the local manifest before startup.

[Evaluation](docs/EVALUATION_RESULTS.md) · [Deployment](docs/DEPLOYMENT_GUIDE.md) · [API](docs/API_DOCUMENTATION.md) · [Publication status](docs/PUBLICATION_READINESS.md)


For a local reference bundle, run python -m scripts.package_runtime after building and pinning the resources. The default bundle contains the model, local DDI index, offline label index, application code and minimal configuration.
