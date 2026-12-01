# Deployment guide

For Windows-local development start the API from the project root as shown in the README. Where Docker Desktop is available, set a local RESEARCH_API_KEY and run docker compose up --build with both artifact files present. Compose binds the API to loopback. For API-only research, omit Redis configuration and run Uvicorn directly.

For a separately approved Render deployment, provision the web service and worker with the full Blueprint. Key Value permits only private connections. Configure MODEL_ALLOWED_HOSTS and MODEL_URL for an approved private object store and place the matching hashes and sizes in the resource manifest. Refresh expiring presigned URLs before restart. Optional DDI is omitted unless storage and data terms permit it. A free API-only option is documented in render.dev.yaml. The free web service can spin down and loses its local artifact cache. Render background workers use paid compute. Verify the checkout price and region before provisioning. [Blueprint reference](https://render.com/docs/blueprint-spec) · [Free plan limits](https://render.com/docs/free) · [Pricing](https://render.com/pricing)

GitHub warns above 50 MiB and rejects regular files above 100 MiB. The research model fits below these limits, but its upstream rights and the original baseline history still need review. Use a private object store for approved artifacts. All ten original model binaries are already tracked in the initial Git commit. The updated ignore rules apply to future additions. [GitHub limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

Use only fictional evaluation payloads with either setup. For an approved external demo, protect research credentials, restrict who can submit and inspect memory and cold-start time before selecting a plan. The prototype has no patient record storage.


The full Blueprint's listed base compute is USD 24/month as checked on 2026-12-01, before workspace fees, bandwidth, object storage, taxes or other usage. The equivalent local runtime bundle is under artifacts/runtime-local. [Render pricing](https://render.com/pricing)
