# API documentation

| Endpoint | Behavior |
|---|---|
| POST /api/v1/assess and /api/v1/predict | Same single-submission pipeline. JSON requires symptoms. Optional fields include age, intensity, duration_hours, onset, allergies, medications, history, pregnancy and top_k. |
| POST /api/v1/drug-interactions/check | Research key required. Accepts first and second normalized ingredient strings. Returns found, duplicate_ingredient or unknown. |
| POST /api/v1/jobs/reference-audit | Research key required. Enqueues a fixed audit with zero patient inputs. |
| GET /api/v1/jobs/{job_id} | Research key required. Returns Celery state and success output. |
| GET /api/v1/model-info | Public model metadata. |
| GET /health and GET /ready | Liveness and verified model readiness. |
| GET /docs | Swagger and OpenAPI. |

Research endpoints use the X-Research-Key header. In production that header also gates nonurgent ranking. Emergency and urgent warnings bypass the key and Redis. Validation responses omit the submitted input values. Use a fictional request such as {"symptoms":"I am having trouble breathing"} to verify the emergency response path.

