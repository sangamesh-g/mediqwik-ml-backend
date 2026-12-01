# System design

```mermaid
flowchart LR
    Input[Single submission] --> Schema[Pydantic validation]
    Schema --> Screen[Independent emergency screen]
    Screen -->|Emergency or urgent| Warning[Warning with reason codes]
    Screen -->|Undetermined| Rank[Local verified model]
    Rank --> Decision[Rank or abstain]
    Decision --> Reply[Research response]
    Redis[(Redis)] -->|Research request budget| Rank
    Worker[Celery reference audit] --> SQLite[(Read-only DDI snapshot)]
    Redis --> Worker
```

The model loads once per API process via lifespan. Independent emergency screening remains available during startup and resource failure. Redis is optional on the synchronous ranking path and supplies the research request budget when available. The worker handles a fixed reference-audit task with no patient arguments. Research jobs and DDI access use a shared secret. No patient records are persisted or used as cache keys.

A versioned resource manifest pins checksum and size for each independent artifact. Local, HTTPS, public Drive and presigned S3-compatible locations are selected by the operator. SQLite is verified read-only. Only trusted, hash-pinned joblib files are deserialized.

