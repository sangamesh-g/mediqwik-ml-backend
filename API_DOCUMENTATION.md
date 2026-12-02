# MEDIQWIK prediction API

`POST /predict` accepts a symptom report and optional patient context. It returns an urgency assessment, a disease ranking, and medication screening results. **Medication candidates come from a trained local model. Safety evidence comes from a local SQLite database. The request path makes zero outbound network calls.**

## Run the API

From the repository root, using the environment with the project dependencies installed:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

| Method and path | Purpose |
|---|---|
| `POST /predict` | Submit an intake or check a reported medication regimen |
| `GET /docs` | Open Swagger UI and send example requests |
| `GET /redoc` | Browse the generated reference |
| `GET /openapi.json` | Fetch the OpenAPI schema |

Submit the request body as JSON with `Content-Type: application/json`. To send a saved request from PowerShell, use `curl.exe -H "Content-Type: application/json" --data-binary "@payload.json" http://127.0.0.1:8000/predict`.

Startup loads `models/disease.joblib` and `models/medicine.joblib` and checks the schema version of `data/medication_safety.sqlite`. Restart the process after replacing a model artifact.

### Deploy on Render

Use the repository root as the service root. The committed `render.yaml` defines a Python web service on the free plan. It uses the Python 3.14 line from `.python-version` and installs only the prediction dependencies from `requirements-runtime.txt`.

For an existing Render web service configured in the dashboard, use these values.

| Setting | Value |
|---|---|
| Runtime | Python |
| Build command | `python -m pip install -r requirements-runtime.txt` |
| Start command | `python -m uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Health check path | `/openapi.json` |

Both models and the read-only SQLite safety database are tracked in Git. Training datasets are used offline, so the deployed service can start from a GitHub checkout with no external data download or managed database.

## Example requests

### Free text

```json
{
  "symptom_text": "Cough, coughing up sputum, fever, painful sinuses, and sore throat",
  "top_k": 3
}
```

The current model ranked `acute sinusitis` first for this fixture. The request returned disease predictions and asked for further intake details.

### Structured symptoms

```json
{
  "symptoms": [
    {"name": "ankle swelling"},
    {"name": "foot or toe swelling"},
    {"name": "joint pain"},
    {"name": "knee swelling"},
    {"name": "wrist pain"}
  ],
  "top_k": 3
}
```

The current model ranked `gout` first for this fixture.

### Medication screening with patient context

```json
{
  "symptoms": [{"name": "fever", "severity": 2, "duration_days": 1}],
  "age": 35,
  "sex": "female",
  "progression": "stable",
  "existing_conditions": [],
  "current_medications": [],
  "allergies": [],
  "pregnant": false,
  "kidney_condition": false,
  "liver_condition": false,
  "heavy_alcohol_use": false,
  "top_k": 3
}
```

This synthetic API fixture exercises `low_apparent_urgency` and returned an acetaminophen product marked `passes_available_checks`. That status describes the implemented research screen. It does not establish that the medicine is safe or appropriate for a patient.

### Interaction check without symptoms

```json
{
  "current_medications": ["warfarin"],
  "proposed_medications": ["aspirin"]
}
```

The API returned `needs_follow_up` with a `known_interaction` whose local evidence included severity `Major`. Read `drug_interactions` even when the response status is `needs_follow_up`.

### Emergency branch

```json
{
  "symptom_text": "I cannot breathe"
}
```

The API returned `referral`, severity `emergency`, and empty disease and medication rankings.

## Request fields

All top-level fields may be omitted. Supply `symptom_text`, `symptoms`, or both to request a ranking. Unknown fields at either level result in HTTP 422.

| Field | Type and behavior |
|---|---|
| `symptom_text` | String or null. Maximum 1,200 characters. |
| `symptoms` | Array of up to 20 symptom objects. Defaults to an empty array. |
| `severity` | Integer from 0 through 10 or null. Fallback when a symptom lacks its own severity. |
| `duration_days` | Number from 0 through 36,500 or null. Fallback when a symptom lacks its own duration. |
| `age` | Integer from 0 through 120 or null. |
| `sex` | `female`, `male`, `other`, `unknown`, or null. |
| `progression` | `improving`, `stable`, `worsening`, `rapidly_worsening`, or null. |
| `existing_conditions`, `current_medications`, `proposed_medications`, `allergies` | Array of up to 15 nonblank strings, each at most 120 characters, or null. |
| `pregnant`, `kidney_condition`, `liver_condition`, `heavy_alcohol_use` | Boolean or null. The alcohol-use question refers to three or more drinks daily. |
| `pain_reliever_reaction`, `perioperative_heart_surgery`, `stomach_bleeding_risk` | Boolean or null. These inform naproxen screening. Heart surgery also triggers the urgency screen, and a reported pain-reliever reaction can flag other candidates for review. |
| `top_k` | Integer from 1 through 5. Defaults to 5. Limits disease results and eligible medicine results. |

Each symptom object requires `name`, a nonblank string up to 120 characters. Optional fields are `severity`, `duration_days`, and `onset` (`sudden`, `gradual`, or null). Symptom-specific severity and duration take precedence over the top-level values.

For history and medication lists, `[]` means the patient explicitly reported none. Null or an omitted field means the answer is unknown. For a boolean question, send `false` only for a confirmed negative answer. Follow-up is stateless. Resubmit the original intake together with the new answers.

## Response fields

A valid request returns HTTP 200, including referrals and requests that need follow-up. HTTP 422 indicates request validation failed. FastAPI returns validation details under `detail`.

| Field | Interpretation |
|---|---|
| `status` | `referral` if the urgency screen flags hospital referral. Otherwise `completed` when there is a disease ranking or a usable medicine-model feature, and `needs_follow_up` when neither is available. |
| `severity` | Rule-based object with `level`, `hospital_referral`, `reason`, and `confidence: null`. It can also carry `triggered_rules`, `source`, or `missing_information`. |
| `disease_predictions` | Ranked objects containing `disease`, `confidence`, and `rank`. Emergency referrals suppress the disease ranking. Urgent referrals can still carry it. |
| `matched_disease_model_symptoms` | Matched terms when a disease ranking is returned. |
| `medicine_predictions` | Candidates marked `passes_available_checks`. Includes the new `rank` and original `model_rank`. |
| `medicines_for_review` | Candidates marked `requires_review` or `insufficient_information`. |
| `rejected_medicines` | Candidates marked `rejected`. Inspect each candidate’s `warnings`. |
| `drug_interactions` | Pairwise findings across reported products and during candidate screening. Statuses include `known_interaction`, `duplicate_ingredient`, `unknown`, and `no_documented_interaction`. |
| `missing_information`, `follow_up_questions` | Missing field names and corresponding questions in the same order. Referral responses suppress those questions. |
| `warnings` | Request-level limitations and screening messages. |

Medicine rows include `medicine`, `confidence`, `rank`, `safety_status`, and `warnings`. Ingredient names, label provenance, or matched label uses may be present. A response can be `completed` with missing information and an empty `medicine_predictions` array.

## Prediction architecture

```mermaid
flowchart TD
    A["POST /predict"] --> B["FastAPI and Pydantic validation"]
    B --> C["Rule-based urgency assessment"]
    C --> D["Normalize symptoms and match model vocabularies"]
    D --> E["Disease ensemble and confidence calibration"]
    D --> F["Medicine ensemble and per-product calibration"]
    B --> G["Reported regimen interaction checks"]
    F --> H["Candidate and patient safety checks"]
    I[("Read-only local SQLite safety snapshot")] --> G
    I --> H
    C --> J["Compose response with referral rules"]
    E --> J
    G --> J
    H --> J
```

1. **Validate and triage.** The server evaluates severity using red-flag phrases, intensity, onset, progression, and reported history. Levels are `emergency`, `urgent`, `clinical_evaluation`, `insufficient_information`, and `low_apparent_urgency`. Referral suppresses medicine ranking. Emergency referral also suppresses disease ranking.
2. **Extract symptoms.** Free text is normalized, matched to known phrases, and checked for simple negation. Structured symptom names are normalized and matched directly. The disease and medicine models have separate vocabularies. A term can be usable by one model and out of scope for the other.
3. **Rank diseases.** Two local multinomial Naive Bayes models use individual symptoms and a representation that also adds hashed symptom pairs. Their probabilities are averaged 50/50 and temperature-scaled. The current artifact covers 773 labels and was trained on the augmented Disease-Symptom-Extensive-Clean dataset. Disease scores rank labels within the model’s training scope.
4. **Rank medicine candidates.** A separate ensemble averages one-vs-rest logistic regression and Extra Trees 50/50, then applies per-product calibration. It ranks 33 medication labels using coded reasons for visit recognized from the intake, with age and sex when usable. The training target is recorded discharge medication in NHAMCS 2022 emergency-department encounters. Disease predictions are not an input to medicine ranking. Medicine scores estimate historical recording patterns and can sum to more than one across products.
5. **Apply local safety evidence.** The server inspects the top eight medicine candidates when medicine ranking runs. It resolves ingredients by local product code, compares the candidates with `current_medications`, checks reported allergies and duplicate ingredients, and applies reviewed label rules and missing-information checks. It can reject, set aside, or retain each candidate. Structured indication and eligibility checks cover reviewed acetaminophen and naproxen labels.
6. **Check the reported regimen.** The server checks the union of `current_medications` and `proposed_medications` independently of the model ranking, including supported interactions between ingredients within a combination product. Candidate screening itself compares candidates with current medications. To check a candidate against a proposed product, explicitly include both in the submitted regimen. Up to 35 interaction records are returned, with documented interactions and duplicate ingredients prioritized.

## Local data and provenance

| Runtime artifact | role |
|---|---|
| `models/disease.joblib` | Disease classifiers, encoder, symptom vocabulary, class labels, and calibration |
| `models/medicine.joblib` | Medicine classifiers, encoder, visit-reason vocabulary, product labels, and calibration |
| `data/medication_safety.sqlite` | Ingredient aliases and product mappings, DDInter pair and severity evidence, and locally stored label records |

The database is built offline using DDInter CSV snapshots, local openFDA Structured Product Labeling files, and CDC ingredient data. DailyMed and other source URLs returned in the response are provenance references. The API does not fetch them during prediction. `no_documented_interaction` means that the local snapshot contains no matching pair. `unknown` means that coverage or ingredient resolution was incomplete.

Training and build code is available in [medicine training](notebooks/03_medicine_training.ipynb), [safety database and endpoint tests](notebooks/04_safety_and_severity.ipynb), and [all-class disease training and evaluation](notebooks/06_all_disease_benchmark.ipynb). The API is a research prototype. Its disease rankings and medicine screening statuses require professional interpretation.

