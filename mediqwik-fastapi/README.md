# Mediqwik FastAPI

Enter an English symptom description to rank supported conditions with the four-prototype cosine model evaluated in Colab. The benchmark contains 22 labels and one reference diagnosis per case. Cosine scores are similarities. This research model can misinterpret negated symptoms and return misleading matches for conditions outside the dataset.

## Run locally

From this directory with Python 3.14:

```sh
python -m pip install -r requirements.txt
python -m uvicorn main:app
```

Open [interactive API docs](http://127.0.0.1:8000/docs) and try `POST /predict` with the following JSON.

```json
{"symptoms": "Burning when urinating, frequent urge and lower abdominal pressure.", "top_k": 3}
```

`GET /conditions` lists supported labels. `GET /health` checks service readiness. The model trains once when each server process starts using the bundled training split. If every similarity is zero, the API returns an empty prediction list.

## Reproduce the benchmark

```sh
python model.py
```

The `data/` directory contains both unmodified splits of the [Gretel symptom_to_diagnosis dataset at revision 722cfb0](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis/tree/722cfb0). Gretel marks the dataset Apache-2.0 and attributes its source to Kaggle Symptom2Disease. The API uses the training split and the benchmark evaluates on the separate test split after removing exact normalized text duplicates.

## Deploy

- Vercel detects FastAPI from `main.py`. Deploy this folder with `vercel deploy`, or select `mediqwik-fastapi` as the root directory when importing the parent repository. [Vercel FastAPI guide](https://vercel.com/docs/frameworks/backend/fastapi)
- Render can use `render.yaml` when this folder is the repository root. For a web service built from the parent repository, set the root directory to `mediqwik-fastapi` and use the build and start commands in the blueprint. [Render FastAPI guide](https://render.com/docs/deploy-fastapi)
