# Mediqwik FastAPI

Enter an English symptom description to rank supported conditions with pretrained sentence embeddings and multiple learned prototypes per condition. The benchmark contains 22 labels and one reference diagnosis per case. The classifier scores each label independently using maximum cosine similarity across its prototypes. Similarities are not diagnostic probabilities. This research model can misinterpret negated symptoms and return misleading matches for conditions outside the dataset.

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

`GET /conditions` lists supported labels and the encoder. `GET /health` checks service readiness. The server loads prebuilt artifacts at startup and embeds each submitted description locally.

## Reproduce the benchmark

```sh
python -m pip install -r requirements-train.txt
python train.py
```

The `data/` directory contains both unmodified splits of the [Gretel symptom_to_diagnosis dataset at revision 722cfb0](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis/tree/722cfb0). Gretel marks the dataset Apache-2.0 and attributes its source to Kaggle Symptom2Disease. The API uses the training split and the benchmark evaluates on the separate test split after removing exact normalized text duplicates.

The checked-in artifacts include the [MiniLM ONNX encoder and tokenizer](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/855bcf54d21334332f75db10bdd48970ff0ef547), normalized 384-dimensional benchmark embeddings in `artifacts/benchmark_embeddings.npz`, trained classifier weights in `artifacts/prototypes.npz`, and held-out metrics in `artifacts/evaluation.json`. The original encoder is Apache-2.0.

## Deploy

- Vercel detects FastAPI from `main.py`. Deploy this folder with `vercel deploy`, or select `mediqwik-fastapi` as the root directory when importing the parent repository. [Vercel FastAPI guide](https://vercel.com/docs/frameworks/backend/fastapi)
- Render can use `render.yaml` when this folder is the repository root. For a web service built from the parent repository, set the root directory to `mediqwik-fastapi` and use the build and start commands in the blueprint. [Render FastAPI guide](https://render.com/docs/deploy-fastapi)

GitHub Actions runs the embedding API smoke test on pushes and pull requests. Vercel's Git integration handles deployments from the repository, with `main` as the production branch and `mediqwik-fastapi` as the project root. GitHub Actions and Vercel run independently.
