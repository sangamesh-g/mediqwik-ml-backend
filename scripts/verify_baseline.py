"""Inspect trusted local Git artifacts. Requires the original split to verify metrics."""
import hashlib
import json
from pathlib import Path
import subprocess
import warnings

import joblib
import sklearn

def main():
    report = {}
    for path in sorted(Path("models").glob("*.joblib")):
        original = subprocess.check_output(["git", "show", f"88d3c12:{path.as_posix()}"])
        data = path.read_bytes()
        if hashlib.sha256(data).digest() != hashlib.sha256(original).digest():
            raise ValueError(f"Unexpected local artifact: {path.name}")
        with warnings.catch_warnings():
            warnings.simplefilter("error", sklearn.exceptions.InconsistentVersionWarning)
            model = joblib.load(path)
        report[path.name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                             "type": type(model).__name__, "labels": model.classes_.tolist(),
                             "configuration": {k: str(v) for k, v in model.get_params().items()},
                             "smoke_probability_sum": float(model.predict_proba(["My throat feels sore."]).sum())}
    Path("results").mkdir(exist_ok=True)
    Path("results/baseline_artifacts.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()

