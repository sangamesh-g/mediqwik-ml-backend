"""Create an ignored, minimal local research deployment bundle."""
import shutil
from pathlib import Path

from app.resources import load_resources

def main():
    verified = load_resources()
    target = Path("artifacts/runtime-local")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree("app", target / "app", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    (target / "config").mkdir(exist_ok=True)
    (target / "artifacts").mkdir(exist_ok=True)
    for name in ("requirements.txt", "Dockerfile", ".dockerignore", "config/resources.json"):
        shutil.copy2(name, target / name)
    for path in verified.values():
        shutil.copy2(path, target / "artifacts" / path.name)
    print(target)

if __name__ == "__main__":
    main()

