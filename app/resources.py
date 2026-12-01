"""Resolve only operator-configured, integrity-pinned reference artifacts."""
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import httpx

class ResourceError(RuntimeError):
    pass

def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
            return False
    if entry["format"] == "sqlite":
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                return db.execute("PRAGMA quick_check").fetchone() == ("ok",)
        except sqlite3.Error:
            return False
    return entry["format"] == "joblib"

def resolve(entry, root):
    path = (root / entry["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ResourceError("resource path escapes configured root")
    if verify(path, entry):
        return path
    provider = entry["provider"]
    if provider == "local":
        raise ResourceError("local resource missing or failed integrity check")
    url = os.getenv(entry.get("url_env", ""), entry.get("url", ""))
    if provider == "drive":
        file_id = os.getenv(entry.get("file_id_env", ""), entry.get("file_id", ""))
        if not re.fullmatch(r"[\w-]{10,}", file_id):
            raise ResourceError("invalid Drive file ID")
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download"
    elif provider not in {"https", "s3_presigned"}:
        raise ResourceError("unsupported provider")
    allowed_hosts = entry.get("allowed_hosts", [])
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in allowed_hosts or parsed.username or parsed.password:
        raise ResourceError("resource URL outside configured HTTPS allowlist")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temporary = Path(output.name)
                with httpx.stream("GET", url, timeout=15, follow_redirects=False) as response:
                    response.raise_for_status()
                    remaining = entry["size"]
                    deadline = time.monotonic() + 120
                    for chunk in response.iter_bytes():
                        remaining -= len(chunk)
                        if remaining < 0 or time.monotonic() > deadline:
                            raise ResourceError("download exceeded declared size or deadline")
                        output.write(chunk)
            if not verify(temporary, entry):
                raise ResourceError("download failed integrity check")
            temporary.replace(path)
            return path
        except (httpx.HTTPError, ResourceError, OSError):
            if attempt < 2:
                time.sleep(.25 * (2 ** attempt))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise ResourceError("verified resource unavailable")

def load_resources():
    root = Path(os.getenv("RESOURCE_ROOT", ".")).resolve()
    manifest = Path(os.getenv("RESOURCE_MANIFEST", "config/resources.json"))
    entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if entries["manifest_version"] != 1:
        raise ResourceError("unsupported manifest version")
    resolved = {}
    for name, original in entries["resources"].items():
        entry = dict(original)
        override = os.getenv(f"{name.upper()}_PROVIDER")
        if override:
            entry["provider"] = override
        if hosts := os.getenv(f"{name.upper()}_ALLOWED_HOSTS"):
            entry["allowed_hosts"] = [host.strip().lower() for host in hosts.split(",")]
        try:
            resolved[name] = resolve(entry, root)
        except ResourceError:
            if entry["required"]:
                raise
    return resolved




