"""Run an isolated loopback Redis, Celery worker and API integration benchmark."""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil
from fastapi.testclient import TestClient
from redis import Redis
from redis.exceptions import RedisError

def wait_for(predicate, seconds=15):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.1)
    raise TimeoutError("Local integration dependency did not become ready")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--redis-port", type=int, default=16379)
    port = parser.parse_args().redis_port
    out = Path("artifacts")
    exe = shutil.which("redis-server")
    if not exe:
        raise RuntimeError("redis-server is required for this smoke test")
    os.environ.update(REDIS_URL=f"redis://127.0.0.1:{port}/0",
                      CELERY_BROKER_URL=f"redis://127.0.0.1:{port}/1",
                      CELERY_RESULT_BACKEND=f"redis://127.0.0.1:{port}/2",
                      RESEARCH_API_KEY="local-fictional-smoke-key")
    from app.main import app

    connection = Redis.from_url(os.environ["REDIS_URL"], socket_timeout=.2, socket_connect_timeout=.2)
    def redis_ping():
        try:
            return connection.ping()
        except RedisError:
            return False

    if redis_ping():
        raise RuntimeError("Smoke-test port already in use")
    with (out / "redis-smoke.log").open("w") as redis_log, (out / "celery-smoke.log").open("w") as worker_log:
        server = subprocess.Popen([exe, "--bind", "127.0.0.1", "--port", str(port), "--save", "",
                                   "--appendonly", "no", "--dir", str(out.resolve())], stdout=redis_log,
                                  stderr=subprocess.STDOUT)
        worker = None
        try:
            wait_for(redis_ping)
            worker = subprocess.Popen([sys.executable, "-m", "celery", "-A", "app.workers", "worker",
                                       "--pool=solo", "--loglevel=INFO"], stdout=worker_log,
                                      stderr=subprocess.STDOUT)
            with TestClient(app, headers={"X-Research-Key": os.environ["RESEARCH_API_KEY"]}) as client:
                wait_for(lambda: client.get("/ready").status_code == 200)
                job = client.post("/api/v1/jobs/reference-audit")
                job.raise_for_status()
                job_id = job.json()["id"]
                url = f"/api/v1/jobs/{job_id}"
                wait_for(lambda: client.get(url).json().get("state") == "SUCCESS")
                result = client.get(url).json()["result"]
                assert result["ddi_available"]
                elapsed = []
                for _ in range(50):
                    began = time.perf_counter()
                    reply = client.post("/api/v1/assess", json={"symptoms":
                        "For several weeks my skin has developed thick dry silver scales with itchy red plaques on my elbows and knees."})
                    elapsed.append((time.perf_counter() - began) * 1000)
                    assert reply.status_code == 200
                assert connection.get("mediqwik:prediction_rate") == b"50"
                import gc
                gc.collect()
                server.terminate()
                server.wait(timeout=5)
                alarm = client.post("/api/v1/assess", json={"symptoms": "Hard to speak and I can't breathe."})
                assert alarm.json()["routing"] == "emergency"
                reply = client.post("/api/v1/assess", json={"symptoms": "Itchy rash on hands."})
                assert reply.status_code == 200
                report = {"requests": len(elapsed), "p50_ms": statistics.median(elapsed),
                          "p95_ms": sorted(elapsed)[47], "rss_mib": psutil.Process().memory_info().rss / 1024**2,
                          "worker_tree_rss_mib": sum(p.memory_info().rss for p in
                              [psutil.Process(worker.pid), *psutil.Process(worker.pid).children(recursive=True)]) / 1024**2,
                          "celery_result": result, "redis_failure_and_emergency_verified": True}
                Path("results/local_integration.json").write_text(json.dumps(report, indent=2))
                print(json.dumps(report))
        finally:
            for process in (worker, server):
                if process is not None and process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)
            connection.close()

if __name__ == "__main__":
    main()



