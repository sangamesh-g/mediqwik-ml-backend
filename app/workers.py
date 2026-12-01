import os
from contextlib import closing

from celery import Celery

from app.references import connect
from app.resources import load_resources

shared = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
celery = Celery("mediqwik", broker=os.getenv("CELERY_BROKER_URL", shared),
                backend=os.getenv("CELERY_RESULT_BACKEND", shared))
celery.conf.update(task_serializer="json", result_serializer="json", accept_content=["json"],
                   result_expires=3600, broker_connection_timeout=2,
                   redis_socket_connect_timeout=2, redis_socket_timeout=2,
                   result_backend_transport_options={"retry_policy": {"timeout": 2}},
                   broker_transport_options={"socket_connect_timeout": 2, "socket_timeout": 2,
                                             "retry_on_timeout": False, "max_retries": 0})

@celery.task
def reference_audit():
    resources = load_resources()
    if "ddi" not in resources:
        return {"ddi_available": False}
    with closing(connect(resources["ddi"])) as db:
        rows = db.execute("SELECT COUNT(*) FROM interaction").fetchone()[0]
    return {"ddi_available": True, "source_rows": rows}

