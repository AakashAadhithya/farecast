"""Model server supervisor: serves the @champion model with ``mlflow models serve``
and hot-swaps it when the champion alias changes.

Why a supervisor?
    ``mlflow models serve`` loads one model version at start-up and never looks again.
    In FareCast the champion changes on its own (automatic retraining) or by operator action
    (rollback), so this small process watches the registry and restarts the MLflow server
    whenever ``models:/farecast@champion`` points to a different version.

It also exposes Prometheus metrics on METRICS_PORT:
    farecast_model_server_up                 1 while /ping answers
    farecast_model_server_version            version number currently served
    farecast_model_server_reloads_total      model swaps (new champion or rollback)
    farecast_model_server_crashes_total      unexpected exits of the serving process
    farecast_model_server_registry_errors_total  failed registry look-ups
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import sys
import time

import requests
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prometheus_client import Counter, Gauge, disable_created_metrics, start_http_server

disable_created_metrics()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - model_server - %(levelname)s - %(message)s"
)
log = logging.getLogger("model_server")

MODEL_NAME = os.environ.get("MODEL_NAME", "farecast")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
SERVE_PORT = int(os.environ.get("SERVE_PORT", "5001"))
METRICS_PORT = int(os.environ.get("METRICS_PORT", "8001"))
POLL_SECONDS = float(os.environ.get("POLL_SECONDS", "30"))
WORKERS = os.environ.get("SERVE_WORKERS", "2")
STARTUP_TIMEOUT_S = 180

UP = Gauge("farecast_model_server_up", "1 while the model server answers /ping")
VERSION = Gauge("farecast_model_server_version", "Model version currently served")
RELOADS = Counter("farecast_model_server_reloads_total", "Times a new model version was loaded")
CRASHES = Counter("farecast_model_server_crashes_total", "Unexpected exits of the serving process")
REGISTRY_ERRORS = Counter("farecast_model_server_registry_errors_total", "Failed registry look-ups")


class Supervisor:
    def __init__(self) -> None:
        self.client = MlflowClient()
        self.proc: subprocess.Popen | None = None
        self.version: str | None = None
        self.stopping = False

    def champion_version(self) -> str | None:
        try:
            return str(self.client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version)
        except MlflowException as exc:
            if "not found" in str(exc).lower() or "RESOURCE_DOES_NOT_EXIST" in str(exc):
                return None
            REGISTRY_ERRORS.inc()
            log.warning("Registry look-up failed: %s", exc)
            return self.version
        except requests.RequestException as exc:
            REGISTRY_ERRORS.inc()
            log.warning("Registry unreachable: %s", exc)
            return self.version

    def ping(self) -> bool:
        try:
            return requests.get(f"http://127.0.0.1:{SERVE_PORT}/ping", timeout=2).status_code == 200
        except requests.RequestException:
            return False

    def stop(self) -> None:
        """Stop the serving process and its uvicorn workers, then wait for the port to free up.

        ``mlflow models serve`` starts uvicorn as a child process, so the whole process group
        is signalled; otherwise an old worker could keep answering on the port.
        """
        if self.proc and self.proc.poll() is None:
            log.info("Stopping model v%s", self.version)
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=20)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc = None
        UP.set(0)
        deadline = time.monotonic() + 15
        while self.ping() and time.monotonic() < deadline:
            time.sleep(0.5)

    def start(self, version: str) -> None:
        uri = f"models:/{MODEL_NAME}/{version}"
        cmd = [
            "mlflow",
            "models",
            "serve",
            "-m",
            uri,
            "-h",
            "0.0.0.0",
            "-p",
            str(SERVE_PORT),
            "-w",
            WORKERS,
            "--env-manager",
            "local",
        ]
        log.info("Starting %s", " ".join(cmd))
        self.proc = subprocess.Popen(
            cmd, stdout=sys.stdout, stderr=sys.stderr, start_new_session=True
        )
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline and self.proc.poll() is None:
            if self.ping():
                self.version = version
                VERSION.set(float(version))
                UP.set(1)
                log.info("Model v%s is serving on port %d", version, SERVE_PORT)
                return
            time.sleep(2)
        log.error("Model v%s did not become ready", version)
        self.stop()

    def run(self) -> None:
        start_http_server(METRICS_PORT)
        log.info(
            "Supervisor watching models:/%s@%s every %.0fs", MODEL_NAME, MODEL_ALIAS, POLL_SECONDS
        )
        while not self.stopping:
            wanted = self.champion_version()
            if wanted is None:
                log.info("No @%s model yet; run the pipeline (dvc repro) to train one", MODEL_ALIAS)
            elif wanted != self.version or self.proc is None:
                if self.version is not None and wanted != self.version:
                    RELOADS.inc()
                    log.info("Champion changed v%s -> v%s; reloading", self.version, wanted)
                self.stop()
                self.start(wanted)
            elif self.proc.poll() is not None:
                CRASHES.inc()
                log.error("Serving process exited unexpectedly; restarting v%s", self.version)
                self.proc = None
                self.start(self.version)
            else:
                UP.set(1 if self.ping() else 0)
            time.sleep(POLL_SECONDS)
        self.stop()


def main() -> None:
    supervisor = Supervisor()

    def handle_signal(signum, frame):
        log.info("Received signal %s; shutting down", signum)
        supervisor.stopping = True
        supervisor.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)
    supervisor.run()


if __name__ == "__main__":
    main()
