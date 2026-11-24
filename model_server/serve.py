"""Model server supervisor: serves the @champion model with ``mlflow models serve``
and hot-swaps it when the champion alias changes.

Why a supervisor?
    ``mlflow models serve`` loads one model version at start-up and never looks again.
    In FareCast the champion changes on its own (automatic retraining) or by operator action
    (rollback), so this small process watches the registry and restarts the MLflow server
    whenever ``models:/farecast@champion`` points to a different version.

Post-deployment smoke test (DA3408 Module 4): after loading a new champion it sends one
fixed request and checks HTTP 200, that the answer's ``model_run_id`` is the champion
version's run ID (/ping alone can be answered by an old process still holding the port),
a fare between $3 and $500 and a latency under 2 s. If any check fails, it moves
``@champion`` back to the version that was serving before, restarts it and counts an
automatic rollback.

It also exposes Prometheus metrics on METRICS_PORT:
    farecast_model_server_up                 1 while /ping answers
    farecast_model_server_version            version number currently served
    farecast_model_server_reloads_total      model swaps (new champion or rollback)
    farecast_model_server_crashes_total      unexpected exits of the serving process
    farecast_model_server_registry_errors_total  failed registry look-ups
    farecast_model_server_rollbacks_total    automatic rollbacks after a failed smoke test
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
SMOKE_MAX_LATENCY_S = float(os.environ.get("SMOKE_MAX_LATENCY_S", "2"))
SMOKE_FARE_RANGE = (3.0, 500.0)
SMOKE_REQUEST = {  # a fixed, ordinary trip: Midtown to JFK on a weekday evening
    "dataframe_records": [
        {
            "pickup_zone_id": 161,
            "dropoff_zone_id": 132,
            "pickup_datetime": "2024-06-14T17:30:00",
            "passenger_count": 1,
        }
    ],
    "params": {"explain": False},
}

UP = Gauge("farecast_model_server_up", "1 while the model server answers /ping")
VERSION = Gauge("farecast_model_server_version", "Model version currently served")
RELOADS = Counter("farecast_model_server_reloads_total", "Times a new model version was loaded")
CRASHES = Counter("farecast_model_server_crashes_total", "Unexpected exits of the serving process")
REGISTRY_ERRORS = Counter("farecast_model_server_registry_errors_total", "Failed registry look-ups")
ROLLBACKS = Counter(
    "farecast_model_server_rollbacks_total",
    "Automatic rollbacks after a failed post-deployment smoke test",
)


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

    def expected_run_id(self, version: str) -> str | None:
        try:
            return self.client.get_model_version(MODEL_NAME, version).run_id
        except (MlflowException, requests.RequestException) as exc:
            REGISTRY_ERRORS.inc()
            log.warning("Could not read the run ID of v%s: %s", version, exc)
            return None

    def smoke_test(self, version: str) -> tuple[bool, str]:
        """Send the fixed smoke request to the freshly started server; return (passed, detail)."""
        if self.proc is None or self.version != version:
            return False, f"v{version} did not start"
        expected = self.expected_run_id(version)
        start = time.perf_counter()
        try:
            resp = requests.post(
                f"http://127.0.0.1:{SERVE_PORT}/invocations", json=SMOKE_REQUEST, timeout=10
            )
        except requests.RequestException as exc:
            return False, f"request failed: {exc}"
        latency = time.perf_counter() - start
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
        try:
            answer = resp.json()["predictions"][0]
            fare = float(answer["fare_estimate"])
        except (ValueError, KeyError, IndexError, TypeError):
            return False, f"malformed answer: {resp.text[:200]}"
        served_run = answer.get("model_run_id")
        if not expected or served_run != expected:
            return False, f"served model_run_id {served_run!r} is not v{version}'s run {expected!r}"
        if not SMOKE_FARE_RANGE[0] <= fare <= SMOKE_FARE_RANGE[1]:
            return False, f"fare {fare:.2f} outside {SMOKE_FARE_RANGE}"
        if latency >= SMOKE_MAX_LATENCY_S:
            return False, f"latency {latency:.2f}s >= {SMOKE_MAX_LATENCY_S}s"
        return True, f"fare ${fare:.2f}, {1000 * latency:.0f} ms, run {served_run}"

    def deploy(self, wanted: str) -> None:
        """Serve ``wanted``; smoke-test it and roll back to the old version if it fails."""
        previous = self.version
        self.stop()
        self.start(wanted)
        passed, detail = self.smoke_test(wanted)
        if passed:
            log.info("Smoke test of v%s passed (%s)", wanted, detail)
            return
        log.error("Smoke test of v%s failed: %s", wanted, detail)
        if previous is None or previous == wanted:
            log.error("No earlier version to roll back to; leaving v%s as it is", wanted)
            return
        try:
            self.client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, previous)
        except (MlflowException, requests.RequestException) as exc:
            REGISTRY_ERRORS.inc()
            log.error("Rollback failed: could not move @%s to v%s: %s", MODEL_ALIAS, previous, exc)
            return
        ROLLBACKS.inc()
        log.warning(
            "Automatic rollback: @%s moved back from v%s to v%s", MODEL_ALIAS, wanted, previous
        )
        self.stop()
        self.start(previous)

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
                self.deploy(wanted)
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
