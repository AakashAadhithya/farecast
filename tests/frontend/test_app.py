"""Frontend tests: the Streamlit pages with a faked API client (streamlit.testing.v1.AppTest),
plus the REST client and the pipeline-graph builder on their own."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from farecast_ui.api import ApiClient, ApiError
from farecast_ui.charts import dag_dot

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
ZONES = [
    {"id": 161, "name": "Midtown Center", "borough": "Manhattan"},
    {"id": 230, "name": "Times Sq/Theatre District", "borough": "Manhattan"},
    {"id": 132, "name": "JFK Airport", "borough": "Queens"},
]
PREDICTION = {
    "prediction_id": "p" * 32,
    "fare": {"estimate": 85.94, "low": 82.61, "high": 90.37},
    "duration": {"estimate": 72.9, "low": 68.5, "high": 79.0},
    "fare_baseline": 23.58,
    "explanation": [
        {"factor": "Route and distance", "impact": 58.87},
        {"factor": "Airport trip", "impact": -0.13},
    ],
    "pickup_zone": "Times Sq/Theatre District, Manhattan",
    "dropoff_zone": "JFK Airport, Queens",
    "model_version": "2",
    "model_run_id": "abc123def456789",
    "latency_ms": 77.0,
}
NODES = [
    {"id": "validate", "status": "success", "duration_s": 88.7, "throughput_rows_per_s": 355610.7},
    {"id": "featurize", "status": "failed", "duration_s": 3.0, "error": "FeatureError: boom"},
    {"id": "train", "status": "never_run"},
]
STATUS = {
    "dag": {
        "nodes": NODES,
        "edges": [{"from": "validate", "to": "featurize"}, {"from": "featurize", "to": "train"}],
    },
    "window": {
        "train_months": ["2024-01", "2024-06"],
        "incoming_month": "2024-06",
        "available_months": ["2024-06", "2025-01"],
    },
    "drift": {
        "incoming_month": "2025-01",
        "generated_at": "2026-11-24T09:14:33+00:00",
        "drift_detected": True,
        "reasons": ["fare MAE rose 30.0% (> 23%)"],
        "feature_psi": {"pickup_hour": 0.01, "pu_borough": 0.31},
        "target_ks": {"fare": 0.04},
        "performance": {"fare": {"incoming_mae": 3.6, "test_mae": 2.9}},
        "thresholds": {"psi": 0.2, "ks": 0.05, "max_mae_increase": 0.23},
    },
    "data_quality": {
        "total_rows_in": 1000,
        "total_out_of_scope": 100,
        "total_duplicates_removed": 2,
        "total_rows_out": 830,
        "data_docs": "reports/data_docs/index.html",
        "months": {
            "2024-01": {
                "rows_in": 1000,
                "out_of_scope_rows": 100,
                "out_of_scope_share": 0.1,
                "in_scope_rows": 900,
                "rejected_by_rule": {"fare_out_of_range": 68},
                "duplicates_removed": 2,
                "rows_out": 830,
                "reject_rate": 0.0778,
                "expectations": {
                    "hard": {"success": True, "evaluated": 18, "passed": 18, "failed": []},
                    "soft": {
                        "success": False,
                        "evaluated": 3,
                        "passed": 2,
                        "failed": [
                            {
                                "expectation": "expect_column_mean_to_be_between",
                                "column": "rider_fare",
                                "observed_value": 31.2,
                            }
                        ],
                    },
                },
            }
        },
    },
    "jobs": [
        {
            "id": 7,
            "job_type": "ingest_month",
            "payload": {"month": "2025-01"},
            "status": "succeeded",
            "source": "console",
            "created_at": "2026-11-24T09:00:00+00:00",
            "message": "ok",
        }
    ],
}
MODEL = {
    "champion": {"version": "2"},
    "previous": {"version": "1"},
    "test_metrics": {"fare": {"mae": 2.9}, "duration": {"mae": 4.1}},
    "promotion": {"decision": "promoted", "reason": "fare MAE 2.9 <= champion 3.1"},
    "live": {"fare_mae": None, "count": 0},
}
RUNS = [
    {
        "stage": "validate",
        "status": "success",
        "ended_at": "2026-11-24T09:00:00+00:00",
        "duration_s": 88.7,
        "rows_in": 31530119,
        "throughput_rows_per_s": 355610.7,
        "pipeline_run_id": "manual-1",
    },
]


class FakeApi:
    """Records calls; ``fail`` makes predict raise the given ApiError."""

    def __init__(self, fail: ApiError | None = None):
        self.fail, self.calls = fail, []

    def zones(self):
        return ZONES

    def predict(self, trip):
        self.calls.append(("predict", trip))
        if self.fail:
            raise self.fail
        return PREDICTION

    def feedback(self, prediction_id, fare, duration):
        self.calls.append(("feedback", prediction_id, fare, duration))
        return {"feedback_id": 1, "fare_error": 3.06, "live_fare_mae": 3.06, "feedback_count": 1}

    def pipeline_status(self):
        return STATUS

    def pipeline_runs(self, limit=20):
        return RUNS

    def model(self):
        return MODEL

    def create_job(self, job_type, api_key, month=None):
        self.calls.append(("job", job_type, api_key, month))
        return {"id": 8, "job_type": job_type}

    def rollback(self, api_key):
        self.calls.append(("rollback", api_key))
        return {"champion": "1", "previous": "2"}


def page(name: str, api: FakeApi) -> AppTest:
    at = AppTest.from_file(str(FRONTEND / "views" / f"{name}.py"), default_timeout=30)
    at.session_state["api"] = api
    return at.run()


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label.startswith(label))


def test_f01_estimator_lists_zones_and_asks_for_both_areas():
    at = page("estimate", FakeApi())
    assert not at.exception and at.title[0].value == "Estimate a trip"
    assert at.selectbox(key="pickup").options == [
        "Midtown Center (Manhattan)",
        "Times Sq/Theatre District (Manhattan)",
        "JFK Airport (Queens)",
    ]
    button(at, "Estimate").click().run()
    assert "Choose both a pickup and a drop-off area" in at.warning[0].value


def test_f02_estimate_end_to_end():
    """Selections become one REST call; fare, time, ranges and the 'why' chart are shown."""
    api = FakeApi()
    at = page("estimate", api)
    at.selectbox(key="pickup").set_value(230)
    at.selectbox(key="dropoff").set_value(132)
    at.number_input(key="pax").set_value(2)
    button(at, "Estimate").click().run()
    assert not at.exception
    trip = api.calls[0][1]
    assert trip["pickup_zone_id"] == 230 and trip["dropoff_zone_id"] == 132
    assert trip["passenger_count"] == 2 and len(trip["pickup_datetime"]) == 19
    assert [m.value for m in at.metric] == ["$85.94", "73 min"]
    captions = " ".join(c.value for c in at.caption)
    # Dollar signs are escaped in Markdown captions (a bare $...$ would render as LaTeX).
    assert "\\$82.61 to \\$90.37" in captions and "68 to 79 min" in captions
    assert "Model version 2" in captions
    assert len(at.get("vega_lite_chart")) == 1  # Why this price


def test_f03_api_errors_are_explained():
    api = FakeApi(fail=ApiError("The prediction service is starting up.", 503))
    at = page("estimate", api)
    at.selectbox(key="pickup").set_value(230)
    at.selectbox(key="dropoff").set_value(132)
    button(at, "Estimate").click().run()
    assert "No estimate this time: The prediction service is starting up." in at.error[0].value
    assert not at.metric


def test_f04_feedback_form():
    api = FakeApi()
    at = page("estimate", api)
    at.selectbox(key="pickup").set_value(230)
    at.selectbox(key="dropoff").set_value(132)
    button(at, "Estimate").click().run()
    button(at, "Send actual fare").click().run()
    assert "Enter the fare you paid" in at.warning[0].value
    at.number_input(key="actual_fare").set_value(89.0)
    button(at, "Send actual fare").click().run()
    assert ("feedback", "p" * 32, 89.0, None) in api.calls
    assert "off by \\$3.06" in at.success[0].value


def test_f05_console_shows_dag_quality_and_drift():
    at = page("console", FakeApi())
    assert not at.exception
    dot = at.get("graphviz_chart")[0].proto.spec
    assert '"validate" -> "featurize"' in dot and "#009E73" in dot and "#D55E00" in dot
    assert "355,611 rows/s" in dot and "not run yet" in dot
    assert "Stage featurize failed" in at.error[0].value
    quality = next(df.value for df in at.dataframe if "Out of scope (Flex Fare)" in df.value)
    row = quality.iloc[0]
    assert row["Out of scope (Flex Fare)"] == 100 and row["Duplicates removed"] == 2
    assert row["Hard expectations"] == "18/18" and row["Soft expectations"] == "2/3 warning"
    assert any("soft expectation" in w.value for w in at.warning)
    assert len(at.get("vega_lite_chart")) == 1  # PSI bars with the limit line
    assert any("fare MAE rose" in m.value for m in at.markdown)


def test_f06_console_actions_need_the_operator_key():
    api = FakeApi()
    at = page("console", api)
    button(at, "Run the pipeline").click().run()
    assert "Enter the operator key first." in at.warning[0].value
    assert not [c for c in api.calls if c[0] == "job"]
    at.text_input(key="operator_key_input").set_value("secret").run()
    at.selectbox(key="drift_month").set_value("2025-01")
    button(at, "Check this month for drift").click().run()
    assert ("job", "ingest_month", "secret", "2025-01") in api.calls
    at.button(key="confirm_rollback").click().run()
    assert ("rollback", "secret") in api.calls


def test_f07_manual_page_shows_the_user_manual():
    at = AppTest.from_file(str(FRONTEND / "views" / "manual.py")).run()
    text = " ".join(m.value for m in at.markdown)
    assert not at.exception and "FareCast" in text


def test_f08_navigation_opens_the_estimator_first():
    at = AppTest.from_file(str(FRONTEND / "app.py"), default_timeout=30)
    at.session_state["api"] = FakeApi()
    at.run()
    assert not at.exception and at.title[0].value == "Estimate a trip"


class FakeSession(requests.Session):
    def __init__(self, responses):
        super().__init__()
        self.responses, self.sent = list(responses), []

    def request(self, method, url, headers=None, **kwargs):
        self.sent.append((method, url, {**self.headers, **(headers or {})}, kwargs))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        resp = requests.Response()
        resp.status_code, resp._content = item
        return resp


def test_f09_api_client_headers_and_error_messages():
    session = FakeSession(
        [
            (200, b'[{"id": 1}]'),
            (204, b""),
            (401, b'{"error": "unauthorized", "message": "A valid API key is required"}'),
            (
                422,
                b'{"error": "invalid_input", "message": "Some inputs are not valid", "detail": "passenger_count: too big"}',
            ),
            requests.ConnectionError("refused"),
            (500, b"oops"),
        ]
    )
    api = ApiClient("http://backend:8000/", "session-1", session=session)
    assert api.zones() == [{"id": 1}]
    assert api.create_job("retrain", "k") is None
    method, url, headers, _ = session.sent[1]
    assert url == "http://backend:8000/api/v1/pipeline/jobs" and headers["X-API-Key"] == "k"
    assert all(h["X-Client-Id"] == "session-1" for _, _, h, _ in session.sent)
    with pytest.raises(ApiError, match="operator key is missing or wrong"):
        api.rollback("bad")
    with pytest.raises(ApiError, match="passenger_count: too big"):
        api.predict({})
    with pytest.raises(ApiError, match="cannot be reached"):
        api.health()
    with pytest.raises(ApiError, match=r"Unexpected error from FareCast \(500\)"):
        api.model()


def test_f10_dag_dot_colours_and_labels():
    dot = dag_dot(STATUS["dag"])
    assert dot.startswith("digraph pipeline") and dot.count("->") == 2
    assert 'tooltip="FeatureError: boom"' in dot and "88.7 s (ok)" in dot


def test_f11_console_links_grafana_when_served_over_https(monkeypatch):
    """With FRONTEND_TLS the Grafana dashboard is a link (an HTTPS page cannot embed HTTP)."""
    from farecast_ui import config

    at = page("console", FakeApi())
    assert [t.label for t in at.toggle] == ["Show the live Grafana dashboard here"]
    monkeypatch.setattr(config, "FRONTEND_TLS", True)
    at = page("console", FakeApi())
    assert not at.toggle
    links = {b.proto.label: b.proto.url for b in at.get("link_button")}
    assert links["Open the live Grafana dashboard"].startswith(config.GRAFANA_URL)
