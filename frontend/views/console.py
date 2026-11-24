"""Pipeline console: pipeline graph, model in service, drift, jobs, runs and data quality.

The live part refreshes itself every 10 seconds (@st.fragment(run_every=10)). Starting jobs
and rolling back need the operator key.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from farecast_ui import config
from farecast_ui.api import ApiError
from farecast_ui.charts import dag_dot, psi_chart
from farecast_ui.fmt import usd, usd_md
from farecast_ui.session import get_api, operator_key, operator_key_input, show_error

DATA_DOCS_URL = f"{config.BACKEND_PUBLIC_URL}/data-docs/"
GRAFANA_DASHBOARD = f"{config.GRAFANA_URL}/d/farecast-overview/farecast-overview"


def when(iso: str | None) -> str:
    if not iso:
        return "–"
    return datetime.fromisoformat(iso).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def queue_job(job_type: str, month: str | None = None) -> None:
    key = operator_key()
    if not key:
        st.warning("Enter the operator key first.", icon=":material/key:")
        return
    try:
        job = get_api().create_job(job_type, key, month)
        st.success(f"Job {job['id']} queued. The worker picks it up within a few seconds.")
    except ApiError as err:
        show_error(err, "The job was not queued")


def render_model(model: dict) -> None:
    st.markdown("#### Model in service")
    champion, previous = model.get("champion"), model.get("previous")
    tests = model.get("test_metrics") or {}
    live = model.get("live") or {}
    promotion = model.get("promotion") or {}
    c1, c2 = st.columns(2)
    c1.metric("Serving", f"v{champion['version']}" if champion else "no model yet")
    c2.metric("Fallback", f"v{previous['version']}" if previous else "none")
    c1.metric("Fare error (test)", usd((tests.get("fare") or {}).get("mae")))
    duration_mae = (tests.get("duration") or {}).get("mae")
    c2.metric("Time error (test)", "–" if duration_mae is None else f"{duration_mae:.1f} min")
    if live.get("fare_mae") is not None:
        st.caption(
            f"Rider-reported fare error: {usd_md(live['fare_mae'])} over {live['count']} reports"
        )
    else:
        st.caption("No rider reports yet.")
    if promotion.get("decision"):
        st.caption(f"Last training: **{promotion['decision']}** ({promotion.get('reason', '')})")
    if previous:
        with st.popover(f"Roll back to version {previous['version']}", icon=":material/undo:"):
            st.write("Serve the previous model version instead of the current one?")
            if st.button("Yes, roll back", type="primary", key="confirm_rollback"):
                key = operator_key()
                if not key:
                    st.warning("Enter the operator key first.", icon=":material/key:")
                else:
                    try:
                        res = get_api().rollback(key)
                        st.success(
                            f"Rolled back. Version {res['champion']} will be serving within a minute."
                        )
                    except ApiError as err:
                        show_error(err, "Rollback failed")


def render_drift(drift: dict | None, window: dict) -> None:
    st.markdown("#### Drift check")
    if not drift:
        st.info("No drift check yet. Run the pipeline to create one.")
        return
    if drift.get("drift_detected"):
        st.badge("Drift detected", icon=":material/warning:", color="orange")
    else:
        st.badge("No drift", icon=":material/check:", color="green")
    train = window.get("train_months") or []
    st.caption(
        f"{drift.get('incoming_month')} compared with training months "
        f"{train[0] if train else '?'} to {train[-1] if train else '?'}, "
        f"checked {when(drift.get('generated_at'))}"
    )
    for reason in drift.get("reasons", []):
        st.markdown(f"- {reason}")
    thresholds = drift.get("thresholds", {})
    if drift.get("feature_psi"):
        st.altair_chart(
            psi_chart(drift["feature_psi"], thresholds.get("psi", 0.2)), width="stretch"
        )
    ks = (drift.get("target_ks") or {}).get("fare")
    perf = (drift.get("performance") or {}).get("fare") or {}
    st.caption(
        f"Fare distribution shift (KS): {ks if ks is not None else '–'} "
        f"(limit {thresholds.get('ks', '–')}) · fare error this month "
        f"{usd_md(perf.get('incoming_mae'))} vs {usd_md(perf.get('test_mae'))} at test"
    )


def quality_table(dq: dict) -> pd.DataFrame:
    rows = []
    for month, r in dq.get("months", {}).items():
        exp = r.get("expectations") or {}
        hard, soft = exp.get("hard") or {}, exp.get("soft") or {}
        rules = r.get("rejected_by_rule") or {}
        rows.append(
            {
                "Month": month,
                "Rows in": r.get("rows_in"),
                "Out of scope (Flex Fare)": r.get("out_of_scope_rows"),
                "Out of scope %": 100 * r.get("out_of_scope_share", 0.0),
                "In scope": r.get("in_scope_rows"),
                "Rejected by rules": sum(rules.values()),
                "Duplicates removed": r.get("duplicates_removed"),
                "Clean": r.get("rows_out"),
                "Reject rate %": 100 * r.get("reject_rate", 0.0),
                "Top reason": next(iter(rules), "–").replace("_", " "),
                "Hard expectations": f"{hard.get('passed', '–')}/{hard.get('evaluated', '–')}"
                + ("" if hard.get("success", True) else " FAILED"),
                "Soft expectations": f"{soft.get('passed', '–')}/{soft.get('evaluated', '–')}"
                + ("" if soft.get("success", True) else " warning"),
            }
        )
    return pd.DataFrame(rows)


def render_quality(dq: dict | None) -> None:
    st.markdown("#### Data quality")
    if not dq:
        st.info("No validation report yet.")
        return
    st.caption(
        f"{dq.get('total_rows_in', 0):,} rows read, {dq.get('total_out_of_scope', 0):,} out of "
        f"scope (Flex Fare), {dq.get('total_duplicates_removed', 0):,} duplicates removed, "
        f"{dq.get('total_rows_out', 0):,} clean. Reject rate is measured on in-scope rows."
    )
    table = quality_table(dq)
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Out of scope %": st.column_config.NumberColumn(format="%.1f%%"),
            "Reject rate %": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    for month, r in dq.get("months", {}).items():
        exp = r.get("expectations") or {}
        for failure in (exp.get("hard") or {}).get("failed", []):
            st.error(
                f"{month}: hard expectation failed: {failure['expectation']} on {failure['column']}"
            )
        for failure in (exp.get("soft") or {}).get("failed", []):
            st.warning(
                f"{month}: soft expectation {failure['expectation']} on {failure['column']} "
                f"(observed {failure.get('observed_value')})"
            )
    if dq.get("data_docs"):
        st.link_button(
            "Open Data Docs (Great Expectations)", DATA_DOCS_URL, icon=":material/fact_check:"
        )


@st.fragment(run_every=10)
def live_view() -> None:
    api = get_api()
    try:
        status = api.pipeline_status()
        model = api.model()
        runs = api.pipeline_runs(20)
    except ApiError as err:
        show_error(err, "Pipeline status could not be loaded")
        return

    st.markdown("#### Pipeline")
    dag = status.get("dag") or {"nodes": [], "edges": []}
    if dag["nodes"]:
        st.graphviz_chart(dag_dot(dag), width="stretch")
        failed = [n["id"] for n in dag["nodes"] if n.get("status") == "failed"]
        if failed:
            st.error(f"Stage {', '.join(failed)} failed on its last run. See Recent stage runs.")
        else:
            st.caption(
                "Each box is a DVC stage, coloured by its last run (green ok, vermillion failed, "
                "grey not run); arrows show which outputs feed which stage."
            )
    else:
        st.info("No dvc.yaml found.")

    left, right = st.columns(2)
    with left:
        render_model(model)
    with right:
        render_drift(status.get("drift"), status.get("window") or {})

    st.markdown("#### Jobs")
    jobs = status.get("jobs") or []
    if jobs:
        st.dataframe(
            pd.DataFrame(
                {
                    "#": j["id"],
                    "Job": j["job_type"].replace("_", " ")
                    + (
                        f" {j['payload']['month']}" if (j.get("payload") or {}).get("month") else ""
                    ),
                    "Status": j["status"],
                    "Started by": j["source"],
                    "Created": when(j.get("created_at")),
                    "Result": j.get("message") or "",
                }
                for j in jobs
            ),
            hide_index=True,
        )
    else:
        st.caption("No jobs yet.")

    st.markdown("#### Recent stage runs")
    if runs:
        st.dataframe(
            pd.DataFrame(
                {
                    "Stage": r["stage"],
                    "Status": r["status"],
                    "Finished": when(r.get("ended_at")),
                    "Seconds": r.get("duration_s"),
                    "Rows in": r.get("rows_in"),
                    "Rows/s": r.get("throughput_rows_per_s"),
                    "Run": r.get("pipeline_run_id"),
                    "Error": r.get("error") or "",
                }
                for r in runs
            ),
            hide_index=True,
        )
    else:
        st.caption("No stage has run yet.")

    render_quality(status.get("data_quality"))


st.title("Pipeline console")
st.caption("The ML lifecycle behind FareCast: pipeline, model, drift and data quality.")

with st.expander("Operator key and actions", expanded=not operator_key(), icon=":material/key:"):
    operator_key_input()
    try:
        window = get_api().pipeline_status().get("window") or {}
    except ApiError:
        window = {}
    months = window.get("available_months") or []
    a, b, c = st.columns([1, 1, 2])
    if a.button("Run the pipeline", icon=":material/play_arrow:"):
        queue_job("run_pipeline")
    if b.button("Retrain on newest data", icon=":material/model_training:"):
        queue_job("retrain")
    with c:
        month = (
            st.selectbox(
                "Month to check for drift",
                months,
                index=(
                    months.index(window["incoming_month"])
                    if window.get("incoming_month") in months
                    else 0
                ),
                key="drift_month",
            )
            if months
            else None
        )
        if st.button(
            "Check this month for drift", icon=":material/query_stats:", disabled=not month
        ):
            queue_job("ingest_month", month)

links = st.columns(5)
links[0].link_button("MLflow", config.MLFLOW_URL, icon=":material/science:")
links[1].link_button("Grafana", GRAFANA_DASHBOARD, icon=":material/dashboard:")
links[2].link_button(
    "Prometheus alerts", f"{config.PROMETHEUS_URL}/alerts", icon=":material/notifications:"
)
links[3].link_button("API reference", f"{config.BACKEND_PUBLIC_URL}/docs", icon=":material/api:")
links[4].link_button("Data Docs", DATA_DOCS_URL, icon=":material/fact_check:")

live_view()

if config.FRONTEND_TLS:
    # An HTTPS page may not embed the HTTP Grafana page (mixed content), so link to it instead.
    st.link_button(
        "Open the live Grafana dashboard",
        f"{GRAFANA_DASHBOARD}?orgId=1&refresh=10s",
        icon=":material/dashboard:",
        key="grafana_link",
    )
    st.caption("This app is served over HTTPS and Grafana over HTTP, so it opens in a new tab.")
elif st.toggle("Show the live Grafana dashboard here", key="show_grafana"):
    st.iframe(f"{GRAFANA_DASHBOARD}?orgId=1&kiosk&refresh=10s", height=900)
