"""Per-session state: the API client (with its X-Client-Id), zones and the operator key."""

from __future__ import annotations

import uuid

import streamlit as st

from farecast_ui import config
from farecast_ui.api import ApiClient, ApiError

OPERATOR_KEY = "operator_key"


def get_api() -> ApiClient:
    """The session's API client. Tests put a fake client in ``st.session_state["api"]``."""
    if "api" not in st.session_state:
        st.session_state.setdefault("client_id", uuid.uuid4().hex)
        st.session_state["api"] = ApiClient(
            config.BACKEND_URL, st.session_state["client_id"], config.REQUEST_TIMEOUT_S
        )
    return st.session_state["api"]


def get_zones() -> list[dict]:
    """Taxi zones, fetched once per session. Raises ApiError if the backend is down."""
    if "zones" not in st.session_state:
        st.session_state["zones"] = get_api().zones()
    return st.session_state["zones"]


def operator_key() -> str:
    return st.session_state.get(OPERATOR_KEY, "")


def _save_key() -> None:
    st.session_state[OPERATOR_KEY] = st.session_state.get("operator_key_input", "").strip()


def operator_key_input() -> None:
    """Password field; the key is kept in session_state while the browser tab is open."""
    st.text_input(
        "Operator key",
        type="password",
        key="operator_key_input",
        value=operator_key(),
        on_change=_save_key,
        help="Needed to start pipeline jobs and to roll back the model. Ask the project owner.",
    )


def show_error(err: ApiError, what: str) -> None:
    st.error(f"{what}: {err.message}", icon=":material/error:")
