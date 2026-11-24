"""Edit params.yaml programmatically while keeping its comments and layout.

The retraining worker changes the pipeline only through params.yaml, never by passing
hidden arguments. That way every automated retrain is an ordinary, reviewable change:
a params.yaml diff, a dvc.lock update and a git commit.
"""

from __future__ import annotations

import re
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedSeq

from farecast.exceptions import ConfigError

MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _yaml() -> YAML:
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 120
    return yaml


def _flow_list(items: list[str]) -> CommentedSeq:
    seq = CommentedSeq(items)
    seq.fa.set_flow_style()
    return seq


def validate_month(month: str) -> str:
    """Raise ConfigError unless ``month`` looks like YYYY-MM."""
    if not isinstance(month, str) or not MONTH_PATTERN.match(month):
        raise ConfigError(f"Invalid month '{month}', expected YYYY-MM")
    return month


def set_incoming_month(path: Path, month: str) -> dict:
    """Make ``month`` the monitored month, adding it to available_months if needed."""
    validate_month(month)
    yaml = _yaml()
    doc = yaml.load(path.read_text())
    data = doc["data"]
    available = list(data["available_months"])
    added = month not in available
    if added:
        data["available_months"] = _flow_list(sorted(available + [month]))
    old = str(data["incoming_month"])
    data["incoming_month"] = month
    with open(path, "w") as f:
        yaml.dump(doc, f)
    return {"incoming_month": month, "previous_incoming_month": old, "added_to_available": added}


def roll_train_window(path: Path) -> dict:
    """Move the training window to the latest ``retrain.window_months`` months up to the incoming one.

    Example: available = 2024-01..2024-06 and 2025-01..03, incoming = 2025-01, window = 6
    gives train_months = 2024-02..2024-06 + 2025-01.
    """
    yaml = _yaml()
    doc = yaml.load(path.read_text())
    data = doc["data"]
    window = int(doc["retrain"]["window_months"])
    incoming = str(data["incoming_month"])
    eligible = sorted(m for m in data["available_months"] if str(m) <= incoming)
    new_window = [str(m) for m in eligible[-window:]]
    old_window = [str(m) for m in data["train_months"]]
    changed = new_window != old_window
    if changed:
        data["train_months"] = _flow_list(new_window)
        with open(path, "w") as f:
            yaml.dump(doc, f)
    return {"train_months": new_window, "previous_train_months": old_window, "changed": changed}
