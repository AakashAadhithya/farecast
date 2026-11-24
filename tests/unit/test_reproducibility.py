"""Unit tests: environment files (Conda, MLproject) and MLflow autologging switches."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def pins(lines):
    return {ln.split("==")[0]: ln for ln in lines if "==" in ln}


def test_u25_environment_files_match_requirements():
    """environment.yml mirrors requirements.txt; python_env.yaml lists dependencies
    explicitly (no -r/-e) with the same pins; MLproject commands use PYTHONPATH=src."""
    reqs = pins(
        ln.split("#")[0].strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()
    )
    conda = yaml.safe_load((ROOT / "environment.yml").read_text())
    assert "python=3.11" in conda["dependencies"] and "openjdk=17" in conda["dependencies"]
    pip_section = next(d["pip"] for d in conda["dependencies"] if isinstance(d, dict))
    assert pins(pip_section) == reqs
    python_env = yaml.safe_load((ROOT / "python_env.yaml").read_text())
    deps = python_env["dependencies"]
    assert not any(d.startswith(("-r", "-e")) for d in deps)
    assert all(reqs[name] == line for name, line in pins(deps).items())
    project = yaml.safe_load((ROOT / "MLproject").read_text())
    assert all(
        ep["command"].startswith("PYTHONPATH=src ") for ep in project["entry_points"].values()
    )


def test_u26_autolog_switch(monkeypatch):
    """train.autolog turns on sklearn and LightGBM autologging without models or datasets."""
    from farecast.models import train

    calls = []
    monkeypatch.setattr(train.mlflow.sklearn, "autolog", lambda **kw: calls.append(("sk", kw)))
    monkeypatch.setattr(train.mlflow.lightgbm, "autolog", lambda **kw: calls.append(("lgb", kw)))
    train.enable_autolog(False)
    assert calls == []
    train.enable_autolog(True)
    expected = {"log_models": False, "log_datasets": False, "silent": True}
    assert calls == [("sk", expected), ("lgb", expected)]


def test_u27_params_layout_survives_dvc_exp_run():
    """`dvc exp run -S` drops a full-line comment that directly follows a block list, so
    params.yaml must never put one there (lists are followed by keys with inline comments)."""
    lines = (ROOT / "params.yaml").read_text().splitlines()
    previous = ""
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            assert not previous.startswith("- "), f"line {number}: comment right after a list"
        previous = stripped
