"""Turn the pytest JUnit XML (reports/junit.xml) into docs/test_report.md.

Run after the tests:  python -m pytest --junitxml=reports/junit.xml && python scripts/make_test_report.py
(``make test`` does both.)
"""

from __future__ import annotations

import platform
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUNIT = ROOT / "reports" / "junit.xml"
OUT = ROOT / "docs" / "test_report.md"
SUITES = {
    "u": "Unit",
    "w": "Unit (worker)",
    "i": "Integration",
    "b": "Backend API",
    "a": "Acceptance",
}


def case_id(name: str) -> str:
    m = re.match(r"test_([a-z])(\d+)_", name)
    return f"{m.group(1).upper()}{m.group(2)}" if m else "-"


def main() -> None:
    root = ET.parse(JUNIT).getroot()
    rows, counts = [], {"passed": 0, "failed": 0, "skipped": 0}
    for case in root.iter("testcase"):
        name = case.get("name", "")
        if case.find("failure") is not None or case.find("error") is not None:
            result = "failed"
            node = case.find("failure") if case.find("failure") is not None else case.find("error")
            note = (node.get("message") or "").splitlines()[0][:120] if node is not None else ""
        elif case.find("skipped") is not None:
            result, note = "skipped", (case.find("skipped").get("message") or "")[:120]
        else:
            result, note = "passed", ""
        counts[result] += 1
        cid = case_id(name)
        suite = SUITES.get(cid[0].lower(), "Other") if cid != "-" else "Other"
        rows.append((cid, suite, name, result, f"{float(case.get('time', 0)):.2f}", note))

    total = sum(counts.values())
    executed = counts["passed"] + counts["failed"]
    verdict = "MET" if counts["failed"] == 0 and counts["passed"] > 0 else "NOT MET"
    lines = [
        "# FareCast test report",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} on Python {platform.python_version()} "
        f"({platform.system()} {platform.machine()}) from `reports/junit.xml`.",
        "",
        "## Summary",
        "",
        "| Total | Passed | Failed | Skipped | Pass rate (executed) |",
        "|---|---|---|---|---|",
        f"| {total} | {counts['passed']} | {counts['failed']} | {counts['skipped']} | "
        f"{100 * counts['passed'] / executed if executed else 0:.1f}% |",
        "",
        f'Acceptance criterion "all executed test cases pass" (docs/test_plan.md, section 5): **{verdict}**.',
        "Skipped acceptance tests need a real pipeline run (`dvc repro`) to have produced reports.",
        "",
        "## Test cases",
        "",
        "| ID | Suite | Test | Result | Seconds | Note |",
        "|---|---|---|---|---|---|",
    ]
    for cid, suite, name, result, secs, note in sorted(rows):
        lines.append(
            f"| {cid} | {suite} | `{name}` | {result} | {secs} | {note.replace('|', '/')} |"
        )
    OUT.write_text("\n".join(lines) + "\n")
    print(
        f"Wrote {OUT}: {counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped"
    )


if __name__ == "__main__":
    main()
