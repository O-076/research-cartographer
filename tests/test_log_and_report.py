"""Console log formatter extras and the usage report per paper and purpose."""

import json
import logging
import sys

from scripts import usage_report
from src.api.main import ExtraFieldsFormatter

_FORMAT = "%(levelname)s | %(name)s | %(message)s"


def _record(extra: dict | None = None, exc_info=None) -> logging.LogRecord:
    return logging.getLogger("src.agents.comparator").makeRecord(
        "src.agents.comparator",
        logging.INFO,
        __file__,
        1,
        "Candidate pairs after pre-filter",
        (),
        exc_info,
        extra=extra,
    )


def test_formatter_appends_extra_fields():
    line = ExtraFieldsFormatter(_FORMAT).format(
        _record({"pair_count": 42, "paper_id": "paper-A"})
    )
    assert line == (
        "INFO | src.agents.comparator | Candidate pairs after pre-filter"
        " | pair_count=42 paper_id=paper-A"
    )


def test_formatter_leaves_plain_lines_unchanged():
    line = ExtraFieldsFormatter(_FORMAT).format(_record())
    assert line == "INFO | src.agents.comparator | Candidate pairs after pre-filter"


def test_formatter_puts_extras_before_traceback():
    try:
        raise ValueError("boom")
    except ValueError:
        line = ExtraFieldsFormatter(_FORMAT).format(_record({"error": "boom"}, sys.exc_info()))
    first, rest = line.split("\n", 1)
    assert first.endswith("| error=boom")
    assert "ValueError: boom" in rest


def test_usage_report_totals_per_paper_and_purpose(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = [
        ("paper-A", "extract_claims"),
        ("paper-A", "compare_pairs"),
        ("paper-A", "compare_pairs"),
        ("paper-B", "compare_pairs"),
    ]
    lines = [
        json.dumps({"paper_id": p, "purpose": u, "agent": "a", "model": "m", "status": "ok"})
        for p, u in rows
    ]
    (run_dir / "usage.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["usage_report.py", str(run_dir)])

    usage_report.main()

    out = capsys.readouterr().out
    section = out.split("Totals per paper and purpose\n", 1)[1].split("\n\n", 1)[0]
    table = [line.split()[:3] for line in section.splitlines()[1:]]
    assert table == [
        ["paper-A", "compare_pairs", "2"],
        ["paper-A", "extract_claims", "1"],
        ["paper-B", "compare_pairs", "1"],
    ]
