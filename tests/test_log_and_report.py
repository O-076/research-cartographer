"""Console log formatter extras, shared log setup and the usage report per paper and purpose."""

import json
import logging
import sys

from scripts import usage_report
from src.core import log_format
from src.core.log_format import ExtraFieldsFormatter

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


def test_usage_report_prices_rows_from_prices_file(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rows = [
        {"paper_id": "p", "purpose": "x", "agent": "a", "model": "gpt-5.4-mini",
         "status": "ok", "prompt_tokens": 1_000_000, "cached_tokens": 0,
         "completion_tokens": 0},
        {"paper_id": "p", "purpose": "x", "agent": "a", "model": "mystery",
         "status": "ok", "prompt_tokens": 10, "completion_tokens": 10},
    ]
    (run_dir / "usage.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["usage_report.py", str(run_dir)])

    usage_report.main()

    out = capsys.readouterr().out
    assert "total 0.7500" in out
    assert "mystery (1 rows)" in out


def test_usage_report_counts_cache_hits_and_saved_cost(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    row = {"paper_id": "p", "purpose": "x", "agent": "a", "model": "gpt-5.4-mini",
           "prompt_tokens": 1_000_000, "cached_tokens": 0, "completion_tokens": 0}
    rows = [{**row, "status": "ok"}, {**row, "status": "cache_hit"}]
    (run_dir / "usage.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", ["usage_report.py", str(run_dir)])

    usage_report.main()

    out = capsys.readouterr().out
    assert "total 0.7500" in out
    assert "Response cache hits: 1  saved USD: 0.7500" in out


def test_configure_logging_prints_extra_fields(monkeypatch, capsys):
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    handler = log_format.configure_logging()
    assert isinstance(handler.formatter, ExtraFieldsFormatter)
    assert root.handlers == [handler]
    assert logging.getLogger("httpx").level == logging.WARNING

    logging.getLogger("scripts.score_dev").warning(
        "Comparator reply rows rejected", extra={"rejected": 2, "batch_pairs": 10}
    )
    err = capsys.readouterr().err
    assert "Comparator reply rows rejected | rejected=2 batch_pairs=10" in err
