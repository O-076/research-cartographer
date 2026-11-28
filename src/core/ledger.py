"""Per-run usage ledger.

Every Azure OpenAI attempt (chat or embeddings, including failed and retried
attempts) appends one JSON line to ``runs/<run_id>/usage.jsonl``. The run
also gets ``runs/<run_id>/manifest.json`` with ``Settings.manifest()``, the
sha256 of each system prompt seen and the git commit hash.

Each row carries ``cost_usd`` priced from ``config/prices.json``
(``src.core.prices``); the ledger keeps the running total for the run in
``total_usd``. A deployment with no price gets ``cost_usd`` null and one
WARNING. ``cache_hit`` rows (response cache, RC_LLM_CACHE) cost 0 and do
not add to the total.

``run_id`` is the process start time in UTC plus ``RC_RUN_LABEL`` when set.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.core.config import Settings, get_settings
from src.core.prices import Prices, load_prices, row_cost

logger = logging.getLogger(__name__)

PROCESS_START = datetime.now(timezone.utc)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

USAGE_FILE = "usage.jsonl"
MANIFEST_FILE = "manifest.json"

LEDGER_FIELDS: tuple[str, ...] = (
    "timestamp",
    "agent",
    "purpose",
    "model",
    "model_returned",
    "paper_id",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "latency_ms",
    "attempt",
    "status",
    "finish_reason",
    "cost_usd",
)

CACHE_HIT_STATUS = "cache_hit"



def make_run_id(started: datetime, label: str | None) -> str:
    """Return ``YYYYMMDDTHHMMSSZ`` plus a filesystem-safe label suffix."""
    run_id = started.strftime("%Y%m%dT%H%M%SZ")
    if label:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip("-")
        if safe:
            run_id = f"{run_id}-{safe}"
    return run_id


def usage_fields(data: dict[str, Any] | None) -> dict[str, Any]:
    """Extract token counts, the returned model and finish_reason from a response body.

    ``finish_reason`` comes from the first choice; embedding bodies have none.
    """
    data = data or {}
    usage = data.get("usage") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    choices = data.get("choices") or [{}]
    return {
        "finish_reason": (choices[0] or {}).get("finish_reason"),
        "model_returned": data.get("model"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
        "cached_tokens": prompt_details.get("cached_tokens"),
    }


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


class UsageLedger:
    """Append-only JSONL usage log plus a run manifest."""

    def __init__(
        self,
        settings: Settings,
        started: datetime = PROCESS_START,
        prices: Prices | None = None,
    ) -> None:
        self._settings = settings
        self._prices = load_prices() if prices is None else prices
        self._unpriced_warned: set[str] = set()
        self._total_usd = 0.0
        self.run_id = make_run_id(started, settings.run_label)
        runs_dir = Path(settings.runs_dir)
        if not runs_dir.is_absolute():
            runs_dir = PROJECT_ROOT / runs_dir
        self.run_dir = runs_dir / self.run_id
        self._started = started
        self._lock = threading.Lock()
        self._prompts: dict[str, str] = {}
        self._git_commit: str | None = None
        self._manifest_written = False

    @property
    def usage_path(self) -> Path:
        return self.run_dir / USAGE_FILE

    @property
    def manifest_path(self) -> Path:
        return self.run_dir / MANIFEST_FILE

    def register_prompt(self, name: str, text: str) -> None:
        """Record the sha256 of a system prompt; rewrite the manifest if new."""
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._lock:
            if self._prompts.get(name) == digest and self._manifest_written:
                return
            self._prompts[name] = digest
            self._write_manifest_locked()

    @property
    def total_usd(self) -> float:
        """Running cost of every priced row recorded in this run."""
        with self._lock:
            return self._total_usd

    def record(self, row: dict[str, Any]) -> None:
        """Append one usage row. Unknown keys are dropped, missing keys are null."""
        row = dict(row)
        with self._lock:
            cost = 0.0 if row.get("status") == CACHE_HIT_STATUS else row_cost(row, self._prices)
            row["cost_usd"] = cost
            if cost is None:
                model = row.get("model") or ""
                if model not in self._unpriced_warned:
                    self._unpriced_warned.add(model)
                    logger.warning(
                        "No price for deployment %s in config/prices.json; cost_usd is null",
                        model,
                    )
            else:
                self._total_usd += cost
            line = json.dumps({key: row.get(key) for key in LEDGER_FIELDS})
            if not self._manifest_written:
                self._write_manifest_locked()
            with self.usage_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def append_jsonl(self, name: str, row: dict[str, Any]) -> None:
        """Append one JSON line to ``runs/<run_id>/<name>``."""
        line = json.dumps(row)
        with self._lock:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with (self.run_dir / name).open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def append_jsonl_many(self, name: str, rows: list[dict[str, Any]]) -> None:
        """Append one JSON line per row to ``runs/<run_id>/<name>`` under one lock."""
        if not rows:
            return
        text = "".join(json.dumps(row) + "\n" for row in rows)
        with self._lock:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with (self.run_dir / name).open("a", encoding="utf-8") as handle:
                handle.write(text)

    def manifest(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self._started.isoformat(),
            "git_commit": self._git_commit,
            "embedding_deployment": self._settings.azure_openai_embedding_deployment,
            "settings": self._settings.manifest(),
            "system_prompts_sha256": dict(sorted(self._prompts.items())),
        }

    def _write_manifest_locked(self) -> None:
        if not self._manifest_written:
            self._git_commit = _git_commit()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(self.manifest(), indent=2) + "\n", encoding="utf-8"
        )
        self._manifest_written = True


@lru_cache(maxsize=1)
def get_ledger() -> UsageLedger:
    """Return the process-wide ledger."""
    return UsageLedger(get_settings())
