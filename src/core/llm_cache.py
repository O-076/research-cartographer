"""On-disk cache of successful Azure OpenAI responses (RC_LLM_CACHE).

The key is the sha256 of canonical JSON holding the deployment name, the
api-version and the full request body, so any change to the prompt, the
token limit or the model gives a new key. Each entry is one JSON file under
``<root>/<first two hex chars>/<key>.json``. Embeddings are cached per
text under the key of a single-text request (``{"input": text}``), also when
``BaseAgent.get_embeddings_batch`` sends many texts in one request.

Only successful responses are stored; callers decide what counts as
successful. Delete the cache directory to force fresh calls.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def cache_key(deployment: str, api_version: str, body: dict[str, Any]) -> str:
    """Return the sha256 hex digest of the canonical request description."""
    canonical = json.dumps(
        {"deployment": deployment, "api_version": api_version, "body": body},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """Read and write cached response bodies by key."""

    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        self.root = root if root.is_absolute() else PROJECT_ROOT / root

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the stored body, or None on a miss or an unreadable file."""
        path = self.path(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Unreadable LLM cache entry ignored: %s (%s)", path.name, exc)
            return None
        return data if isinstance(data, dict) else None

    def put(self, key: str, data: dict[str, Any]) -> None:
        """Store ``data`` atomically: write a temp file, then rename it."""
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
