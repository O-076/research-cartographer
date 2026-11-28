"""Console logging shared by the app and the dev scripts.

``ExtraFieldsFormatter`` appends ``extra={...}`` fields as ``key=value`` after
the message, so warnings show their counts and reasons. ``configure_logging``
installs it on one stream handler; ``src/api/main.py`` and the dev scripts
both call it.
"""

from __future__ import annotations

import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

_STANDARD_LOG_ATTRS = frozenset(
    vars(logging.LogRecord("", 0, "", 0, "", None, None))
) | {"message", "asctime", "color_message"}


class ExtraFieldsFormatter(logging.Formatter):
    """Append ``extra={...}`` fields as ``key=value`` after the message."""

    def formatMessage(self, record: logging.LogRecord) -> str:
        line = super().formatMessage(record)
        extras = [
            f"{key}={value}"
            for key, value in vars(record).items()
            if key not in _STANDARD_LOG_ATTRS and not key.startswith("_")
        ]
        return f"{line} | {' '.join(extras)}" if extras else line


def configure_logging(level: int = logging.INFO) -> logging.Handler:
    """Install a stream handler with ``ExtraFieldsFormatter`` on the root logger.

    Returns the handler. Has no effect on a root logger that already has
    handlers (``logging.basicConfig`` semantics).
    """
    handler = logging.StreamHandler()
    handler.setFormatter(ExtraFieldsFormatter(LOG_FORMAT))
    logging.basicConfig(level=level, handlers=[handler])

    # httpx logs every request URL at INFO, query string included, and the
    # OpenAlex key travels as a query parameter. The usage ledger already
    # records every Azure call, so these loggers stay at WARNING.
    for http_logger in ("httpx", "httpcore"):
        logging.getLogger(http_logger).setLevel(logging.WARNING)
    return handler
