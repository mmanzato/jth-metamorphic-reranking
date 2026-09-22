"""Centralized logging configuration.

Every script uses this so log format and destination (artifacts/logs/) are consistent
and every run is auditable after the fact.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED_LOGGERS: set[str] = set()

_FORMAT = "%(asctime)s UTC | %(levelname)-8s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S"


class _UTCFormatter(logging.Formatter):
    converter = staticmethod(__import__("time").gmtime)


def get_logger(name: str, log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger. Safe to call repeatedly with the same name."""
    logger = logging.getLogger(name)
    if name in _CONFIGURED_LOGGERS:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    formatter = _UTCFormatter(_FORMAT, datefmt=_DATEFMT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    _CONFIGURED_LOGGERS.add(name)
    return logger
