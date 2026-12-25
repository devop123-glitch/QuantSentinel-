"""Logging setup: one consistent format for the API, workers and scripts."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)-8s %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger once. Safe to call multiple times."""
    logging.basicConfig(level=level.upper(), format=_FORMAT, force=True)
    # Third-party libraries are noisy at INFO; we care about our own logs.
    for noisy in ("urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
