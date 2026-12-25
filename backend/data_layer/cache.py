"""Parquet cache for raw downloads: ``data/raw/<source>/<kind>/<key>.parquet``.

Every raw download is written here *before* any transformation, so (1) ingestion can be re-run
offline when NSE breaks, and (2) any result can be traced back to the exact bytes we received.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from backend.core.config import get_settings

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


class ParquetCache:
    def __init__(self, root: Path | None = None):
        self.root = root or get_settings().raw_data_dir

    def path(self, source: str, kind: str, key: str) -> Path:
        return (
            self.root
            / _SAFE.sub("_", source)
            / _SAFE.sub("_", kind)
            / f"{_SAFE.sub('_', key)}.parquet"
        )

    def write(self, df: pd.DataFrame | pd.Series, source: str, kind: str, key: str) -> Path:
        p = self.path(source, kind, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        frame = df.to_frame() if isinstance(df, pd.Series) else df
        frame.to_parquet(p)
        return p

    def read(self, source: str, kind: str, key: str) -> pd.DataFrame | None:
        p = self.path(source, kind, key)
        return pd.read_parquet(p) if p.exists() else None
