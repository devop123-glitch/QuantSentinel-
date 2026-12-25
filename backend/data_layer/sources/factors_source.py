"""Indian Fama–French–Momentum factors from the IIM Ahmedabad data library (free CSV).

We use the *survivorship-bias-adjusted* daily file. Columns: SMB, HML, WML (momentum),
MF (market excess return Rm − Rf) and RF, all in **percent** per day; we convert to decimals.
The library is updated with a lag (months), so factor regressions end at the file's last date
— the data-freshness endpoint reports this explicitly.
"""

from __future__ import annotations

import io
import re

import pandas as pd
import requests

from backend.core.http import configure_tls
from backend.data_layer.sources.base import DataSourceError

BASE_URL = "https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/"
_FILE_RE = re.compile(
    r"DATA/(\d{4}-\d{2})_FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted\.csv"
)
_FILE_SUFFIX = "FourFactors_and_Market_Returns_Daily_SurvivorshipBiasAdjusted.csv"
FACTOR_SERIES = {
    "MF": "IIMA_MKT_RF",
    "SMB": "IIMA_SMB",
    "HML": "IIMA_HML",
    "WML": "IIMA_WML",
    "RF": "IIMA_RF",
}


def parse_iima_csv(text: str) -> pd.DataFrame:
    """Parse the IIMA daily file into a decimal-return frame indexed by date."""
    df = pd.read_csv(io.StringIO(text), na_values=["NA"])
    if "Date" not in df.columns or not set(FACTOR_SERIES) <= set(df.columns):
        raise DataSourceError(f"IIMA file has unexpected columns {list(df.columns)}")
    df["Date"] = pd.to_datetime(df["Date"])
    out = df.set_index("Date")[list(FACTOR_SERIES)].astype(float) / 100.0
    out.index.name = "date"
    return out.rename(columns=FACTOR_SERIES)


def fetch_iima_factors(timeout: float = 60) -> tuple[pd.DataFrame, str]:
    """Download the newest daily factor file. Returns (frame, vintage like '2025-12')."""
    configure_tls()
    headers = {"User-Agent": "Mozilla/5.0 (research; H0 null-hypothesis engine)"}
    try:
        index_html = requests.get(BASE_URL, timeout=timeout, headers=headers).text
        vintages = sorted(set(_FILE_RE.findall(index_html)))
        if not vintages:
            raise DataSourceError("IIMA: no daily factor file linked on the library page")
        vintage = vintages[-1]
        url = f"{BASE_URL}DATA/{vintage}_{_FILE_SUFFIX}"
        resp = requests.get(url, timeout=timeout, headers=headers)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise DataSourceError(f"IIMA: download failed: {exc}") from exc
    return parse_iima_csv(resp.text), vintage
