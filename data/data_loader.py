"""Long-run U.S. macro-financial series used in the empirical decompositions.

Sources: the Jorda-Schularick-Taylor Macrohistory database (release 6), R. Shiller's
chapter-26 annual data, the Kenneth French CRSP market factor file, FRED and the Massive
economy API (consumer price index). Downloads are cached outside the repository.
"""

import io
import os
import tempfile
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

CACHE_DIR = Path(tempfile.gettempdir()) / "duesenberry_data_cache"
JST_URL = "https://www.macrohistory.net/app/download/9834512569/JSTdatasetR6.xlsx?t=1763503850"
SHILLER_URL = "http://www.econ.yale.edu/~shiller/data/chapt26.xlsx"
FRENCH_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
              "F-F_Research_Data_Factors_CSV.zip")
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
MASSIVE_INFLATION_URL = "https://api.massive.com/fed/v1/inflation"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class DataLoadError(RuntimeError):
    """A download that failed or returned data in an unexpected format."""


def _get(url: str, headers: dict | None = None, params: dict | None = None) -> requests.Response:
    """GET with bounded retries of transient failures."""
    for attempt in range(4):
        response = requests.get(url, headers=headers, params=params, timeout=60)
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 2**attempt))
    if response.status_code in (401, 403):
        raise DataLoadError(f"{url}: HTTP {response.status_code} (credentials or entitlement)")
    if response.status_code != 200:
        raise DataLoadError(f"{url}: HTTP {response.status_code}")
    return response


def _download(url: str, filename: str) -> Path:
    """Fetch a public file once into the cache directory."""
    path = CACHE_DIR / filename
    if not path.exists():
        content = _get(url).content
        if not content:
            raise DataLoadError(f"{url}: empty download")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(content)
        partial.replace(path)
    return path


def load_jst_us() -> pd.DataFrame:
    """U.S. annual rows of the JST database, indexed by year.

    Columns: eq_tr (nominal equity total return, decimal), bill_rate (nominal bill return,
    decimal), cpi (index) and rconsbarro (real consumption per capita index).
    """
    raw = pd.read_excel(_download(JST_URL, "jst_r6.xlsx"))
    columns = ["year", "iso", "eq_tr", "bill_rate", "cpi", "rconsbarro"]
    missing = set(columns) - set(raw.columns)
    if missing:
        raise DataLoadError(f"JST: missing columns {sorted(missing)}")
    us = raw.loc[raw["iso"] == "USA", columns].drop(columns="iso")
    if us.empty:
        raise DataLoadError("JST: no rows for the United States")
    return us.set_index("year").sort_index().astype(float)


def load_shiller_annual() -> pd.DataFrame:
    """Shiller's chapter-26 annual data, indexed by year.

    Row t holds the real return on the S&P Composite from t to t+1 (real_stock_return),
    the real one-year interest return from t to t+1 (real_bill_return), the CPI, the
    nominal one-year rate (decimal) and real consumption per capita.
    """
    sheet = pd.read_excel(_download(SHILLER_URL, "chapt26.xlsx"), sheet_name="Data", header=None)
    if str(sheet.iat[3, 15]).strip() != "on" or str(sheet.iat[2, 15]).strip() != "Return":
        raise DataLoadError("Shiller chapt26: unexpected column layout")
    rows = sheet[pd.to_numeric(sheet[0], errors="coerce").between(1871, 2100)]
    frame = pd.DataFrame({
        "year": rows[0].astype(int),
        "nominal_rate": pd.to_numeric(rows[4], errors="coerce") / 100.0,
        "cpi": pd.to_numeric(rows[6], errors="coerce"),
        "real_bill_return": pd.to_numeric(rows[7], errors="coerce") - 1.0,
        "consumption": pd.to_numeric(rows[8], errors="coerce"),
        "real_stock_return": pd.to_numeric(rows[15], errors="coerce"),
    })
    return frame.set_index("year").sort_index()


def load_french_monthly() -> pd.DataFrame:
    """Monthly CRSP value-weighted market total return and T-bill return (decimals)."""
    with zipfile.ZipFile(_download(FRENCH_URL, "ff_factors.zip")) as archive:
        text = archive.read(archive.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith(",Mkt-RF")), None)
    if header is None:
        raise DataLoadError("French factors: header row not found")
    rows = []
    for line in lines[header + 1:]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts[0]) != 6 or not parts[0].isdigit():
            break  # the monthly block ends before the annual block
        excess, risk_free = float(parts[1]) / 100.0, float(parts[4]) / 100.0
        rows.append((pd.Period(f"{parts[0][:4]}-{parts[0][4:]}", freq="M"),
                     excess + risk_free, risk_free))
    if not rows:
        raise DataLoadError("French factors: no monthly rows")
    return pd.DataFrame(rows, columns=["month", "market", "bill"]).set_index("month")


def load_fred(series: str) -> pd.Series:
    """One FRED series, indexed by observation date."""
    path = _download(FRED_URL.format(series=series), f"fred_{series}.csv")
    frame = pd.read_csv(io.BytesIO(path.read_bytes()), na_values=".")
    if list(frame.columns) != ["observation_date", series]:
        raise DataLoadError(f"FRED {series}: unexpected columns {list(frame.columns)}")
    values = frame.set_index(pd.to_datetime(frame["observation_date"]))[series].dropna()
    if values.empty:
        raise DataLoadError(f"FRED {series}: no observations")
    return values.astype(float)


def load_massive_cpi() -> pd.Series:
    """Monthly CPI for all urban consumers from the Massive economy API (from 1947)."""
    path = CACHE_DIR / "massive_cpi.csv"
    if not path.exists():
        load_dotenv()
        key = os.environ.get("MASSIVE_API_KEY")
        if not key:
            raise DataLoadError("MASSIVE_API_KEY must be set")
        headers = {"Authorization": f"Bearer {key}"}
        url, params = MASSIVE_INFLATION_URL, {"limit": 50000, "sort": "date.asc"}
        rows: list[dict] = []
        seen: set[str] = set()
        while url and url not in seen:
            seen.add(url)
            payload = _get(url, headers=headers, params=params).json()
            rows += [{"date": r["date"], "cpi": r["cpi"]} for r in payload["results"] if "cpi" in r]
            url, params = payload.get("next_url"), None
        if not rows:
            raise DataLoadError("Massive inflation: no CPI observations")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.set_index("date")["cpi"].astype(float)
