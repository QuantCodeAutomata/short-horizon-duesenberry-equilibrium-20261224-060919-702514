"""Shared fixtures and markers."""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from data import data_loader

load_dotenv()


def pytest_configure(config: pytest.Config) -> None:
    """Register the market-data marker."""
    config.addinivalue_line("markers", "market_data: needs downloaded market data")


@pytest.fixture(scope="session")
def macro_slice(request: pytest.FixtureRequest) -> dict:
    """Post-war macro-financial series, downloaded once and cached between runs."""
    if not (os.environ.get("MASSIVE_API_KEY") and os.environ.get("DATALOADER_API_KEY")):
        pytest.skip("API keys DATALOADER_API_KEY and MASSIVE_API_KEY are not set")
    data_loader.CACHE_DIR = Path(request.config.cache.mkdir("macro"))
    return {"jst": data_loader.load_jst_us(), "french": data_loader.load_french_monthly(),
            "tbill": data_loader.load_fred("TB3MS"), "cpi": data_loader.load_massive_cpi()}
