"""Shared fixtures and markers."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the market-data marker."""
    config.addinivalue_line("markers", "market_data: needs downloaded market data")
