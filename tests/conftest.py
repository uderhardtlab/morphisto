"""
tests/conftest.py
Markers of the test suite: ``slow`` marks a long-running test, which still runs
by default.
"""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "slow: long-running test (still runs by default)"
    )
