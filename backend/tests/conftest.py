"""
pytest configuration for the backend test suite.
"""

import pytest


# Configure pytest-asyncio to use asyncio mode
def pytest_configure(config):
    config.addinivalue_line(
        "markers", "asyncio: mark test as async"
    )
