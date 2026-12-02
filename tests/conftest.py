"""Pytest configuration for multilift tests."""

import matplotlib as mpl
import pytest


@pytest.fixture(autouse=True)
def use_non_interactive_backend():
    """
    Use a non-interactive matplotlib backend for all tests.

    This prevents plots from being displayed during test runs,
    which speeds up testing and avoids GUI window pop-ups.
    """
    original_backend = mpl.get_backend()
    mpl.use("Agg")
    yield
    mpl.use(original_backend)
