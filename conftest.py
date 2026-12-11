"""Pytest configuration shared by the tests and the doctests in the package."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

# Their docstring examples are not runnable yet, so these modules are left out of doctests.
collect_ignore = [
    "multilift/uplift/eval/_explore.py",
    "multilift/uplift/eval/_exploit.py",
]


@pytest.fixture(autouse=True)
def use_non_interactive_backend():
    """
    Use a non-interactive matplotlib backend for every test and doctest.

    This prevents plots from being displayed during test runs, which speeds up
    testing and avoids GUI window pop-ups. Figures are closed afterwards so they
    do not pile up across tests.
    """
    original_backend = mpl.get_backend()
    mpl.use("Agg")
    yield
    plt.close("all")
    mpl.use(original_backend)
