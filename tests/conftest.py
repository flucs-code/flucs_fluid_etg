"""
Shared pytest support.
"""

import pytest

pytest_plugins = ["flucs.testing.pytest_plugin"]

################################################################################
# Fixtures
################################################################################


@pytest.fixture
def tolerances(precision):
    """
    Default numerical tolerances for each precision.
    """
    if precision == "single":
        return 1e-4, 1e-6
    return 1e-10, 1e-12
