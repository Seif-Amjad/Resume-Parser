"""Smoke tests: the package installs and imports cleanly.

These run in CI on every push. If they fail, something basic is broken
(a syntax error, a missing __init__.py, or a bad install).
"""

import importlib
from importlib.metadata import version

import pytest

import resumind


def test_package_has_version():
    """The package exposes a version string."""
    assert isinstance(resumind.__version__, str)
    assert resumind.__version__


def test_version_matches_pyproject():
    """__version__ in the code matches the installed (pyproject) version."""
    assert resumind.__version__ == version("resumind")


@pytest.mark.parametrize(
    "module_name",
    ["resumind.parsing", "resumind.classification", "resumind.ranking"],
)
def test_subpackages_import(module_name):
    """Each team member's subpackage can be imported."""
    module = importlib.import_module(module_name)
    assert module.__doc__, f"{module_name} should have a docstring naming its owner"
