"""Shared pytest fixtures for mirrorfish tests."""

import pytest
from click.testing import CliRunner

from mirrorfish.config import SimulationConfig


@pytest.fixture
def cli_runner():
    """Provide a Click CLI test runner."""
    return CliRunner()


@pytest.fixture
def default_config():
    """Provide a SimulationConfig instance with default values."""
    return SimulationConfig()
