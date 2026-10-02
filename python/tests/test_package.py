"""The package imports and is built from the engine it ships with."""

from importlib.metadata import version

import sionna_rs


def test_version_matches_engine():
    assert sionna_rs.__version__ == version("sionna-rs")

