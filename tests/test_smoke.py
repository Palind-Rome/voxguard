"""Smoke tests for the VoxGuard package scaffold."""

import voxguard


def test_package_version() -> None:
    """Verify package exports a valid semantic version string."""
    assert isinstance(voxguard.__version__, str)
    assert len(voxguard.__version__.split(".")) == 3
