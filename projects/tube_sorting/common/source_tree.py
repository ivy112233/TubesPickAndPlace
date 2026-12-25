"""Version and source inventory for station run records."""

from pathlib import Path

__version__ = "4.0.0.dev0"


def source_files():
    """Return each source under the shared and visual servo directories once."""
    project = Path(__file__).resolve().parents[1]
    for folder in ("common", "visual_servo"):
        yield from (project / folder).rglob("*.py")
