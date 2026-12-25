"""Optional integration tests require the original synchronized station recording."""
import pytest

from .replay import A


@pytest.fixture(scope="module")
def recording():
    if not A.is_dir():
        pytest.skip("缺少 2026-12-16 A 臂同步录制，无法做完整视觉和轨迹回放")
