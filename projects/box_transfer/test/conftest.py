"""Opt-in offline workstation inventory for validation and acquisition tests."""
from unittest.mock import Mock

import pytest


@pytest.fixture
def box_station(monkeypatch, tmp_path):
    import record_real as station

    common = dict(operstate="UP", state="ERROR-ACTIVE", bitrate=1_000_000)
    links = [dict(common, channel="can0", ifindex=10, usb="3-7.2", serial="002100445547570420303135"),
             dict(common, channel="can1", ifindex=11, usb="3-7.1", serial="002B002F4648571020303731")]
    monkeypatch.setattr(station.can_binding, "inventory", Mock(return_value=links))
    monkeypatch.setattr(station.can_binding, "NET", tmp_path / "net")
    monkeypatch.setattr(station, "verify_cameras", Mock())
    for link in links:
        interface = station.can_binding.NET / link["channel"]
        (interface / "device").mkdir(parents=True)
        (interface / "ifindex").write_text(str(link["ifindex"]))
        (interface / "serial").write_text(link["serial"])
    return links


@pytest.fixture
def bound_box(box_station):
    import box_cycle

    task = {}
    box_cycle.bind_box_station(task, cameras=False)
    return task
