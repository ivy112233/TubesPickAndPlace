"""Resolve the tube arm by USB serial without opening or changing either CAN bus."""

import json
from pathlib import Path
import subprocess

import yaml

ADAPTERS = Path(__file__).resolve().parents[2] / "config/can_adapters.yaml"
NET = Path("/sys/class/net")


def inventory() -> list[dict]:
    """List physical SocketCAN links, including inactive adapters."""
    links = json.loads(subprocess.check_output(
        ["ip", "-json", "-details", "link", "show", "type", "can"], text=True))
    result = []
    for link in links:
        interface = NET / link["ifname"]
        try:
            serial = (interface / "device/../serial").read_text().strip()
        except FileNotFoundError:
            serial = None
        data = link["linkinfo"]["info_data"]
        result.append({
            "channel": link["ifname"], "ifindex": link["ifindex"], "serial": serial,
            "usb": link.get("parentdev", "").split(":")[0],
            "operstate": link["operstate"], "state": data.get("state"),
            "bitrate": data.get("bittiming", {}).get("bitrate"),
        })
    return result


def tube_transport(recorded_channel: str) -> dict:
    """Keep the calibration channel separate from the current Linux interface."""
    adapters = yaml.safe_load(ADAPTERS.read_text())
    serial = adapters["tube_sorting"]
    if not isinstance(serial, str) or not serial or serial == adapters["box_transfer"]:
        raise RuntimeError("Expected distinct tube and box CAN adapter serials")
    if recorded_channel != "can0":
        raise RuntimeError(f"Unknown tube arm calibration channel: {recorded_channel}")
    matches = [entry for entry in inventory() if entry["serial"] == serial]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one tube CAN adapter {serial}, found {len(matches)}")
    transport = matches[0]
    if (transport["operstate"] != "UP" or transport["state"] != "ERROR-ACTIVE"
            or transport["bitrate"] != 1_000_000):
        raise RuntimeError(f"Tube arm requires active CAN at 1 Mbit/s: {transport}")
    return transport


def connect_bound(robot, recorded_channel: str, expected: dict) -> None:
    """Check the USB identity and Linux ifindex around the SDK socket bind."""
    if tube_transport(recorded_channel) != expected:
        raise RuntimeError("Tube CAN adapter changed before connection")
    robot.connect()
    try:
        if tube_transport(recorded_channel) != expected:
            raise RuntimeError("Tube CAN adapter changed during connection")
    except Exception:
        robot.disconnect()
        raise


if __name__ == "__main__":
    roles = {serial: role for role, serial in yaml.safe_load(ADAPTERS.read_text()).items()}
    for item in inventory():
        print(json.dumps(dict(item, role=roles.get(item["serial"], "unknown"))))
