"""PiPER-X workstation bindings. No SDK or device I/O on import."""

from contextlib import contextmanager, ExitStack
from pathlib import Path
import json
import os
import re
import subprocess
import sys

from guide import ROOT, Guard, require


# Sources: projects/tube_sorting/config, scripts/record_real.py and the two
# datasets/real_station/20261216_* episode.json files. Never assume can0=A.
PROFILES = {
    "A": dict(
        role="tube_sorting",
        adapter="002100445547570420303135",
        wrist="801212071416",
        model="D435",
        tcp_z_m=0.113,
    ),
    "B": dict(
        role="box_transfer",
        adapter="002B002F4648571020303731",
        wrist="140122074456",
        model="D435i",
        tcp_z_m=0.1325,
    ),
}
EXTERNAL = "324422300699"
BINDING = ROOT.parent / "tube_sorting/src/wrist_tube_sorter/hardware/can_binding.py"


def profile(arm: str) -> dict:
    require(arm in PROFILES, "请选择工位 A（单管）或 B（整盒）")
    p = PROFILES[arm]
    return dict(
        arm=arm,
        role=p["role"],
        adapter=p["adapter"],
        tcp_z_m=p["tcp_z_m"],
        serials={"wrist": p["wrist"], "global": EXTERNAL},
        models={"wrist": p["model"], "global": "D455"},
    )


def describe_station(info: dict) -> str:
    return (
        f"{info['arm']} / {info['role']}  USB-CAN {info['adapter']}  "
        f"TCP +Z {info['tcp_z_m'] * 1000:g} mm  "
        f"腕部 {info['models']['wrist']} {info['serials']['wrist']}  "
        f"外部 D455 {info['serials']['global']}"
    )


def inventory() -> list[dict]:
    """Reuse the station's read-only sysfs/ip resolver with the system YAML reader."""
    require(sys.platform == "linux" and BINDING.is_file(), "找不到本机的 can_binding.py")
    result = subprocess.run(
        ["/usr/bin/python3", "-I", "-B", str(BINDING)], capture_output=True, text=True, timeout=5
    )
    require(result.returncode == 0, "工位 CAN 绑定表读取失败 " + result.stderr.strip())
    return [json.loads(line) for line in result.stdout.splitlines() if line.strip()]


def resolve(info: dict, expected_name: str | None = None) -> dict:
    matches = [it for it in inventory() if it.get("serial") == info["adapter"]]
    require(
        len(matches) == 1,
        f"{info['arm']} 臂需要唯一的 USB-CAN {info['adapter']}，当前匹配 {len(matches)} 个。请检查接线和接口启用状态。",
    )
    selected = matches[0]
    require(selected.get("role") == info["role"], "USB-CAN 与工作站角色配置不一致，拒绝连接")
    require(
        re.fullmatch(r"can[0-9]+", selected["channel"]) and selected.get("ifindex", 0) > 0,
        "异常 CAN 接口或 ifindex",
    )
    require(
        not expected_name or selected["channel"] == expected_name, "指定接口与 USB 序列号不一致"
    )
    require(
        selected.get("operstate") == "UP"
        and selected.get("state") == "ERROR-ACTIVE"
        and selected.get("bitrate") == 1_000_000,
        f"需要 UP、ERROR-ACTIVE、1 Mbit/s，当前 {selected}",
    )
    return selected


def bind(arm, info: dict, link: dict) -> None:
    """Call only outside the timing-critical loop. Disconnect is owned by the caller."""
    require(resolve(info) == link, "连接前 USB-CAN 身份发生变化")
    arm.connect()
    require(resolve(info) == link, "连接中 USB-CAN 身份发生变化")


def local_console() -> None:
    require(
        sys.stdin.isatty()
        and not any(os.environ.get(k) for k in ("SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT")),
        "此操作须在机械臂旁的本机交互终端启动，拒绝 SSH 接管",
    )


def lock_paths(arm: str, cameras: bool) -> list[Path]:
    # Match both existing lock conventions when sharing the global D455.
    paths = []
    if arm == "A" or cameras:
        paths.append(ROOT.parent / "tube_sorting/data/.physical-runtime.lock")
    if arm == "B" or cameras:
        runtime = os.environ.get("XDG_RUNTIME_DIR")
        for d in (
            Path(runtime) if runtime else None,
            Path(f"/run/user/{os.getuid()}"),
            Path("/tmp"),
        ):
            if d and d.is_dir():
                paths.append(d / f"box-arm-driver-{os.getuid()}.lock")
    return list(dict.fromkeys(paths))


@contextmanager
def lease(arm: str, cameras: bool):
    import fcntl

    with ExitStack() as stack:
        for path in lock_paths(arm, cameras):
            handle = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Guard(f"已有程序正在使用设备，未接管。锁路径 {path}") from exc
        yield


def camera_presence(root=Path("/sys/bus/usb/devices")) -> dict:
    """Match only configured camera serials. USB enumeration cannot test frame delivery."""
    known = {p["wrist"] for p in PROFILES.values()} | {EXTERNAL}
    seen = set()
    for path in root.glob("*/serial"):
        try:
            value = path.read_text(encoding="ascii", errors="ignore").strip()
        except OSError:
            continue
        if value in known:
            seen.add(value)
    return {sn: sn in seen for sn in sorted(known)}


def report() -> None:
    print("只读工位信息，未打开 CAN 或相机。")
    for k in PROFILES:
        print(describe_station(profile(k)))
    for serial, present in camera_presence().items():
        print("相机 USB 序列号", serial, "已枚举，画面待检查" if present else "未在 sysfs 中匹配")
    devices = inventory()
    if not devices:
        print("系统当前没有 SocketCAN 接口，仍可运行离线示例。")
    for d in devices:
        print(json.dumps(d, ensure_ascii=False))
