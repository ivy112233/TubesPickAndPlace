"""Local hardware settings. No hardware imports."""

from pathlib import Path
import re, json, time, tempfile
from guide import ROOT, Model, Guard, require
from station import profile

DEFAULT_SERIAL = {"wrist": "140122074456", "global": "324422300699"}
LOCAL = ROOT / "installation.local.json"
EXAMPLE = dict(mass_g=142.0, camera_g=105.0, camera_mm=[63.0, 26.0, 38.0], serials=DEFAULT_SERIAL)
DRAFT_SOURCES = dict(mass_g="measured", camera_g="measured", camera_mm="simulation", closed_mm="assumed")


def check_serials(mapping):
    require(
        set(mapping) == {"wrist", "global"}
        and len(set(mapping.values())) == 2
        and all(
            re.fullmatch("[A-Za-z0-9_-]{4,40}", str(v)) and isinstance(v, str)
            for v in mapping.values()
        ),
        "need two distinct camera serials",
    )
    return mapping


def check_closed(value):
    require(
        type(value) in (float, int) and -5.0 <= value <= 5.0, "夹爪反馈零偏异常，请先核实硬件标定"
    )
    return float(value)


def load(path=LOCAL, required=False, info=None, *, allow_estimate=False):
    if not Path(path).is_file():
        require(not required, "缺少本臂安装参数，可用 --setup 保存实测配置")
        return None
    obj = json.loads(Path(path).read_text(encoding="utf8"))
    require(obj.get("revision") == "R4", "unknown installation revision")
    if obj.get("measured") is False and obj.get("sources") == DRAFT_SOURCES:
        require(not required or (allow_estimate and info == profile("B")),
                "此操作需要实测配置，请用 --setup 补录实测值。")
    else:
        require(obj.get("measured") is True and "sources" not in obj, "unverified installation")
    check_serials(obj["serials"])
    if info:
        require(
            all(obj.get(key) == v for key, v in info.items()),
            "配置与当前机械臂、相机或 TCP 不符，请重新 --setup",
        )
    check_closed(obj.get("closed_mm", 0.0))
    require(
        80 <= obj["mass_g"] <= 210 and 15 <= obj["camera_g"] <= 280,
        "weigh R4 and wrist separately (g)",
    )
    make_model(obj)
    return obj


def make_model(obj, factors=(1.0,) * 6):
    return Model(
        obj["mass_g"], factors, obj["camera_g"], obj["camera_mm"], obj.get("tcp_z_m", 0.113)
    )


def configure(path=LOCAL, info=None):
    print("R4 安装参数。只保存本机文件，不打开相机和机械臂。")
    print("先称重，单位 g。腕部之外的外部相机不用计入。")
    current = info or profile("B")
    try:
        previous = load(path, info=current)
    except (Guard, ValueError, TypeError, KeyError, AttributeError):
        previous = None  # A damaged or mismatched file must not supply defaults.

    def weight(key, label):
        default = previous[key] if previous else None
        hint = f"（回车沿用 {default:g}）" if default is not None else ""
        value = input(f"{label}，g{hint} > ").strip()
        return float(value if value or default is None else default)

    mass = weight("mass_g", "R4 整件净增重，含替换螺钉的净增量")
    cam = weight("camera_g", "腕部相机、支架和随动短线合计")
    print("从夹爪底座中心量到相机与支架合成重心。原点在法兰末端中心沿夹指方向 4.5 mm。")
    print("面对夹爪指尖，X 向上为正，Y 向照片左为正，Z 朝指尖为正。")
    xyz = [float(x) for x in input("输入 X Y Z 三个毫米值，空格分隔 > ").split()]
    print("闭合读数请取自 --range，须确认两夹面实际已闭合，不能用历史记录代填。")
    zero = float(input("夹爪闭合时的原始反馈 mm，已确认零位为 0 可回车 > ").strip() or "0")
    obj = dict(
        revision="R4",
        mass_g=mass,
        camera_g=cam,
        camera_mm=xyz,
        closed_mm=zero,
        measured=True,
        **current,
    )
    p = Path(path)
    with tempfile.NamedTemporaryFile(dir=p.parent, prefix=p.name + ".", delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
        load(tmp, True, info)
        if p.exists():
            backup = p.with_name(p.name + "." + str(time.time_ns()) + ".bak")
            with backup.open("xb") as out:
                out.write(p.read_bytes())
            print("上次参数已另存", backup)
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)
    print("已保存", p)
