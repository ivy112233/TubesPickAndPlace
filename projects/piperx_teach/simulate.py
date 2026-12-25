"""Independent MuJoCo checks. No hardware imports. All forces synthetic."""

from guide import *
from math import pi
import csv
import mujoco as mj


def example():
    # Deliberately synthetic installation, not the user's measured equipment.
    return Model(142.0, camera_g=105.0, camera_mm=[63.0, 26.0, 38.0])


def plant(model, gap=0.05, mass_delta_g=0):
    robot = ET.parse(URDF).getroot()
    for link in robot.findall("link"):
        for child in list(link):
            if child.tag in ["visual", "collision"]:
                link.remove(child)
    robot.remove(robot.find("link[@name='gripper_link']"))
    robot.remove(robot.find("joint[@name='gripper']"))
    for j in robot.findall("joint"):
        if j.get("type") == "prismatic":
            sign = float(j.find("mimic").get("multiplier"))
            offset, R = origin(j)
            j.find("origin").set(
                "xyz", " ".join(map(str, offset + R @ xyz(j.find("axis")) * sign * gap))
            )
            j.set("type", "fixed")
            for field in ("mimic", "axis", "limit"):
                j.remove(j.find(field))
    mass = model.mass + mass_delta_g * 0.001
    if mass > 0:
        t = " ".join(map(str, model.com(gap)))
        extra = ET.fromstring(f"""<branch>
          <link name="r4"><inertial><origin xyz="{t}"/><mass value="{mass}"/>
          <inertia ixx="0.00038" iyy="0.00040" izz="0.00072" ixy="0" iyz="0" ixz="0"/>
          </inertial></link><joint type="fixed" name="accessory"><parent link="gripper_base"/>
          <child link="r4"/><origin xyz="0 0 0"/></joint></branch>""")
        robot.extend(extra)
    if model.camera_mass:
        t = " ".join(map(str, model.camera_pos))
        camera = ET.fromstring(f"""<branch>
          <link name="wrist_color"><inertial><origin xyz="{t}"/><mass value="{model.camera_mass}"/>
          <inertia ixx="0.00014" iyy="0.00005" izz="0.00016" ixy="0" iyz="0" ixz="0"/>
          </inertial></link><joint type="fixed" name="optical_mount"><parent link="gripper_base"/>
          <child link="wrist_color"/><origin xyz="0 0 0"/></joint></branch>""")
        robot.extend(camera)
    # Keep the flange, fingers and payload as independent inertials. The default
    # URDF fixed-body fusion in MuJoCo 3.3.7 changes the COM on this nested chain.
    ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler", fusestatic="false")
    m = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    assert m.nq == 6
    assert m.body("gripper_base").id != m.body("link6").id
    assert (
        abs(m.body_subtreemass[m.body("link6").id] - model.remaining[-1, 0] - mass_delta_g * 0.001)
        < 1e-9
    )
    m.opt.gravity[:] = [0, 0, -G]
    m.opt.timestep = 0.001
    return m, mj.MjData(m)


def compare():
    rng = np.random.default_rng(270)
    worst = 0.0
    n = 0
    for model in [
        Model(0.0),
        Model(155.0),
        Model(220.0),
        example(),
        Model(168.0, camera_g=130.0, camera_mm=[55, -30, 75]),
    ]:
        for gap in [0.0, 0.025, 0.05, 0.07, 0.1]:
            m, d = plant(model, gap)
            for q in rng.uniform(model.lo, model.hi, size=(60, 6)):
                d.qpos[:] = q
                mj.mj_forward(m, d)
                err = np.max(abs(d.qfrc_bias - model.gravity(q, gap)))
                worst = max(err, worst)
                n += 1
    print("static poses:", n, "max abs gravity difference vs MuJoCo [Nm]", worst)
    assert worst < 1e-5


def quant(x, a, b, n):
    return a + np.floor((x - a) / (b - a) * (2**n - 1)) * (b - a) / (2**n - 1)


def trial(
    q0,
    delta=0,
    gap=0.05,
    control="auto",
    noise=0.0,
    seed=5,
    duration=5.0,
    push=0.18,
    release=2.2,
    direction=None,
    fw="v189",
    delay=0,
):
    rng = np.random.default_rng(seed)
    model = example()
    m, d = plant(model, gap, delta)
    # Assumed reflected inertia and passive damping, unmeasured. No stiction.
    m.dof_armature[:] = [0.04, 0.07, 0.04, 0.008, 0.006, 0.004]
    m.dof_damping[:] = [0.45, 0.5, 0.4, 0.10, 0.08, 0.05]
    d.qpos[:] = q0
    loop = Guide(model)
    trace = []
    C = np.array([1, 1, 1, 1.0723, 1.016565, 0.813252])
    signs = np.array([1.0, 1.0, 1.0, -1.0, -1.0, 1.0]) if fw == "v188" else np.ones(6)
    observed = [d.qpos.copy()] * delay
    for i in range(int(duration * 200)):
        t = i * 0.005
        if delay:
            observed.append(d.qpos.copy())
        q = (
            observed.pop(0) + rng.normal(size=6) * noise
            if delay
            else d.qpos.copy() + rng.normal(size=6) * noise
        )
        if control == "auto":
            cmd = loop.step(q, gap, 0.005, "a" if i == 60 else "")
        else:
            cmd = Command(q, np.zeros(6), DRAG_KD, model.gravity(q, gap), "FLOAT")
        ref = signs * quant(signs * cmd.ref, -12.5, 12.5, 16)
        kp = quant(cmd.kp, 0, 500, 12)
        kd = quant(cmd.kd, -5, 5, 12)
        ff = signs * quant(signs * cmd.ff / C, -16, 16, 12) * C
        vref = signs * quant(0.0, -45, 45, 12)
        # Spring-damper stand-in for an operator. Smooth motion begins at 0.6 s.
        # Decelerates at the end and stops supporting at 2.2 s. Never commands robot poses.
        for k in range(5):
            human = 0.0
            if 0.6 <= t < release:
                u = np.clip((t - 0.6) / 1.35, 0.0, 1.0)
                target = (
                    np.array([0.6, 0.85, -0.75, 0.25, -0.34, 0.28])
                    if direction is None
                    else direction
                ) * push
                refh = q0 + target * (1.0 - cos(pi * u)) / 2
                vel = target * pi / 2 / 1.35 * sin(pi * u)
                human = (refh - d.qpos) * np.array([55, 75, 60, 12, 10, 6]) + (
                    vel - d.qvel
                ) * np.array([6, 7, 5, 1.1, 0.9, 0.5])
            d.qfrc_applied[:] = ff + kp * (ref - d.qpos) + kd * (vref - d.qvel) + human
            mj.mj_step(m, d)
        tip = model.gravity(d.qpos, gap, True)[1] * 1000
        trace.append([round(t, 3), cmd.mode, *tip, *d.qpos, *d.qvel, *cmd.ff])
    return trace


def analyze(trace):
    modes = [r[1] for r in trace]
    xyz = np.array([r[2:5] for r in trace])
    d = np.linalg.norm(xyz - xyz[440], axis=1)
    travel = np.linalg.norm(xyz[440] - xyz[0])
    change = [(r[0], r[1]) for j, r in enumerate(trace) if not j or modes[j] != modes[j - 1]]
    return {
        "travel_mm": round(travel, 3),
        "drift_mm": round(d[-1], 3),
        "max_after_mm": round(max(d[440:]), 3),
        "transitions": change,
    }


Q0 = np.array([0.1, 1.4, -1.5, 0.15, 0.22, 0.11])
if __name__ == "__main__":
    compare()
    for delta in [0, 10, 30, -20]:
        print(delta, analyze(trial(Q0, delta)))
