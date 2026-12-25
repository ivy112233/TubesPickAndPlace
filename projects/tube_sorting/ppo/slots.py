"""V4 A-to-B slot geometry. Keep recorded anchors separate from the requested pair."""
from __future__ import annotations

from copy import copy, deepcopy
from types import SimpleNamespace

import numpy as np

from .policy_io import PAIR, ga, require
from .policy import order
from .vision import rgb, wrist
from tube_sorting.common.calibration.camera.records import checked_reference
from tube_sorting.common.workflow import central_batch


def select(source: str, dest: str) -> tuple[str, str]:
    pair = order(source, dest)
    require(pair[0][0] == "A" and pair[1][0] == "B", "V4 仅支持从 A 架到 B 架")
    return pair


def locations(survey, pair: tuple) -> np.ndarray:
    return np.array([(survey.poses[name[0]] @ np.r_[
        survey.slots[name[0]][wrist.NAMES.index(name[1:])], 1.])[:3] for name in pair])


def nominal(survey, ref: dict, pair: tuple) -> tuple:
    """Predict nominal input features only. No claim about live occupancy or rim visibility."""
    require(select(*pair) == pair and survey.pair == PAIR, "Unexpected reference order")
    reference = locations(survey, pair)
    offsets = reference - np.asarray(ref["rack"])
    xy = ga.SIM.copy()
    uv = survey.marks.uv.copy()
    for j, plane in enumerate((rgb.RIM, rgb.CELL)):
        grid = rgb.lattice(plane)
        new, old = (grid[rgb.NAMES.index(key)] for key in (pair[j], PAIR[j]))
        xy[j] += 1000 * (new[:2] - old[:2])
        uv[j] += rgb.project(new) - rgb.project(old)
    preview = copy(survey)
    preview.pair = pair
    preview.marks = SimpleNamespace(pair=pair, uv=uv)
    return preview, dict(ref, pair=pair, selected_rack=reference, offset_m=offsets, sim_xy=xy)


def slot_profile(cfg, profile: dict, survey, pair: tuple, *, live: bool = False) -> dict:
    """Recompute V4 clearance from the original measured H3 and D9 priors."""
    require(profile["clearance_basis"] == "fixed_batch",
            "V4 fixed rack calibration required")
    result = deepcopy(profile)
    batch = result["rack_batch"]
    src, dst = [ga.read(checked_reference(batch[key], cfg.root))
                for key in ("source_prior", "target_prior")]
    geometry = ga.read(checked_reference(result["geometry"], cfg.root))["racks"]
    a, b = (key[1:] for key in pair)
    source, target = geometry["1"]["slots_m"], geometry["2"]["slots_m"]
    require(src["slot"] == batch["reference_source"] == "H3"
            and dst["slot"] == batch["reference_target"] == "D9"
            and np.allclose(survey.slots["A"][wrist.NAMES.index(a)], source[a])
            and np.allclose(survey.slots["B"][wrist.NAMES.index(b)], target[b]),
            "Rack coordinates disagree with the measured reference")
    ds = np.subtract(source[a], source[src["slot"]])
    dt = np.subtract(target[b], target[dst["slot"]])
    us, ut = central_batch._displacement(src, ds), central_batch._displacement(dst, dt)
    # Compare live heights with the same OBS3 projection used in clearance().
    # Keep the independent H3/D9 slopes for the insertion depth bounds below.
    offsets = locations(survey, pair) - locations(survey, PAIR)
    top = ga.read(ga.A / "hover/pick/source/source_prior.json")["tube_top_base_xyz_m"] + offsets[0]
    grid = ga.read(ga.A / "hover/destination/target_prior.json")["base_xyz_m"] + offsets[1]
    batch.update(source=a, source_delta_m=ds.tolist(), target_delta_m=dt.tolist(),
                 source_top_m=top.tolist(), target_grid_m=grid.tolist(),
                 source_rack_xy_m=source[a][:2], target_rack_m=target[b])
    result.update(slot=b, flange_xy_m=(batch["reference_xy_m"] + ut[:2]).tolist())
    # The station evaluates these bounds once, together with measured heights.
    batch.update(source_dz_m=float(us[2]), target_dz_m=float(ut[2]))
    # Raise both the loaded crossing and the first alignment stop by the
    # predicted loss of clearance. Never lower them or move the release plane.
    drop = min(0., us[2], survey.poses["A"][2, :3] @ ds, top[2] - batch["reference_source_z_m"])
    rise = max(0., ut[2], survey.poses["B"][2, :3] @ dt, grid[2] - batch["reference_target_z_m"])
    extra = float(rise - drop)
    if batch["reference_entry_m"] + extra < result["entry_limit_m"]:
        extra = 0.
    result["clearance_lift_m"] = extra
    result["entry_limit_m"] += extra
    if not live:
        central_batch._bounds(result, us[2], ut[2])
    # deploy.offline solves the full PPO path (including wrist yaw) and any
    # requested press. The legacy batch preview assumes a straight wrist.
    return result
