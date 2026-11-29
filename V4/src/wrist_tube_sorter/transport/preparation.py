"""Build persisted complete low-height routes without sending robot commands."""

import numpy as np

from .service import Transport, RouteStore
from ..pressing.service import press_poses, validate_profile


def prepare_route(hardware, config, record, profile):
    validate_profile(profile, config)
    if profile["tool_id"] != record["tool_id"] or profile["rack_id"] != record["rack_id"]:
        raise ValueError("Tool/rack identities must match the taught slot")
    solver = Transport(hardware, config).ik
    measured = np.asarray(record["tcp_pose"], dtype=float)
    seed = np.asarray(record["joint_rad"], dtype=float)
    high = measured.copy()
    high[2] = max(config["transport"]["clearance_z_m"], measured[2])
    q = solver.solve(high, [seed], select_best=True)
    last = high
    placement = config["placement"]
    poses = press_poses(record, profile)
    release = measured.copy()
    release[2] = placement["release_z_m"]
    lifted = release.copy()
    lifted[2] = max(release[2], poses["clear"][2])
    poses["clear"][2] = lifted[2]
    targets = []
    for label, z in [("approach", placement["approach_z_m"]),
                     ("soft_start", placement["release_z_m"]+placement["soft_zone_m"]),
                     ("release", placement["release_z_m"])]:
        point = measured.copy(); point[2] = z
        targets.append((label, point))
    targets.extend([("release_clear", lifted), ("press_clear", poses["clear"]),
                    ("precontact", poses["precontact"]), ("contact", poses["contact"]),
                    ("press_end", poses["end"]), ("retreat", poses["clear"])])
    segments = []
    for label, target in targets:
        step = config["pressing"]["step_m"] if label in {"contact", "press_end"} else (
            placement["soft_step_m"] if label == "release" else config["transport"]["path_step_m"])
        try:
            tcp, joints = solver.path(last, target, q, step_m=step, extra_seeds=[seed])
        except Exception as error:
            from ..workflow.errors import TaskError
            raise TaskError("motion", "prepared_segment_unavailable", f"Cannot prepare segment {label}",
                            segment=label, target=target.tolist(),
                            cause=getattr(error, "details", {})) from error
        segments.append({"name": label, "start_tcp": last, "start_q": q,
                         "tcp_path": tcp, "joint_path": joints})
        q, last = joints[-1], target
    store = RouteStore(config.path(config["transport"]["routes_path"]))
    return store.save(record, profile, segments, backend=hardware.backend, config_hash=config.route_fingerprint)
