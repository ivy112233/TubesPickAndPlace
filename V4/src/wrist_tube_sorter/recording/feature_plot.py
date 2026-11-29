"""Explain the two causal J3 features with explicit source windows and view scope."""

import json
import math
from pathlib import Path

import numpy as np

FEATURE_PHASES = ("descending", "endpoint_hold", "obstruction_detected_hold", "monitor_unavailable_hold")


def feature_view(rows):
    """Select a contiguous measured-descent span and one illustrative current frame."""
    from .obstruction_monitor import ZDescentGate
    gate = ZDescentGate()
    moving = []
    for row in rows:
        if row.get("phase") not in ("descending", "obstruction_detected_hold", "monitor_unavailable_hold"):
            moving.append(False)
            gate.reset()
        elif "obstruction_actual_descending" in row:
            moving.append(row["obstruction_actual_descending"] == "1")
        else:
            active, _, _ = gate.update(row.get("tcp_source_unix_s"),
                                        row["flange_z_m"], row["joint3_source_unix_s"])
            moving.append(active)
    indices = [i for i, flag in enumerate(moving) if flag]
    if not indices:
        return None
    start, end = indices[0], indices[-1]
    valid = [i for i in indices if rows[i].get("j3_window_ready") == "1"
             and math.isfinite(float(rows[i].get("j3_window_mean_diff_nm") or "nan"))]
    # A real alert has precedence; otherwise the maximum is only a plot illustration.
    # A first confirmation may be the final automatic-stop row or occur during
    # an already-qualified candidate's pause. Keep that evidence in the plot.
    hits = [i for i, row in enumerate(rows) if row.get("phase") in FEATURE_PHASES
            and row.get("j3_window_ready") == "1"
            and math.isfinite(float(row.get("j3_window_mean_diff_nm") or "nan"))
            and row.get("obstruction_suspected") == "1"]
    if hits:
        end = max(end, hits[0])
    reference = hits[0] if hits else max(valid, key=lambda i: float(
        rows[i]["j3_window_mean_diff_nm"])) if valid else None
    return {"start": start, "end": end, "moving": moving,
            "reference": reference, "reference_kind": "first_alert" if hits else
            "maximum_moving_feature" if valid else "warming_up"}


def plot_j3_features(rows, csv_path, output_dir=None):
    """Draw raw J3 windows plus the two features, excluding leading/trailing waits."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    csv_path = Path(csv_path)
    output = csv_path.parent if output_dir is None else Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    view = feature_view(rows)
    if view is None:
        return None
    start, end, ref = view["start"], view["end"], view["reference"]
    stamps = np.array([float(row["joint3_source_unix_s"]) for row in rows])
    origin = stamps[start]
    times = stamps-origin
    visible = slice(start, end+1)
    x = times[visible]
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
    tau = np.array([float(row["joint3_torque_nm"]) for row in rows])
    axes[0].plot(x, tau[visible], color="gray", lw=.9, label="Raw SDK J3 torque")
    axes[0].set_ylabel("J3 torque (N m)")
    axes[0].set_title("Source data: two adjacent windows at the marked reference frame")
    details = {"source_csv": str(csv_path.resolve()),
               "view": "first to last measured-descending sample; interior pauses retained",
               "excluded": "loading, XY adjustment, leading static baseline, trailing stopped wait, lift",
               "source_time_zero_unix_s": origin,
               "record_elapsed_start_s": float(rows[start]["elapsed_s"]),
               "record_elapsed_end_s": float(rows[end]["elapsed_s"]),
               "reference_kind": view["reference_kind"],
               "window_example": None}
    if ref is not None:
        now = stamps[ref]
        earlier = (stamps > now-.8+1e-6)&(stamps <= now-.16+1e-6)
        recent = (stamps > now-.16+1e-6)&(stamps <= now+1e-6)
        # Windows use the distinct SDK frames consumed by the online extractor.
        unique = np.r_[True, np.diff(stamps)>0]
        phase = np.array([row.get("phase") in FEATURE_PHASES for row in rows])
        earlier &= unique&phase
        recent &= unique&phase
        a, b = float(tau[earlier].mean()), float(tau[recent].mean())
        tr = times[ref]
        axes[0].axvspan(tr-.8, tr-.16, color="#2878b5", alpha=.18,
                       label="Earlier 640 ms [t-800 ms, t-160 ms]")
        axes[0].axvspan(tr-.16, tr, color="#29965c", alpha=.22,
                       label="Recent 160 ms [t-160 ms, t]")
        axes[0].hlines(a, tr-.8, tr-.16, color="#2878b5", lw=2.5,
                       label=f"Earlier mean = {a:.3f} N m")
        axes[0].hlines(b, tr-.16, tr, color="#29965c", lw=2.5,
                       label=f"Recent mean = {b:.3f} N m")
        axes[0].set_title(f"Source windows: |recent mean - earlier mean| = {abs(b-a):.3f} N m")
        details["window_example"] = {"record_elapsed_reference_s": float(rows[ref]["elapsed_s"]),
                                     "view_reference_s": tr,
                                     "earlier_view_range_s": [tr-.8, tr-.16],
                                     "recent_view_range_s": [tr-.16, tr],
                                     "earlier_mean_nm": a, "recent_mean_nm": b,
                                     "difference_nm": abs(b-a),
                                     "recorded_feature_nm": float(rows[ref]["j3_window_mean_diff_nm"])}
        for axis in axes:
            axis.axvline(tr, color="red" if view["reference_kind"] == "first_alert" else "purple",
                         ls=":", label="First alert / window reference" if view["reference_kind"] == "first_alert"
                         else "Illustration at max moving feature (not an alert)")
    for axis, name, threshold, title in zip(
            axes[1:], ("j3_window_mean_diff_nm", "j3_fast_slow_diff_nm"),
            ("j3_window_threshold_nm", "j3_fast_slow_threshold_nm"),
            ("Feature 1: recent 160 ms vs earlier 640 ms mean difference",
             "Feature 2: fast/slow EWMA difference (80 / 640 ms time constants; not fixed windows)")):
        axis.plot(x, [float(rows[i].get(name) or "nan") for i in range(start, end+1)],
                  label="J3 change feature")
        if threshold in rows[0]:
            axis.plot(x, [float(rows[i].get(threshold) or "nan") for i in range(start, end+1)],
                      color="orange", ls="--", label="Frozen own-run threshold")
        axis.set_title(title)
        axis.set_ylabel("Absolute difference (N m)")
    paused = np.logical_not(view["moving"][start:end+1])
    for axis in axes:
        if "obstruction_actual_descending" in rows[0]:
            axis.fill_between(x, 0, 1, where=paused, transform=axis.get_xaxis_transform(),
                              color="gray", alpha=.12, label="Interior pause: detection disabled")
        axis.grid(alpha=.25)
        axis.legend(fontsize=8, ncol=2, loc="upper left")
        axis.set_xlim(x[0], x[-1] if x[-1]>x[0] else x[0]+.01)
    raw_min, raw_max = float(np.min(tau[visible])), float(np.max(tau[visible]))
    padding = max(.1, (raw_max-raw_min)*.15)
    axes[0].set_ylim(raw_min-padding, raw_max+padding)
    axes[-1].set_xlabel("Time since first measured descent (s), using SDK source timestamps")
    simulated = csv_path.with_name("metadata.json")
    prefix = "SIMULATED - " if simulated.exists() and json.loads(simulated.read_text()).get("mode") == "simulation" else ""
    fig.suptitle(prefix+"Measured descent only: baseline and trailing wait excluded", fontsize=14)
    fig.text(.5, .012, "Window colors illustrate ONE reference frame; both windows slide with time. "
             "EWMA has fading history, not a separate 640/160 ms split.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0,.035,1,.96])
    png = output/"j3_self_features.png"
    fig.savefig(png, dpi=160)
    fig.savefig(output/"j3_self_features.pdf")
    plt.close(fig)
    (output/"j3_feature_plot.json").write_text(json.dumps(details, indent=2, allow_nan=False)+"\n")
    return png
