"""Private V1.6 grasp snapshot. See provenance.json; no V4 placement imports."""

from __future__ import annotations

from copy import deepcopy

def configure_workflow(config):
    """Resolve public workflow options into the existing validated helpers."""
    result = deepcopy(config)
    options = result.get("workflow", {})
    if not isinstance(options, dict):
        raise ValueError("workflow must be a mapping")
    if not options:
        return result
    boolean_options = (
        "target_observation_consensus", "high_view_early_exit",
        "reuse_high_view_identity", "reuse_source_empty_evidence",
    )
    for key in boolean_options:
        if key in options and not isinstance(options[key], bool):
            raise ValueError(f"workflow.{key} must be a boolean")
    perception = result["perception"]
    follow = result["grasp"]["target_follow"]
    tapir = follow.setdefault("tapir", {})
    if "target_observation_consensus" in options:
        perception["_target_observation_consensus"] = options["target_observation_consensus"]
    if options.get("target_observation_consensus", False):
        frames = options.get("source_first_batch_frames", 5)
        if (isinstance(frames, bool) or not isinstance(frames, int)
                or not 3 <= frames <= int(result["camera"]["median_frames"])):
            raise ValueError("workflow.source_first_batch_frames must be 3..median_frames")
        perception["_v2_source_fast_median_frames"] = frames
        perception["observation_occupancy_confirmations"] = max(
            2, int(perception.get("observation_occupancy_confirmations", 2)),
        )
    if "high_view_early_exit" in options:
        follow["_v2_high_view_early_exit_enabled"] = bool(
            options["high_view_early_exit"]
            and int(follow.get("high_view_verification", {}).get("frames", 5)) >= 4
        )
        # Four independent measurements remain necessary, even if the normal
        # verification uses fewer configured inliers or holds a missed frame.
        follow["_v2_high_view_early_exit_min_frames"] = 4
    if "reuse_high_view_identity" in options:
        tapir["_v2_skip_high_reanchor_if_stable"] = options["reuse_high_view_identity"]
    if "reuse_source_empty_evidence" in options:
        perception["_v2_post_place_reuse_source_consensus"] = options[
            "reuse_source_empty_evidence"
        ]
    return result


