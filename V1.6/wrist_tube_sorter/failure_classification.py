"""Stable failure categories shared by the CLI, GUI, and replay tools."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass(frozen=True)
class FailureClassification:
    """Normalized failure information suitable for result JSON and metrics."""

    category: str
    code: str
    phase: str
    label_zh: str
    retry_class: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def classify_failure(
    reason: str,
    result: Mapping[str, object] | None = None,
    inventory_state: str | None = None,
) -> FailureClassification:
    """Map noisy runtime messages to a small, stable taxonomy.

    The matcher intentionally uses the current run phase and inventory state
    as evidence in addition to the exception text.  This keeps messages such
    as a controller timeout during D415 alignment in the placement bucket,
    while a timeout during the source move remains a motion failure.
    """
    text = str(reason or "").lower()
    payload = result or {}
    phase = str(payload.get("phase") or "").lower()
    placement_started = bool(
        payload.get("destination_observation") is not None
        or payload.get("placement") is not None
        or payload.get("placement_servo") is not None
        or payload.get("placement_phase_started")
        or phase in {
            "destination_observation",
            "placement_transit",
            "placement_aligned",
            "release",
            "placement_verification",
        }
    )
    grasp_started = bool(
        payload.get("grasp_attempt_started")
        or payload.get("gripper_feedback_m") is not None
        or inventory_state == "IN_GRIPPER"
    )

    if any(token in text for token in ("操作员已停止", "operator", "cancel")):
        return FailureClassification(
            "operator", "operator_stop", "operator", "操作员停止", "stop"
        )

    # Camera model names occur in both geometry and transport errors. A D435
    # startup timeout before grasp must not be labelled a placement failure.
    if any(token in text for token in (
        "frame didn't arrive", "did not produce frames", "did not provide a fresh frame",
        "stream restarted after failure", "stream failed:", "stale d415 frame",
        "stale d435 frame", "reused a d415 source frame", "reused a d435 source frame",
    )):
        return FailureClassification(
            "hardware", "camera_frames", phase or "hardware", "相机取帧失败", "stop"
        )

    if any(token in text for token in (
        "cached image response", "cached response", "cache validation",
    )):
        return FailureClassification(
            "servo", "servo_response_validation", phase or "grasp_servo",
            "视觉雅可比校验失败", "retry_without_release",
        )
    if not placement_started and any(token in text for token in (
        "mouth contour", "lip-supported", "tube rim", "tube redetection",
        "real mouth", "mouth contour groups", "raw-innovation",
    )):
        return FailureClassification(
            "recognition", "recognition_mouth", phase or "grasp_servo",
            "抓取管口测量失败", "retry_without_release",
        )

    if not placement_started and any(token in text for token in (
        "command produced no joint motion", "command produced no motion",
    )):
        return FailureClassification(
            "motion", "motion_no_feedback_progress", phase or "motion", "机械臂未产生运动", "stop"
        )

    if any(
        token in text
        for token in (
            "destination",
            "placement",
            "place ",
            "place_",
            "d415",
            "d435",
            "放置",
            "槽位",
            "release",
            "tube bottom",
        )
    ) or placement_started:
        if any(token in text for token in ("release", "released", "释放")):
            code = "placement_release_verification"
        elif any(token in text for token in ("d415", "row", "a-k")):
            code = "placement_row_servo"
        elif any(token in text for token in ("d435", "column", "1-10")):
            code = "placement_column_servo"
        elif "destination" in text or "目标" in text:
            code = "placement_destination_detection"
        else:
            code = "placement_servo"
        return FailureClassification(
            "placement", code, "placement", "放置过程失败", "retry_if_reseated"
        )

    if any(
        token in text
        for token in (
            "observation",
            "occupancy",
            "registration",
            "target",
            "tracker",
            "tapir",
            "tube opening",
            "opening",
            "high-view",
            "consensus",
            "识别",
            "观察",
            "编号",
            "inventory",
        )
    ):
        code = (
            "recognition_tracking"
            if any(token in text for token in ("tracker", "tapir", "target scale"))
            else "recognition_observation"
        )
        return FailureClassification(
            "recognition", code, "observation", "识别过程失败", "retry_without_release"
        )

    if any(
        token in text
        for token in (
            "gripper",
            "grasp",
            "contact",
            "hold",
            "effort",
            "夹持",
            "抓取",
            "试管接触",
        )
    ) or grasp_started:
        code = (
            "grasp_hold_verification"
            if any(token in text for token in ("hold", "lift", "持管"))
            else "grasp_contact"
        )
        return FailureClassification(
            "grasp", code, "grasp", "抓取过程失败", "retry_if_reseated"
        )

    if any(
        token in text
        for token in (
            "piper",
            "can0",
            "camera",
            "realsense",
            "hardware",
            "enable",
            "初始化",
            "连接",
        )
    ):
        return FailureClassification(
            "hardware", "hardware_io", "hardware", "硬件或通信失败", "stop"
        )

    if any(
        token in text
        for token in (
            "joint",
            "tcp",
            "xy motion",
            "motion timed out",
            "command produced no motion",
            "motion",
            "移动",
            "超时",
            "ik",
        )
    ):
        return FailureClassification(
            "motion", "motion_controller", "motion", "机械臂运动失败", "stop"
        )

    return FailureClassification(
        "unknown", "unknown_runtime", "unknown", "未分类运行失败", "stop"
    )
