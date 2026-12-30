"""Fixed ChArUco target, moving wrist, fixed overhead. T_a_b maps b to a, metres."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from common.geometry import rigid
from .board import BOARD_INFO, Corners
from .mask import base_flange, optics, initial_polygon
from .signals import ADAPTER, ANGLE, TOP, WRIST


def transform(rotation, translation):
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = np.ravel(translation)
    return rigid(t)


def vector(t):
    return np.r_[Rotation.from_matrix(t[:3, :3]).as_rotvec(), t[:3, 3]]


def matrix(v):
    return transform(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:])


def project(t, xyz, lens):
    if np.any(xyz @ t[2, :3] + t[2, 3] <= 0):
        raise ValueError("标定点落在相机后方，请检查姿态、板面方向与相机配置")
    uv = cv2.projectPoints(xyz, t[:3, :3], t[:3, 3], *lens)[0][:, 0]
    if not np.isfinite(uv).all():
        raise ValueError("角点投影无效")
    return uv


def rms(residual):
    return float(np.sqrt(np.mean(np.sum(np.square(residual), axis=1))))


def board_pose(points, lens):
    if points is None:
        raise ValueError("未识别到 ChArUco 板，请检查视野、清晰度和遮挡")
    points.require_plane()
    ok, r, t = cv2.solvePnP(points.xyz, points.uv, *lens, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("标定板位姿求解失败，请更换视角")
    pose = transform(cv2.Rodrigues(r)[0], t)
    # Printed front faces the camera. +Z points through the paper.
    if pose[:3, 2] @ pose[:3, 3] <= 0:
        raise ValueError("检测到标定板背面或镜像，请核对原始 RGB 画面")
    project(pose, points.xyz, lens)
    return pose


@dataclass(frozen=True)
class WristSample:
    points: Corners
    wrist_board: np.ndarray
    flange_base: np.ndarray
    frame_number: int


def wrist_sample(frame, points, lens):
    if frame.joints is None:
        raise ValueError("D435i 该帧没有配对的关节角")
    # Never substitute the latest feedback at keypress for this frame's angles.
    return WristSample(points, board_pose(points, lens),
                       np.linalg.inv(base_flange(frame.joints)), frame.number)


def hand_eye(samples, lens):
    if len(samples) < 3:
        raise ValueError("至少需要 3 个姿态，建议采集 15–20 个不同姿态")
    a = np.stack([s.wrist_board for s in samples])
    b = np.stack([s.flange_base for s in samples])
    motions = Rotation.from_matrix(b[1:, :3, :3] @ b[0, :3, :3].T).as_rotvec()
    # Exclude pure translations and effectively single-axis rotations at CAN resolution.
    if np.linalg.svd(motions, compute_uv=False)[1] <= ANGLE * np.sqrt(len(motions)):
        raise ValueError("旋转方向不足，请绕至少两个不平行的轴改变腕部姿态")
    # A_i X = Z B_i, world is the fixed board. OpenCV returns X=board<-base,
    # Z=wrist<-flange. The robot reports the opposite direction of B_i.
    def rt(poses):
        return ([np.ascontiguousarray(p[:3, :3]) for p in poses],
                [p[:3, 3:].copy() for p in poses])

    rx, tx, rz, tz = cv2.calibrateRobotWorldHandEye(
        *rt(a), *rt(b), method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
    initial = np.r_[vector(transform(rx, tx)), vector(transform(rz, tz))]
    xyz = [s.points.xyz for s in samples]

    # Refine both rigid transforms against the original pixel measurements,
    # allowing different ChArUco corners to be visible at different poses.
    def residuals(v):
        base_board = np.linalg.inv(matrix(v[:6]))
        wrist_flange = matrix(v[6:])
        return np.vstack([project(wrist_flange @ s.flange_base @ base_board, p, lens)
                          - s.points.uv for s, p in zip(samples, xyz)])

    result = least_squares(lambda v: residuals(v).ravel(), initial, loss="soft_l1")
    if not result.success or np.linalg.matrix_rank(result.jac) < 12:
        raise ValueError("联合标定未收敛或姿态退化，请增加不同倾角的姿态")
    errors = residuals(result.x)
    per_pose = np.split(errors, np.cumsum([len(p) for p in xyz])[:-1])
    return (matrix(result.x[:6]), matrix(result.x[6:]),
            rms(errors), [rms(e) for e in per_pose])


def solve(profiles, top_points, samples):
    if top_points is None:
        raise ValueError("请先在顶视无遮挡时按 T 采集 D455 参考图")
    top_lens = optics(profiles[TOP], TOP)
    top_board = board_pose(top_points, top_lens)
    board_base, wrist_flange, wrist_rms, errors = hand_eye(samples, optics(profiles[WRIST], WRIST))
    top_error = rms(project(top_board, top_points.xyz, top_lens) - top_points.uv)
    # Keep the original D455 mask and training interfaces intact.
    config = dict(sim=False, adapter=ADAPTER, camera=profiles[TOP], wrist_camera=profiles[WRIST],
                method="charuco_robot_world_hand_eye_v1", board=BOARD_INFO,
                T_camera_base=rigid(top_board @ board_base).tolist(),
                T_camera_board=top_board.tolist(), T_base_board=np.linalg.inv(board_base).tolist(),
                T_wrist_flange=wrist_flange.tolist(), closed_m=0.0,
                fit_rms_px=top_error, top_corner_count=len(top_points.ids),
                wrist_pose_count=len(samples), wrist_rms_px=wrist_rms, wrist_pose_rms_px=errors)
    return initial_polygon(config)


def validation_error(config, key, joints, points):
    """Compare the fitted chain against fresh pixels, without refitting the pose."""
    if points is None:
        raise ValueError("未检测到标定板")
    points.require_plane()
    if key == WRIST:
        lens = optics(config["wrist_camera"], WRIST)
        camera_base = rigid(config["T_wrist_flange"]) @ np.linalg.inv(base_flange(joints))
    else:
        lens = optics(config["camera"], TOP)
        camera_base = rigid(config["T_camera_base"])
    prediction = project(camera_base @ rigid(config["T_base_board"]), points.xyz, lens)
    return rms(prediction - points.uv)


def cross_view_error(config, joints, wrist_points, top_points):
    """Transfer a fresh wrist observation to D455 without using the fitted board pose."""
    if wrist_points is None or top_points is None:
        raise ValueError("请让两台相机同时看清板面并停稳")
    top_points.require_plane()
    wrist_board = board_pose(wrist_points, optics(config["wrist_camera"], WRIST))
    top_board = (rigid(config["T_camera_base"]) @ base_flange(joints)
                 @ np.linalg.inv(rigid(config["T_wrist_flange"])) @ wrist_board)
    prediction = project(top_board, top_points.xyz, optics(config["camera"], TOP))
    return rms(prediction - top_points.uv)
