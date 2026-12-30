"""The installed 250 x 350 mm target. Board axes are independent of OpenCV version."""
from dataclasses import dataclass

import cv2
import numpy as np

COLS, ROWS = 5, 7
SQUARE, MARKER = 0.050, 0.0375
BOARD_INFO = dict(squares_xy=[COLS, ROWS], square_m=SQUARE, marker_m=MARKER,
                  dictionary="DICT_4X4_50", origin="top_left_of_pattern",
                  axes="x_right_y_down_z_into_board")


@dataclass(frozen=True)
class Corners:
    ids: np.ndarray
    uv: np.ndarray

    @property
    def xyz(self):
        row, col = np.divmod(self.ids, COLS - 1)
        return np.column_stack((col + 1, row + 1, np.zeros(len(row)))) * SQUARE

    def require_plane(self):
        if len(self.ids) < 4 or len(np.unique(self.ids)) != len(self.ids):
            raise ValueError("至少需要 4 个有效且不同的棋盘内角点，请增加标定板可见面积")
        if np.linalg.matrix_rank(self.xyz[1:, :2] - self.xyz[0, :2]) < 2:
            raise ValueError("角点在同一直线上，请让相机看到更多行和列")


class Target:
    def __init__(self):
        a = cv2.aruco
        self.dictionary = a.getPredefinedDictionary(a.DICT_4X4_50)
        if hasattr(a, "CharucoBoard_create"):
            self.board = a.CharucoBoard_create(COLS, ROWS, SQUARE, MARKER, self.dictionary)
            first = self.board.objPoints[0]
        else:
            self.board = a.CharucoBoard((COLS, ROWS), SQUARE, MARKER, self.dictionary)
            first = self.board.getObjPoints()[0]
        # Marker 0 is in the top row. OpenCV 4.5.4 counts chess corners from
        # the bottom; 4.6 on the other workstation counts from the top.
        self.bottom_up = first[0, 1] > first[2, 1]

    def detect(self, rgb, lens=None):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        a = cv2.aruco
        if hasattr(a, "interpolateCornersCharuco"):
            markers, labels, _ = a.detectMarkers(gray, self.dictionary)
            if labels is None:
                return None
            options = {} if lens is None else dict(cameraMatrix=lens[0], distCoeffs=lens[1])
            _, points, ids = a.interpolateCornersCharuco(
                markers, labels, gray, self.board, **options)
        else:
            params = a.CharucoParameters()
            if lens is not None:
                params.cameraMatrix, params.distCoeffs = lens
            points, ids, _, _ = a.CharucoDetector(self.board, params).detectBoard(gray)
        if ids is None or not len(ids):
            return None
        ids = ids.ravel()
        if self.bottom_up:
            row, col = np.divmod(ids, COLS - 1)
            ids = (ROWS - 2 - row) * (COLS - 1) + col
        order = np.argsort(ids)
        return Corners(ids[order], points.reshape(-1, 2)[order].astype(float))
