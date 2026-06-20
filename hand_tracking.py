from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


WRIST_IDX = 0
INDEX_TIP_IDX = 8
MIDDLE_MCP_IDX = 9


@dataclass
class HandInfo:
    palm_cx: float = 0.0
    palm_cy: float = 0.0
    index_tip_x: float = 0.0
    index_tip_y: float = 0.0
    wrist_x: float = 0.0
    wrist_y: float = 0.0
    label: str = "Unknown"
    velocity: float = 0.0


class _LandmarkSmoother:

    def __init__(self, window: int = 5):
        self._buf_x = deque(maxlen=window)
        self._buf_y = deque(maxlen=window)
        self._prev_x = None
        self._prev_y = None
        self.velocity = 0.0

    def update(self, x, y):
        self._buf_x.append(x)
        self._buf_y.append(y)

        sx = float(np.mean(self._buf_x))
        sy = float(np.mean(self._buf_y))

        if self._prev_x is not None:
            self.velocity = float(
                np.hypot(sx - self._prev_x, sy - self._prev_y)
            )
        else:
            self.velocity = 0.0

        self._prev_x = sx
        self._prev_y = sy

        return sx, sy

    def reset(self):
        self._buf_x.clear()
        self._buf_y.clear()
        self._prev_x = None
        self._prev_y = None
        self.velocity = 0.0


class HandTracker:

    def __init__(
        self,
        max_num_hands=2,
        detection_confidence=0.6,
        tracking_confidence=0.6,
        smoothness=5,
    ):

        self.enabled = True
        self._smoothness = smoothness
        self._smoothers = {}

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="hand_landmarker.task"
            ),
            running_mode=RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

        self._landmarker = HandLandmarker.create_from_options(options)
        self._last_result = None

    def set_smoothness(self, value):
        self._smoothness = max(1, int(value))

    def detect_hands(self, frame_bgr):

        if not self.enabled:
            return []

        h, w = frame_bgr.shape[:2]

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        result = self._landmarker.detect(mp_image)

        self._last_result = result

        if not result.hand_landmarks:
            for s in self._smoothers.values():
                s.reset()
            return []

        detected = []

        for i, landmarks in enumerate(result.hand_landmarks):

            if i < len(result.handedness):
                label = result.handedness[i][0].category_name
            else:
                label = "Unknown"

            if label not in self._smoothers:
                self._smoothers[label] = _LandmarkSmoother(
                    self._smoothness
                )

            smoother = self._smoothers[label]

            palm = landmarks[MIDDLE_MCP_IDX]

            raw_px = palm.x * w
            raw_py = palm.y * h

            sx, sy = smoother.update(raw_px, raw_py)

            info = HandInfo(
                palm_cx=sx,
                palm_cy=sy,
                index_tip_x=landmarks[INDEX_TIP_IDX].x * w,
                index_tip_y=landmarks[INDEX_TIP_IDX].y * h,
                wrist_x=landmarks[WRIST_IDX].x * w,
                wrist_y=landmarks[WRIST_IDX].y * h,
                label=label,
                velocity=smoother.velocity,
            )

            detected.append(info)

        return detected

    def draw_landmarks(
        self,
        frame_bgr,
        hand_infos,
        show_connections=True,
    ):

        if self._last_result is None:
            return

        if not self._last_result.hand_landmarks:
            return

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        ]

        h, w = frame_bgr.shape[:2]

        for hand in self._last_result.hand_landmarks:

            pts = []

            for lm in hand:
                x = int(lm.x * w)
                y = int(lm.y * h)

                pts.append((x, y))

                cv2.circle(
                    frame_bgr,
                    (x, y),
                    3,
                    (0, 255, 0),
                    -1,
                )

            if show_connections:
                for a, b in connections:
                    cv2.line(
                        frame_bgr,
                        pts[a],
                        pts[b],
                        (255, 0, 0),
                        1,
                    )

        for info in hand_infos:
            cx = int(info.palm_cx)
            cy = int(info.palm_cy)

            cv2.circle(
                frame_bgr,
                (cx, cy),
                8,
                (0, 255, 180),
                -1,
            )

            cv2.circle(
                frame_bgr,
                (cx, cy),
                10,
                (255, 255, 255),
                1,
            )

    def close(self):
        pass

    def __del__(self):
        pass


       
