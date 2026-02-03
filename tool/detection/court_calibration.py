"""Landmark-based court calibration for flexible camera angles."""

from dataclasses import dataclass
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class CourtLandmark:
    name: str
    required: bool
    court_position: Tuple[float, float]
    description: str = ""


COURT_LANDMARKS: Dict[str, CourtLandmark] = {
    'basket': CourtLandmark(
        name='basket',
        required=True,
        court_position=(0.0, 0.0),
        description='Center of the basket/rim'
    ),
    'free_throw': CourtLandmark(
        name='free_throw',
        required=True,
        court_position=(0.0, 15.0),
        description='Center of free throw line'
    ),
    'left_wing': CourtLandmark(
        name='left_wing',
        required=True,
        court_position=(-22.0, 14.0),
        description='Left wing of 3-point line'
    ),
    'right_wing': CourtLandmark(
        name='right_wing',
        required=True,
        court_position=(22.0, 14.0),
        description='Right wing of 3-point line'
    ),
    'baseline_left': CourtLandmark(
        name='baseline_left',
        required=False,
        court_position=(-25.0, -4.0),
        description='Left baseline corner'
    ),
    'baseline_right': CourtLandmark(
        name='baseline_right',
        required=False,
        court_position=(25.0, -4.0),
        description='Right baseline corner'
    ),
    'top_of_key': CourtLandmark(
        name='top_of_key',
        required=False,
        court_position=(0.0, 23.75),
        description='Top of the key / three-point arc'
    )
}


class CourtCalibrator:
    def __init__(self):
        self.landmarks: Dict[str, Tuple[float, float]] = {}
        self.homography = None
        self.scale = None
        self.orientation = None

    def add_landmark(self, name: str, position: Tuple[float, float]):
        if name not in COURT_LANDMARKS:
            raise ValueError(f"Unknown landmark: {name}")
        self.landmarks[name] = (float(position[0]), float(position[1]))

    def is_ready(self) -> bool:
        if 'basket' not in self.landmarks or 'free_throw' not in self.landmarks:
            return False
        if 'left_wing' not in self.landmarks or 'right_wing' not in self.landmarks:
            return False
        if 'baseline_left' not in self.landmarks and 'baseline_right' not in self.landmarks:
            return False
        return len(self.landmarks) >= 5

    def calibrate(self):
        if not self.is_ready():
            raise ValueError("Need basket, free throw, both wings, and one baseline corner")

        self.homography = self._compute_homography()
        self.scale = self._calculate_scale()
        self.orientation = self._calculate_orientation()

        return {
            'homography': self.homography,
            'scale': self.scale,
            'orientation': self.orientation,
            'landmarks': self.landmarks
        }

    def _compute_homography(self):
        src_points = []
        dst_points = []
        for name, img_pos in self.landmarks.items():
            landmark = COURT_LANDMARKS.get(name)
            if not landmark or landmark.court_position is None:
                continue
            src_points.append(img_pos)
            dst_points.append(landmark.court_position)

        src = np.array(src_points, dtype=np.float32)
        dst = np.array(dst_points, dtype=np.float32)

        if len(src) >= 4:
            H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is not None:
                return H
        if len(src) >= 3:
            H = cv2.getAffineTransform(src[:3], dst[:3])
            return np.vstack([H, [0, 0, 1]])
        raise ValueError("Need at least 3 landmarks to compute homography")

    def _calculate_scale(self) -> float:
        basket = np.array(self.landmarks['basket'])
        free_throw = np.array(self.landmarks['free_throw'])
        pixel_distance = np.linalg.norm(free_throw - basket)
        return pixel_distance / 15.0

    def _calculate_orientation(self):
        basket = np.array(self.landmarks['basket'])
        free_throw = np.array(self.landmarks['free_throw'])
        direction = free_throw - basket
        direction_norm = direction / (np.linalg.norm(direction) + 1e-6)
        perpendicular = np.array([-direction_norm[1], direction_norm[0]])
        angle = float(np.arctan2(direction[1], direction[0]))
        return {
            'basket': basket,
            'direction': direction_norm,
            'perpendicular': perpendicular,
            'angle': angle
        }
