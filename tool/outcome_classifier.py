"""Intelligent make/miss classification using multiple detection methods."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class MethodResult:
    outcome: str
    confidence: float
    method: str
    details: Dict

    @property
    def is_make(self) -> bool:
        return self.outcome == 'make'


@dataclass
class ShotOutcome:
    outcome: str
    confidence: float
    method: str
    camera_position: str = 'unknown'
    method_details: List[Dict] = field(default_factory=list)
    details: Dict = field(default_factory=dict)

    @property
    def is_make(self) -> bool:
        return self.outcome == 'make'


def interpolate_ball_tracks(points: List[Dict], max_gap: int = 6) -> List[Dict]:
    """Fill short gaps in ball tracks to smooth make/miss inference."""
    if not points:
        return []
    ordered = sorted(points, key=lambda t: t['frame'])
    filled = [ordered[0]]
    for curr, nxt in zip(ordered, ordered[1:]):
        gap = int(nxt['frame'] - curr['frame'])
        if gap > 1 and gap <= max_gap:
            for step in range(1, gap):
                t = step / gap
                filled.append({
                    'frame': int(curr['frame'] + step),
                    'x': curr['x'] + t * (nxt['x'] - curr['x']),
                    'y': curr['y'] + t * (nxt['y'] - curr['y']),
                    'width': (curr.get('width') or 0) + t * ((nxt.get('width') or 0) - (curr.get('width') or 0)),
                    'height': (curr.get('height') or 0) + t * ((nxt.get('height') or 0) - (curr.get('height') or 0))
                })
        filled.append(nxt)
    return filled


def _extract_court_point(value, frame_width: Optional[int], frame_height: Optional[int]) -> Optional[Tuple[float, float]]:
    x = None
    y = None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[0], value[1]
    elif isinstance(value, dict):
        if 'x_norm' in value and 'y_norm' in value and frame_width and frame_height:
            x = float(value['x_norm']) * float(frame_width)
            y = float(value['y_norm']) * float(frame_height)
        elif 'x' in value and 'y' in value:
            x = float(value['x'])
            y = float(value['y'])
    if x is None or y is None:
        return None
    if frame_width and frame_height and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        x *= float(frame_width)
        y *= float(frame_height)
    return float(x), float(y)


def _normalize_court_points(
    court_points: Optional[object],
    frame_width: Optional[int],
    frame_height: Optional[int]
) -> Dict[str, Tuple[float, float]]:
    if not court_points:
        return {}

    normalized: Dict[str, Tuple[float, float]] = {}
    if isinstance(court_points, dict):
        items = list(court_points.items())
    elif isinstance(court_points, list):
        items = list(enumerate(court_points))
    else:
        return {}

    for key, value in items:
        name = None
        if isinstance(key, str):
            name = key
        elif isinstance(value, dict):
            for label_key in ('name', 'label', 'id'):
                if label_key in value:
                    name = str(value[label_key])
                    break
        point = _extract_court_point(value, frame_width, frame_height)
        if point is None:
            continue
        if name:
            normalized[name] = point
        else:
            normalized[f'pt_{key}'] = point

    if not any(k in normalized for k in ('basket', 'left_wing', 'right_wing')):
        assumed_order = ['basket', 'free_throw', 'left_wing', 'right_wing', 'baseline_corner']
        for idx, name in enumerate(assumed_order):
            key = f'pt_{idx}'
            if key in normalized:
                normalized[name] = normalized[key]

    return normalized


def estimate_camera_position(
    court_points: Optional[object],
    frame_width: Optional[int],
    frame_height: Optional[int]
) -> Dict[str, object]:
    points = _normalize_court_points(court_points, frame_width, frame_height)
    if not frame_width or not frame_height or 'basket' not in points:
        return {'position': 'unknown', 'confidence': 0.0, 'rim_axis': 'vertical'}

    basket_x, _ = points['basket']
    center_x = float(frame_width) / 2.0
    basket_centered = abs(basket_x - center_x) <= float(frame_width) * 0.12

    left_wing = points.get('left_wing')
    right_wing = points.get('right_wing')
    wings_symmetric = False
    if left_wing and right_wing:
        left_dist = basket_x - left_wing[0]
        right_dist = right_wing[0] - basket_x
        if left_dist > 0 and right_dist > 0:
            avg_dist = (left_dist + right_dist) / 2.0
            if avg_dist > 0:
                wings_symmetric = abs(left_dist - right_dist) <= avg_dist * 0.25

    if basket_centered and wings_symmetric:
        return {'position': 'behind_shooter', 'confidence': 0.85, 'rim_axis': 'depth'}
    if basket_x <= float(frame_width) / 3.0:
        return {'position': 'sideline_right', 'confidence': 0.7, 'rim_axis': 'horizontal'}
    if basket_x >= float(frame_width) * 2.0 / 3.0:
        return {'position': 'sideline_left', 'confidence': 0.7, 'rim_axis': 'horizontal'}
    return {'position': 'unknown', 'confidence': 0.4, 'rim_axis': 'vertical'}


class IntelligentOutcomeClassifier:
    """Multi-method shot outcome classifier."""

    def __init__(
        self,
        rim_zone: Optional[Dict],
        net_zone: Optional[Dict],
        court_points: Optional[Dict] = None,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None
    ):
        self.rim_zone = self._normalize_box(rim_zone)
        self.net_zone = self._normalize_box(net_zone)
        self.court_points = court_points
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.camera_position = estimate_camera_position(court_points, frame_width, frame_height)

        self.velocity_drop_threshold = 0.3

    def classify_shot(self, ball_tracks: List[Dict]) -> ShotOutcome:
        if not ball_tracks or len(ball_tracks) < 5:
            return ShotOutcome(
                outcome='miss',
                confidence=0.0,
                method='insufficient_data',
                camera_position=self.camera_position.get('position', 'unknown'),
                method_details=[],
                details={'reason': 'too_few_tracks'}
            )

        prepared_tracks = self._prepare_tracks(ball_tracks)
        interpolated_tracks = interpolate_ball_tracks(prepared_tracks)

        rim_result = self._detect_rim_passage(interpolated_tracks) if self.rim_zone else None
        scale_result = self._detect_rim_passage_by_scale(interpolated_tracks, self.rim_zone, self.net_zone)
        traj_result = self._analyze_trajectory(interpolated_tracks)
        net_result = self._analyze_net_zone(interpolated_tracks)

        return self._weighted_vote(rim_result, scale_result, traj_result, net_result)

    def _normalize_box(self, box: Optional[Dict]) -> Optional[Dict]:
        if not box:
            return None
        if 'x1' in box and 'x2' in box:
            x1 = float(box['x1'])
            y1 = float(box['y1'])
            x2 = float(box['x2'])
            y2 = float(box['y2'])
        elif 'width' in box and 'height' in box:
            x = float(box.get('x', 0))
            y = float(box.get('y', 0))
            w = float(box.get('width', 0))
            h = float(box.get('height', 0))
            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h
        else:
            return None
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return {'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2}

    def _prepare_tracks(self, ball_tracks: List[Dict]) -> List[Dict]:
        prepared = []
        for track in ball_tracks:
            x, y = self._track_center(track)
            prepared.append({
                'frame': int(track.get('frame', 0) or 0),
                'x': float(x),
                'y': float(y),
                'width': float(track.get('width', 0) or 0),
                'height': float(track.get('height', 0) or 0),
                'confidence': float(track.get('confidence', 0) or 0)
            })
        return prepared

    def _track_center(self, track: Dict) -> Tuple[float, float]:
        if 'x' in track and 'y' in track:
            return float(track['x']), float(track['y'])
        if 'center' in track and track['center'] is not None:
            return float(track['center'][0]), float(track['center'][1])
        return 0.0, 0.0

    def _detect_rim_passage(self, ball_tracks: List[Dict]) -> Optional[MethodResult]:
        if not self.rim_zone:
            return None

        rim_x1 = self.rim_zone['x1']
        rim_y1 = self.rim_zone['y1']
        rim_x2 = self.rim_zone['x2']
        rim_y2 = self.rim_zone['y2']
        rim_center_y = (rim_y1 + rim_y2) / 2.0
        rim_height = max(1.0, rim_y2 - rim_y1)

        near_rim = []
        for track in ball_tracks:
            x, y = self._track_center(track)
            if rim_x1 <= x <= rim_x2 and abs(y - rim_center_y) < rim_height * 2.5:
                near_rim.append(track)

        if len(near_rim) < 2:
            return None

        positions = [self._track_center(t) for t in near_rim]
        frames = [int(t.get('frame', 0)) for t in near_rim]

        entry_above = False
        exit_below = False
        velocity_drop = False

        for i in range(len(positions) - 1):
            y_curr = positions[i][1]
            y_next = positions[i + 1][1]
            if y_next > y_curr and y_curr < rim_center_y < y_next:
                entry_above = True
            frame_delta = frames[i + 1] - frames[i]
            if frame_delta > 0 and i < len(positions) - 2:
                vy = (y_next - y_curr) / frame_delta
                y_future = positions[i + 2][1]
                frame_delta_future = frames[i + 2] - frames[i + 1]
                if frame_delta_future > 0:
                    vy_future = (y_future - y_next) / frame_delta_future
                    if vy_future < vy * (1.0 - self.velocity_drop_threshold):
                        velocity_drop = True

        if positions[-1][1] > rim_center_y:
            exit_below = True

        confidence = 0.0
        if entry_above:
            confidence += 0.4
        if exit_below:
            confidence += 0.3
        if velocity_drop:
            confidence += 0.3

        return MethodResult(
            outcome='make' if entry_above and exit_below and velocity_drop else 'miss',
            confidence=confidence,
            method='rim_passage',
            details={
                'entry_above_rim': entry_above,
                'exit_below_rim': exit_below,
                'velocity_drop': velocity_drop,
                'near_rim_tracks': len(near_rim)
            }
        )

    def _detect_rim_passage_by_scale(
        self,
        ball_tracks: List[Dict],
        rim_zone: Optional[Dict],
        net_zone: Optional[Dict]
    ) -> MethodResult:
        if not ball_tracks or len(ball_tracks) < 5:
            return MethodResult(
                outcome='unknown',
                confidence=0.0,
                method='scale',
                details={'reason': 'insufficient_tracks'}
            )

        sizes = []
        for track in ball_tracks:
            width = float(track.get('width', 0) or 0)
            height = float(track.get('height', 0) or 0)
            if width > 0 and height > 0:
                x, y = self._track_center(track)
                sizes.append({
                    'frame': int(track.get('frame', len(sizes))),
                    'size': width * height,
                    'x': float(x),
                    'y': float(y)
                })

        if len(sizes) < 5:
            return MethodResult(
                outcome='unknown',
                confidence=0.0,
                method='scale',
                details={'reason': 'insufficient_size_data', 'samples': len(sizes)}
            )

        n = len(sizes)
        early = sizes[:n // 3] if n >= 6 else sizes[:2]
        late = sizes[2 * n // 3:] if n >= 6 else sizes[-2:]

        avg_early_size = sum(s['size'] for s in early) / len(early)
        avg_late_size = sum(s['size'] for s in late) / len(late)
        min_size = min(s['size'] for s in sizes)
        max_size = max(s['size'] for s in sizes)

        min_idx = next(i for i, s in enumerate(sizes) if s['size'] == min_size)
        min_size_point = sizes[min_idx]

        shrink_ratio = min_size / avg_early_size if avg_early_size > 0 else 1.0
        recovery_ratio = avg_late_size / min_size if min_size > 0 else 1.0
        overall_change = avg_late_size / avg_early_size if avg_early_size > 0 else 1.0

        early_y = sum(s['y'] for s in early) / len(early)
        late_y = sum(s['y'] for s in late) / len(late)

        significant_shrink = shrink_ratio < 0.7
        significant_recovery = recovery_ratio > 1.3
        ends_larger = overall_change > 1.1
        ball_fell_down = late_y > early_y + 10.0
        min_in_middle = 0.2 < (min_idx / n) < 0.8

        stays_small = avg_late_size < avg_early_size * 0.85
        ball_stayed_level = abs(late_y - early_y) < 20.0
        no_significant_shrink = shrink_ratio > 0.85
        size_variance = (max_size - min_size) / avg_early_size if avg_early_size > 0 else 0.0
        low_variance = size_variance < 0.2

        make_signals = sum([
            significant_shrink and significant_recovery,
            ends_larger,
            ball_fell_down,
            min_in_middle and significant_shrink
        ])
        miss_signals = sum([
            stays_small,
            ball_stayed_level and not significant_recovery,
            no_significant_shrink,
            low_variance
        ])

        print(
            "  [Scale Logic] "
            f"shrink_ratio={shrink_ratio:.2f}, "
            f"recovery_ratio={recovery_ratio:.2f}, "
            f"overall_change={overall_change:.2f}"
        )
        print(
            "  [Scale Logic] "
            f"early_y={early_y:.0f}, late_y={late_y:.0f}, ball_fell={ball_fell_down}"
        )
        print(f"  [Scale Logic] make_signals={make_signals}, miss_signals={miss_signals}")

        details = {
            'min_size': float(min_size),
            'min_frame': int(min_size_point.get('frame', 0)),
            'min_x': float(min_size_point.get('x', 0)),
            'min_y': float(min_size_point.get('y', 0)),
            'shrink_ratio': float(shrink_ratio),
            'recovery_ratio': float(recovery_ratio),
            'overall_change': float(overall_change),
            'make_signals': int(make_signals),
            'miss_signals': int(miss_signals)
        }

        if significant_shrink and significant_recovery and ball_fell_down:
            return MethodResult(
                outcome='make',
                confidence=0.80,
                method='scale',
                details={**details, 'reason': 'shrink_recovery_and_fall'}
            )

        if ends_larger and ball_fell_down and min_in_middle:
            return MethodResult(
                outcome='make',
                confidence=0.70,
                method='scale',
                details={**details, 'reason': 'ball_fell_through'}
            )

        if significant_shrink and significant_recovery:
            return MethodResult(
                outcome='make',
                confidence=0.65,
                method='scale',
                details={**details, 'reason': 'shrink_then_recovery'}
            )

        if stays_small and not significant_recovery:
            return MethodResult(
                outcome='miss',
                confidence=0.75,
                method='scale',
                details={**details, 'reason': 'ball_stayed_small_airball'}
            )

        if low_variance and no_significant_shrink:
            return MethodResult(
                outcome='miss',
                confidence=0.60,
                method='scale',
                details={**details, 'reason': 'minimal_size_change'}
            )

        if ball_stayed_level and not ends_larger:
            return MethodResult(
                outcome='miss',
                confidence=0.55,
                method='scale',
                details={**details, 'reason': 'ball_stayed_level'}
            )

        if make_signals > miss_signals:
            confidence = min(0.9, 0.5 + (make_signals - miss_signals) * 0.1)
            return MethodResult(
                outcome='make',
                confidence=confidence,
                method='scale',
                details={**details, 'reason': 'weak_make_signals'}
            )

        if miss_signals > make_signals:
            confidence = min(0.9, 0.5 + (miss_signals - make_signals) * 0.1)
            return MethodResult(
                outcome='miss',
                confidence=confidence,
                method='scale',
                details={**details, 'reason': 'weak_miss_signals'}
            )

        return MethodResult(
            outcome='unknown',
            confidence=0.0,
            method='scale',
            details={**details, 'reason': 'no_clear_pattern'}
        )

    def _analyze_trajectory(self, ball_tracks: List[Dict]) -> Optional[MethodResult]:
        if len(ball_tracks) < 10 or not self.rim_zone:
            return None

        positions = np.array([self._track_center(t) for t in ball_tracks], dtype=np.float32)
        frames = np.array([int(t.get('frame', 0)) for t in ball_tracks], dtype=np.float32)
        if len(frames) < 3:
            return None

        apex_idx = int(np.argmin(positions[:, 1]))
        apex_y = float(positions[apex_idx, 1])

        velocities_y = np.diff(positions[:, 1]) / np.diff(frames)
        velocity_drops = []
        for i in range(len(velocities_y) - 1):
            if velocities_y[i + 1] - velocities_y[i] < -2.0:
                velocity_drops.append(i + 1)

        rim_x1 = self.rim_zone['x1']
        rim_y1 = self.rim_zone['y1']
        rim_x2 = self.rim_zone['x2']
        rim_y2 = self.rim_zone['y2']
        rim_center_x = (rim_x1 + rim_x2) / 2.0
        rim_center_y = (rim_y1 + rim_y2) / 2.0
        rim_width = max(1.0, rim_x2 - rim_x1)
        rim_height = max(1.0, rim_y2 - rim_y1)

        camera_position = self.camera_position.get('position', 'unknown')
        if camera_position == 'behind_shooter':
            x_tolerance = rim_width * 2.0
            y_tolerance = rim_height * 5.0
        else:
            x_tolerance = rim_width * 1.5
            y_tolerance = rim_height * 2.0

        spatial_gate = any(
            abs(float(x) - rim_center_x) <= x_tolerance
            and abs(float(y) - rim_center_y) <= y_tolerance
            for x, y in positions
        )

        apex_above_rim = apex_y < rim_y1
        velocity_drop_near = len(velocity_drops) > 0

        details = {
            'apex_y': apex_y,
            'apex_above_rim': apex_above_rim,
            'velocity_drops': len(velocity_drops),
            'spatial_gate': spatial_gate
        }

        if not spatial_gate:
            tracks_near_rim = [
                t for t in ball_tracks
                if abs(self._track_center(t)[0] - rim_center_x) < x_tolerance
                and abs(self._track_center(t)[1] - rim_center_y) < y_tolerance
            ]
            print("  [Trajectory Debug] Checking spatial gate...")
            print(
                "  [Trajectory Debug] Rim region: "
                f"center=({rim_center_x:.0f}, {rim_center_y:.0f}), "
                f"tolerance_x={x_tolerance:.0f}, tolerance_y={y_tolerance:.0f}"
            )
            print(f"  [Trajectory Debug] Tracks passing through rim region: {len(tracks_near_rim)}")
            if not tracks_near_rim and ball_tracks:
                min_dist = float('inf')
                closest_track = None
                for t in ball_tracks:
                    x, y = self._track_center(t)
                    dist = ((x - rim_center_x) ** 2 + (y - rim_center_y) ** 2) ** 0.5
                    if dist < min_dist:
                        min_dist = dist
                        closest_track = t
                if closest_track:
                    x, y = self._track_center(closest_track)
                    print(
                        "  [Trajectory Debug] Closest approach: "
                        f"frame={closest_track.get('frame', '?')}, "
                        f"x={x:.0f}, y={y:.0f}, distance={min_dist:.0f}px"
                    )
            return MethodResult(
                outcome='miss',
                confidence=0.6,
                method='trajectory',
                details={**details, 'reason': 'spatial_gate_failed'}
            )

        is_make = apex_above_rim and velocity_drop_near
        confidence = 0.5 if apex_above_rim else 0.2
        if velocity_drop_near:
            confidence += 0.3

        return MethodResult(
            outcome='make' if is_make else 'miss',
            confidence=confidence,
            method='trajectory',
            details=details
        )

    def _analyze_net_zone(self, ball_tracks: List[Dict]) -> MethodResult:
        if not self.net_zone:
            return MethodResult(
                outcome='miss',
                confidence=0.0,
                method='net_zone',
                details={'reason': 'no_net_zone'}
            )

        net_x1 = self.net_zone['x1']
        net_y1 = self.net_zone['y1']
        net_x2 = self.net_zone['x2']
        net_y2 = self.net_zone['y2']

        inside = [
            t for t in ball_tracks
            if net_x1 <= self._track_center(t)[0] <= net_x2
            and net_y1 <= self._track_center(t)[1] <= net_y2
        ]

        if not inside:
            return MethodResult(
                outcome='miss',
                confidence=0.8,
                method='net_zone',
                details={'entered_zone': False}
            )

        first_in = inside[0]
        last_in = inside[-1]
        before = [t for t in ball_tracks if int(t.get('frame', 0)) < int(first_in.get('frame', 0))]
        after = [t for t in ball_tracks if int(t.get('frame', 0)) > int(last_in.get('frame', 0))]

        entered_from_above = bool(before and self._track_center(before[-1])[1] < net_y1)
        exited_below = bool(after and self._track_center(after[0])[1] > net_y2)
        dwell_frames = int(last_in.get('frame', 0)) - int(first_in.get('frame', 0))

        is_make = entered_from_above and exited_below and dwell_frames >= 3
        confidence = 0.3
        if entered_from_above:
            confidence += 0.2
        if exited_below:
            confidence += 0.2
        if dwell_frames >= 5:
            confidence += 0.1

        return MethodResult(
            outcome='make' if is_make else 'miss',
            confidence=min(confidence, 0.8),
            method='net_zone',
            details={
                'entered_zone': True,
                'entered_from_above': entered_from_above,
                'exited_below': exited_below,
                'dwell_frames': dwell_frames,
                'tracks_in_zone': len(inside)
            }
        )

    def _weighted_vote(
        self,
        rim_result: Optional[MethodResult],
        scale_result: Optional[MethodResult],
        trajectory_result: Optional[MethodResult],
        net_zone_result: MethodResult
    ) -> ShotOutcome:
        position = self.camera_position.get('position', 'unknown')
        weights_by_position = {
            'behind_shooter': {'rim_passage': 0.3, 'scale': 0.7, 'trajectory': 0.2},
            'sideline_left': {'rim_passage': 0.7, 'scale': 0.3, 'trajectory': 0.2},
            'sideline_right': {'rim_passage': 0.7, 'scale': 0.3, 'trajectory': 0.2},
            'unknown': {'rim_passage': 0.5, 'scale': 0.5, 'trajectory': 0.2}
        }
        weights = weights_by_position.get(position, weights_by_position['unknown'])

        rim_weight = weights['rim_passage']
        scale_weight = weights['scale']
        trajectory_weight = weights['trajectory']

        if rim_result and rim_result.outcome == 'miss' and rim_result.confidence > 0.6:
            trajectory_weight = 0.0

        method_details = []
        make_score = 0.0
        miss_score = 0.0

        def apply_vote(method_name: str, result: Optional[MethodResult], weight: float) -> None:
            nonlocal make_score, miss_score
            outcome = result.outcome if result else 'unknown'
            confidence = float(result.confidence) if result else 0.0
            entry = {
                'method': method_name,
                'outcome': outcome,
                'confidence': confidence,
                'weight': float(weight)
            }
            if result and result.details:
                entry['details'] = result.details
                if 'reason' in result.details:
                    entry['reason'] = result.details['reason']
            method_details.append(entry)
            if outcome in ('make', 'miss') and weight > 0.0:
                effective = weight * confidence
                if outcome == 'make':
                    make_score += effective
                else:
                    miss_score += effective

        apply_vote('rim_passage', rim_result, rim_weight)
        apply_vote('scale', scale_result, scale_weight)
        apply_vote('trajectory', trajectory_result, trajectory_weight)
        apply_vote('net_zone', net_zone_result, 0.0)

        total = make_score + miss_score
        if total > 0:
            outcome = 'make' if make_score > miss_score else 'miss'
            confidence = max(make_score, miss_score) / total
        else:
            outcome = net_zone_result.outcome
            confidence = net_zone_result.confidence

        return ShotOutcome(
            outcome=outcome,
            confidence=confidence,
            method='weighted_vote',
            camera_position=position,
            method_details=method_details,
            details={
                'make_score': float(make_score),
                'miss_score': float(miss_score),
                'camera_position': self.camera_position,
                'trajectory_weight': trajectory_weight
            }
        )
