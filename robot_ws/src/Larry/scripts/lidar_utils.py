#!/usr/bin/env python3
"""2D LiDAR polar clustering and minimal LLM-friendly formatting utilities."""
import math
from dataclasses import dataclass
from typing import Iterable, List, Optional

# ==============================================================================
# PARAMETRY KLASTERYZACJI LIDARU (łatwe do strojenia na górze pliku)
# ==============================================================================
LIDAR_MAX_RANGE = 15.0      # maksymalny zasięg raportowania [m] (zestrojone z 20->15 m, mniej szumu z dalekich budynków)
LIDAR_MIN_RANGE = 0.35      # minimalny zasięg (odfiltrowuje obudowę własną) [m]
LIDAR_MAX_OBJECTS = 6       # maksymalna liczba obiektów w raporcie (najbliższe)
LIDAR_JUMP_BASE = 1.00      # bazowy próg skoku głębokości między obiektami [m]
LIDAR_JUMP_RATIO = 0.18     # adaptacyjny próg skoku proporcjonalny do odległości
LIDAR_MAX_ANGLE_GAP = 0.08  # maksymalna przerwa kątowa wewnątrz jednego obiektu [rad]
LIDAR_SINGLE_RAY_MAX_DIST = 3.0  # pojedynczy promień zachowujemy tylko poniżej 3 m
LIDAR_MIN_FAR_WIDTH = 0.25  # powyżej 4 m odrzucamy drobne strzępy (<25 cm, np. krawędzie liści/okien)
LIDAR_FAR_WIDTH_DIST = 4.0  # próg odległości dla filtra drobnych strzępów [m]
LIDAR_ANGLE_SIGN = 1.0      # +1.0 = standard ROS (+rad = LEWO, -rad = PRAWO)
CAMERA_HALF_FOV_RAD = 0.50  # połowa kąta widzenia kamery (horizontal_fov = 1.0 rad)


@dataclass
class LidarCluster:
    distance: float         # minimalna odległość do powierzchni obiektu [m]
    angle_to: float         # kąt do środka obiektu [rad] (+ = LEWO, - = PRAWO)
    width_of_object: float  # przybliżona szerokość obiektu [m]
    ray_count: int          # liczba promieni w klastrze


def _normalize_angle(angle: float) -> float:
    """Normalizes an angle in radians to [-pi, +pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def _angular_diff(a: float, b: float) -> float:
    """Shortest unsigned angular distance between two angles in radians."""
    return abs(_normalize_angle(a - b))


def _finalize_cluster(points: List[tuple], angle_increment: float) -> LidarCluster:
    """Computes nearest distance, circular mean bearing, and chord width for a ray cluster."""
    min_dist = min(r for _, r in points)
    sin_sum = sum(math.sin(a) for a, _ in points)
    cos_sum = sum(math.cos(a) for a, _ in points)
    mean_angle = math.atan2(sin_sum, cos_sum)

    if len(points) == 1:
        _, r0 = points[0]
        width = max(0.10, r0 * abs(angle_increment))
    else:
        a0, r0 = points[0]
        a1, r1 = points[-1]
        x0, y0 = r0 * math.cos(a0), r0 * math.sin(a0)
        x1, y1 = r1 * math.cos(a1), r1 * math.sin(a1)
        chord = math.hypot(x1 - x0, y1 - y0)
        # Fallback if a very wide obstacle wraps almost 180 deg around endpoints
        min_arc = min_dist * abs(angle_increment) * max(1, len(points) - 1)
        width = max(chord, 0.10) if len(points) < 120 else max(chord, min_arc)

    return LidarCluster(
        distance=min_dist,
        angle_to=mean_angle,
        width_of_object=width,
        ray_count=len(points),
    )


def cluster_laser_scan(
    ranges: Iterable[float],
    angle_min: float,
    angle_increment: float,
    max_range: float = LIDAR_MAX_RANGE,
    min_range: float = LIDAR_MIN_RANGE,
    max_objects: int = LIDAR_MAX_OBJECTS,
    jump_base: float = LIDAR_JUMP_BASE,
    jump_ratio: float = LIDAR_JUMP_RATIO,
    max_angle_gap: float = LIDAR_MAX_ANGLE_GAP,
) -> List[LidarCluster]:
    """
    Groups raw 2D LaserScan rays into discrete polar object clusters sorted nearest-first.
    Angles follow ROS convention: +rad = LEFT, -rad = RIGHT, 0 = STRAIGHT.
    """
    valid_points: List[tuple] = []
    for idx, r in enumerate(ranges):
        if not isinstance(r, (int, float)) or not math.isfinite(r):
            continue
        if r < min_range or r > max_range:
            continue
        raw_angle = angle_min + idx * angle_increment
        angle = _normalize_angle(LIDAR_ANGLE_SIGN * raw_angle)
        valid_points.append((angle, float(r)))

    if not valid_points:
        return []

    raw_clusters: List[List[tuple]] = [[valid_points[0]]]
    for pt in valid_points[1:]:
        prev_angle, prev_r = raw_clusters[-1][-1]
        curr_angle, curr_r = pt
        ang_gap = _angular_diff(curr_angle, prev_angle)
        jump_thresh = max(jump_base, jump_ratio * min(prev_r, curr_r))
        if ang_gap <= max_angle_gap and abs(curr_r - prev_r) <= jump_thresh:
            raw_clusters[-1].append(pt)
        else:
            raw_clusters.append([pt])

    # Merge wrap-around cluster across +-pi seam (e.g., object directly behind robot)
    if len(raw_clusters) >= 2:
        first_angle, first_r = raw_clusters[0][0]
        last_angle, last_r = raw_clusters[-1][-1]
        ang_gap = _angular_diff(first_angle, last_angle)
        jump_thresh = max(jump_base, jump_ratio * min(first_r, last_r))
        if ang_gap <= max_angle_gap and abs(first_r - last_r) <= jump_thresh:
            raw_clusters[0] = raw_clusters[-1] + raw_clusters[0]
            raw_clusters.pop()

    clusters: List[LidarCluster] = []
    for pts in raw_clusters:
        if len(pts) == 1 and pts[0][1] > LIDAR_SINGLE_RAY_MAX_DIST:
            continue
        cluster = _finalize_cluster(pts, angle_increment)
        if cluster.distance > LIDAR_FAR_WIDTH_DIST and cluster.width_of_object < LIDAR_MIN_FAR_WIDTH:
            continue
        clusters.append(cluster)

    clusters.sort(key=lambda c: c.distance)
    return clusters[:max_objects]


def format_lidar_scan(
    scan_msg: Optional[object],
    max_range: float = LIDAR_MAX_RANGE,
    max_objects: int = LIDAR_MAX_OBJECTS,
) -> str:
    """Formats a ROS 2 sensor_msgs/LaserScan into a minimal labeled polar object list."""
    if scan_msg is None:
        return "[LIDAR SCAN] Sensor unavailable (no /scan message received yet)."

    effective_max = min(float(max_range), float(getattr(scan_msg, "range_max", max_range)))
    effective_min = max(LIDAR_MIN_RANGE, float(getattr(scan_msg, "range_min", LIDAR_MIN_RANGE)))

    clusters = cluster_laser_scan(
        ranges=scan_msg.ranges,
        angle_min=float(scan_msg.angle_min),
        angle_increment=float(scan_msg.angle_increment),
        max_range=effective_max,
        min_range=effective_min,
        max_objects=max_objects,
    )

    header = (
        f"[LIDAR SCAN | max_range={effective_max:.1f}m | 360 deg | "
        f"+rad=LEFT, -rad=RIGHT, 0=STRAIGHT | "
        f"camera_fov=-{CAMERA_HALF_FOV_RAD:.2f}..+{CAMERA_HALF_FOV_RAD:.2f} rad]"
    )
    if not clusters:
        return f"{header}\nNo objects detected within {effective_max:.1f}m."

    lines = [header]
    for i, c in enumerate(clusters, start=1):
        lines.append(
            f"object {i}: distance: {c.distance:.2f}m, "
            f"angle_to: {c.angle_to:+.2f} rad, "
            f"width_of_object: {c.width_of_object:.1f}m"
        )
    return "\n".join(lines)
