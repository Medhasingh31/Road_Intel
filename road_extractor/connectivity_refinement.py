"""
connectivity_refinement.py — Optional Road Connectivity Enhancement Module
===========================================================================
Completely independent, removable post-geometry connectivity refinement layer
for ROADINTEL.

Does NOT modify:
  - U-Net architecture or model weights
  - Raw mask or repaired mask generation
  - Existing morphology or spur pruning in postprocess.py / geometry.py
  - Existing topology / graph construction or export schemas

PIPELINE POSITION (when ENABLE_CONNECTIVITY_REFINEMENT is enabled)
------------------------------------------------------------------
  repaired_mask ──┐
  probability_map ├──► refine_connectivity() ──► refined RoadGeometry copy
  geometry ───────┘                                    │
                                                       ▼
                                              topology.build_topology()

If this file is removed or disabled, pipeline.py logs the fallback reason (when
enabled) and executes the original pipeline unchanged.
"""

from __future__ import annotations

import json
import logging
import math
import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from road_extractor.geometry import (
    RoadGeometry,
    RoadSegment,
    _N8,
    _arc_length,
    _build_distance_transform,
    _classify_pixels,
    _cluster_pixel_set,
    _dominant_direction,
    _estimate_width,
    _junction_representatives,
    _mean_curvature,
    _same_junction_cluster,
    _sample_mean_color,
    _segment_bbox,
    _skeleton_neighbors,
    _trace_segment,
    extract_skeleton,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_PROFILE = "conservative"

REFINEMENT_PROFILES: dict[str, dict] = {
    "conservative": {
        # Exact original default behavior.
        "max_gap_px": 55.0,
        "max_angle_deviation_deg": 42.0,
        "max_direction_mismatch_deg": 50.0,
        "enable_t_junction_snapping": True,
        "t_junction_max_gap_px": 28.0,
        "t_junction_max_approach_deg": 38.0,
        "t_junction_min_incident_deg": 35.0,
        "t_junction_min_junction_clearance_px": 6.0,
        "t_junction_prob_margin": 0.05,
        "min_endpoint_prob": 0.22,
        "min_gap_mean_prob": 0.18,
        "min_gap_p25_prob": 0.08,
        "short_occlusion_max_gap_px": 16.0,
        "short_occlusion_min_endpoint_prob": 0.45,
        "short_occlusion_max_angle_deg": 22.0,
        "min_mask_support_ratio": 0.05,
        "max_path_ratio": 1.45,
        "crossing_clearance_px": 2,
        "max_junction_degree": 4,
        "max_parallel_lateral_ratio": None,
        "short_branch_min_length_px": 5.0,
        "short_branch_max_length_px": 20.0,
        "short_branch_min_prob": 0.35,
        "short_branch_min_mask_support": 0.65,
        "min_segment_length_px": 5.0,
    },
    "balanced": {
        # Moderately relaxed experimental profile with parallel-road protection.
        "max_gap_px": 85.0,
        "max_angle_deviation_deg": 52.0,
        "max_direction_mismatch_deg": 62.0,
        "enable_t_junction_snapping": True,
        "t_junction_max_gap_px": 42.0,
        "t_junction_max_approach_deg": 48.0,
        "t_junction_min_incident_deg": 30.0,
        "t_junction_min_junction_clearance_px": 5.0,
        "t_junction_prob_margin": 0.02,
        "min_endpoint_prob": 0.15,
        "min_gap_mean_prob": 0.12,
        "min_gap_p25_prob": 0.04,
        "short_occlusion_max_gap_px": 26.0,
        "short_occlusion_min_endpoint_prob": 0.30,
        "short_occlusion_max_angle_deg": 32.0,
        "min_mask_support_ratio": 0.05,
        "max_path_ratio": 1.60,
        "crossing_clearance_px": 2,
        "max_junction_degree": 4,
        "max_parallel_lateral_ratio": 0.55,
        "short_branch_min_length_px": 4.0,
        "short_branch_max_length_px": 28.0,
        "short_branch_min_prob": 0.24,
        "short_branch_min_mask_support": 0.50,
        "min_segment_length_px": 3.0,
    },
    "aggressive": {
        # Permissive candidate detection; higher false-positive risk.
        "max_gap_px": 120.0,
        "max_angle_deviation_deg": 65.0,
        "max_direction_mismatch_deg": 78.0,
        "enable_t_junction_snapping": True,
        "t_junction_max_gap_px": 60.0,
        "t_junction_max_approach_deg": 60.0,
        "t_junction_min_incident_deg": 25.0,
        "t_junction_min_junction_clearance_px": 4.0,
        "t_junction_prob_margin": 0.00,
        "min_endpoint_prob": 0.08,
        "min_gap_mean_prob": 0.06,
        "min_gap_p25_prob": 0.00,
        "short_occlusion_max_gap_px": 40.0,
        "short_occlusion_min_endpoint_prob": 0.18,
        "short_occlusion_max_angle_deg": 42.0,
        "min_mask_support_ratio": 0.00,
        "max_path_ratio": 1.80,
        "crossing_clearance_px": 1,
        "max_junction_degree": 5,
        "max_parallel_lateral_ratio": 0.75,
        "short_branch_min_length_px": 3.0,
        "short_branch_max_length_px": 36.0,
        "short_branch_min_prob": 0.14,
        "short_branch_min_mask_support": 0.35,
        "min_segment_length_px": 2.0,
    },
}


@dataclass
class ConnectivityRefinementConfig:
    """Tunable thresholds for connectivity refinement profiles."""

    profile: str = DEFAULT_PROFILE

    # --- Endpoint analysis ---
    tangent_lookahead_px: int = 8
    endpoint_prob_radius_px: int = 3
    nearest_endpoints_k: int = 5

    # --- Endpoint-to-endpoint gap candidates ---
    min_gap_px: float = 2.0
    max_gap_px: float = 55.0
    max_angle_deviation_deg: float = 42.0
    max_direction_mismatch_deg: float = 50.0
    same_component_min_detour_ratio: float = 3.0
    max_parallel_lateral_ratio: Optional[float] = None

    # --- Endpoint-to-segment (T-junction) gap candidates ---
    enable_t_junction_snapping: bool = True
    t_junction_max_gap_px: float = 28.0
    t_junction_max_approach_deg: float = 38.0
    t_junction_min_incident_deg: float = 35.0
    t_junction_min_junction_clearance_px: float = 6.0
    t_junction_prob_margin: float = 0.05

    # --- Probability & mask evidence gates ---
    min_endpoint_prob: float = 0.22
    min_gap_mean_prob: float = 0.18
    min_gap_p25_prob: float = 0.08
    short_occlusion_max_gap_px: float = 16.0
    short_occlusion_min_endpoint_prob: float = 0.45
    short_occlusion_max_angle_deg: float = 22.0
    min_mask_support_ratio: float = 0.05
    max_path_ratio: float = 1.45

    # --- Structure safety gates ---
    crossing_clearance_px: int = 2
    max_junction_degree: int = 4

    # --- Short branch preservation / recovery ---
    enable_short_branch_recovery: bool = True
    short_branch_min_length_px: float = 5.0
    short_branch_max_length_px: float = 20.0
    short_branch_min_prob: float = 0.35
    short_branch_min_mask_support: float = 0.65

    # --- Tracing ---
    min_segment_length_px: float = 5.0
    width_sample_stride: int = 5

    @classmethod
    def from_profile(cls, profile: Optional[str] = None, **overrides) -> "ConnectivityRefinementConfig":
        """Build a configuration from a named profile ('conservative' | 'balanced' | 'aggressive')."""
        requested = (profile or os.getenv("CONNECTIVITY_REFINEMENT_PROFILE") or DEFAULT_PROFILE).strip().lower()
        if requested not in REFINEMENT_PROFILES:
            logger.warning(
                "Unknown CONNECTIVITY_REFINEMENT_PROFILE '%s'; falling back to '%s'.",
                requested,
                DEFAULT_PROFILE,
            )
            requested = DEFAULT_PROFILE
        values = dict(REFINEMENT_PROFILES[requested])
        values["profile"] = requested
        values.update(overrides)
        return cls(**values)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EndpointInfo:
    """Metadata computed for a single degree-1 skeleton endpoint."""

    point: tuple[int, int]
    component_id: int
    direction: tuple[float, float]  # unit outward vector (dy, dx)
    local_confidence: float
    nearest_endpoints: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "point": [int(self.point[0]), int(self.point[1])],
            "component_id": int(self.component_id),
            "direction_dy_dx": [round(self.direction[0], 4), round(self.direction[1], 4)],
            "local_confidence": round(float(self.local_confidence), 4),
            "nearest_endpoints": self.nearest_endpoints,
        }


@dataclass
class GapCandidate:
    """A candidate missing road connection with full audit metrics."""

    start: tuple[int, int]
    end: tuple[int, int]
    kind: str  # "endpoint_to_endpoint" | "endpoint_to_segment"
    distance_px: float
    angle_a_deg: float
    angle_b_deg: float
    direction_mismatch_deg: float
    endpoint_confidence: float
    path_mean_prob: float
    path_p25_prob: float
    mask_support: float
    path_ratio: float
    crosses_structure: bool
    same_component: bool
    score: float
    accepted: bool = False
    reason: str = ""
    path: list[tuple[int, int]] = field(default_factory=list)

    def to_dict(self, include_path: bool = False) -> dict:
        data = {
            "start": [int(self.start[0]), int(self.start[1])],
            "end": [int(self.end[0]), int(self.end[1])],
            "kind": self.kind,
            "distance_px": round(float(self.distance_px), 2),
            "angle_a_deg": round(float(self.angle_a_deg), 2),
            "angle_b_deg": round(float(self.angle_b_deg), 2),
            "direction_mismatch_deg": round(float(self.direction_mismatch_deg), 2),
            "endpoint_confidence": round(float(self.endpoint_confidence), 4),
            "path_mean_prob": round(float(self.path_mean_prob), 4),
            "path_p25_prob": round(float(self.path_p25_prob), 4),
            "mask_support": round(float(self.mask_support), 4),
            "path_ratio": round(float(self.path_ratio), 3),
            "crosses_structure": bool(self.crosses_structure),
            "same_component": bool(self.same_component),
            "score": round(float(self.score), 4),
            "accepted": bool(self.accepted),
            "reason": self.reason,
        }
        if include_path:
            data["path"] = [[int(y), int(x)] for y, x in self.path]
        return data


@dataclass
class RefinementResult:
    """Outputs of a single connectivity refinement pass."""

    refined_geometry: RoadGeometry
    original_skeleton: np.ndarray
    refined_skeleton: np.ndarray
    bridge_mask: np.ndarray
    recovered_branch_mask: np.ndarray
    endpoints: list[EndpointInfo]
    accepted_connections: list[GapCandidate]
    rejected_connections: list[GapCandidate]
    recovered_branches: list[dict]
    metrics_before: dict
    metrics_after: dict
    config: ConnectivityRefinementConfig

    def to_summary(self) -> dict:
        rejection_counts = Counter(
            cand.reason for cand in self.rejected_connections if cand.reason
        )
        return {
            "enabled": True,
            "profile": self.config.profile,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
            "config": asdict(self.config),
            "endpoint_count": len(self.endpoints),
            "accepted_connection_count": len(self.accepted_connections),
            "rejected_connection_count": len(self.rejected_connections),
            "recovered_branch_count": len(self.recovered_branches),
            "rejection_reasons": dict(rejection_counts),
            "accepted_connections": [
                c.to_dict(include_path=True) for c in self.accepted_connections
            ],
            "rejected_connections": [
                c.to_dict(include_path=False) for c in self.rejected_connections[:200]
            ],
            "recovered_branches": self.recovered_branches,
            "endpoints": [e.to_dict() for e in self.endpoints],
        }


# ---------------------------------------------------------------------------
# Geometry & vector helpers
# ---------------------------------------------------------------------------

def _normalize(dy: float, dx: float) -> Optional[tuple[float, float]]:
    mag = math.hypot(dy, dx)
    if mag < 1e-6:
        return None
    return (dy / mag, dx / mag)


def _angle_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    dot = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1]))
    return math.degrees(math.acos(dot))


def _line_pixels(p0: tuple[int, int], p1: tuple[int, int], shape: tuple[int, int]) -> list[tuple[int, int]]:
    """Return ordered pixel coordinates along a straight line from p0 to p1."""
    num = max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]), 1) + 1
    ys = np.linspace(p0[0], p1[0], num).round().astype(int)
    xs = np.linspace(p0[1], p1[1], num).round().astype(int)
    h, w = shape
    ordered: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for y, x in zip(ys.tolist(), xs.tolist()):
        if 0 <= y < h and 0 <= x < w and (y, x) not in seen:
            ordered.append((y, x))
            seen.add((y, x))
    return ordered


def _path_arc_length(path: list[tuple[int, int]]) -> float:
    if len(path) < 2:
        return 0.0
    return float(
        sum(
            math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
            for i in range(len(path) - 1)
        )
    )


def _smoothed_outward_direction(
    endpoint: tuple[int, int],
    skeleton: np.ndarray,
    lookahead_px: int = 8,
) -> Optional[tuple[float, float]]:
    """Estimate a stable outward unit direction (dy, dx) at an endpoint.

    Traces backward up to *lookahead_px* pixels along the skeleton and averages
    the chord directions from interior pixels toward the endpoint. This avoids
    staircase noise caused by reading only the single immediate neighbor.
    """
    prev: Optional[tuple[int, int]] = None
    cur = endpoint
    trace = [cur]
    for _ in range(max(1, lookahead_px)):
        nbrs = [n for n in _skeleton_neighbors(cur[0], cur[1], skeleton) if n != prev]
        if not nbrs:
            break
        # Stop if we hit a junction so the tangent reflects this branch only.
        if cur != endpoint and len(_skeleton_neighbors(cur[0], cur[1], skeleton)) >= 3:
            break
        nxt = nbrs[0]
        trace.append(nxt)
        prev, cur = cur, nxt

    if len(trace) < 2:
        return None

    sum_dy = 0.0
    sum_dx = 0.0
    for idx in range(1, len(trace)):
        dy = float(endpoint[0] - trace[idx][0])
        dx = float(endpoint[1] - trace[idx][1])
        vec = _normalize(dy, dx)
        if vec is None:
            continue
        # Weight pixels slightly farther along the arm up to stabilize staircase angles.
        weight = float(idx)
        sum_dy += vec[0] * weight
        sum_dx += vec[1] * weight

    return _normalize(sum_dy, sum_dx)


def _local_tangent_at_interior(
    point: tuple[int, int],
    skeleton: np.ndarray,
    half_window: int = 4,
) -> Optional[tuple[float, float]]:
    """Estimate the undirected unit tangent (dy, dx) along a degree-2 pixel."""
    nbrs = _skeleton_neighbors(point[0], point[1], skeleton)
    if len(nbrs) != 2:
        return None

    def walk(first: tuple[int, int]) -> tuple[int, int]:
        prev, cur = point, first
        for _ in range(max(1, half_window - 1)):
            cands = [n for n in _skeleton_neighbors(cur[0], cur[1], skeleton) if n != prev]
            if len(cands) != 1:
                break
            prev, cur = cur, cands[0]
        return cur

    a = walk(nbrs[0])
    b = walk(nbrs[1])
    return _normalize(float(b[0] - a[0]), float(b[1] - a[1]))


def _local_endpoint_confidence(
    point: tuple[int, int],
    probability_map: np.ndarray,
    repaired_mask: np.ndarray,
    radius: int = 3,
) -> float:
    """Measure local U-Net probability around a road endpoint."""
    h, w = probability_map.shape
    y, x = point
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    patch_prob = probability_map[y0:y1, x0:x1]
    patch_mask = repaired_mask[y0:y1, x0:x1] > 0
    if np.any(patch_mask):
        return float(np.mean(patch_prob[patch_mask]))
    if patch_prob.size:
        return float(np.mean(patch_prob))
    return 0.0


def _route_gap_path(
    p0: tuple[int, int],
    p1: tuple[int, int],
    probability_map: np.ndarray,
    max_gap_px: float,
) -> list[tuple[int, int]]:
    """Find a low-cost probability-guided 1-px path between two points.

    Uses skimage.graph.route_through_array on a padded local crop when
    available, with a straight-line fallback.
    """
    try:
        from skimage.graph import route_through_array
    except ImportError:
        return _line_pixels(p0, p1, probability_map.shape)

    h, w = probability_map.shape
    pad = max(8, int(math.ceil(max_gap_px * 0.5)) + 2)
    y0 = max(0, min(p0[0], p1[0]) - pad)
    y1 = min(h, max(p0[0], p1[0]) + pad + 1)
    x0 = max(0, min(p0[1], p1[1]) - pad)
    x1 = min(w, max(p0[1], p1[1]) + pad + 1)

    local_prob = np.clip(probability_map[y0:y1, x0:x1], 0.0, 1.0)
    # Small constant bias keeps routes compact when probabilities are flat.
    cost = (1.0 - local_prob) + 0.05
    try:
        route, _ = route_through_array(
            cost,
            (p0[0] - y0, p0[1] - x0),
            (p1[0] - y0, p1[1] - x0),
            fully_connected=True,
            geometric=True,
        )
        return [(int(y + y0), int(x + x0)) for y, x in route]
    except Exception as exc:
        logger.debug("route_through_array failed (%s); falling back to straight line", exc)
        return _line_pixels(p0, p1, probability_map.shape)


def _crosses_unrelated_skeleton(
    p0: tuple[int, int],
    p1: tuple[int, int],
    path: list[tuple[int, int]],
    skeleton: np.ndarray,
    clearance_px: int = 2,
) -> bool:
    """Return True if path interior comes too close to unrelated skeleton pixels."""
    if len(path) <= 2:
        return False
    h, w = skeleton.shape
    ignore_dist = float(clearance_px + 2)
    ys_skel, xs_skel = np.where(skeleton > 0)
    if ys_skel.size == 0:
        return False

    # Dilate only within the local path bounding box for speed.
    py0 = max(0, min(p[0] for p in path) - clearance_px - 1)
    py1 = min(h, max(p[0] for p in path) + clearance_px + 2)
    px0 = max(0, min(p[1] for p in path) - clearance_px - 1)
    px1 = min(w, max(p[1] for p in path) + clearance_px + 2)

    local_skel = (skeleton[py0:py1, px0:px1] > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * clearance_px + 1, 2 * clearance_px + 1),
    )
    blocked = cv2.dilate(local_skel, kernel) > 0

    for y, x in path[1:-1]:
        if math.hypot(y - p0[0], x - p0[1]) <= ignore_dist:
            continue
        if math.hypot(y - p1[0], x - p1[1]) <= ignore_dist:
            continue
        ly, lx = y - py0, x - px0
        if 0 <= ly < blocked.shape[0] and 0 <= lx < blocked.shape[1] and blocked[ly, lx]:
            return True
    return False


def _evaluate_path_evidence(
    path: list[tuple[int, int]],
    probability_map: np.ndarray,
    dilated_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Return (mean_prob, p25_prob, mask_support) over the interior of path."""
    interior = path[1:-1] if len(path) > 2 else path
    if not interior:
        return 0.0, 0.0, 0.0
    probs = np.array([float(probability_map[y, x]) for y, x in interior], dtype=np.float32)
    support = np.array([float(dilated_mask[y, x] > 0) for y, x in interior], dtype=np.float32)
    return float(np.mean(probs)), float(np.percentile(probs, 25)), float(np.mean(support))


def _skeleton_metrics(skeleton: np.ndarray) -> dict:
    """Compute summary structural metrics directly from a binary skeleton."""
    skel = (skeleton > 0).astype(np.uint8)
    junctions, endpoints = _classify_pixels(skel)
    clusters, _ = _cluster_pixel_set(junctions)
    n_labels, _ = cv2.connectedComponents(skel, connectivity=8)
    return {
        "skeleton_pixels": int(np.count_nonzero(skel)),
        "endpoints": int(len(endpoints)),
        "junctions": int(len(clusters)),
        "junction_pixels": int(len(junctions)),
        "connected_components": max(0, int(n_labels) - 1),
    }


def _skeleton_shortest_path_length(
    p0: tuple[int, int],
    p1: tuple[int, int],
    skeleton: np.ndarray,
    max_steps: int,
) -> Optional[float]:
    """BFS distance along the skeleton to detect redundant same-component links."""
    if p0 == p1:
        return 0.0
    from collections import deque

    queue = deque([(p0, 0.0)])
    visited = {p0}
    while queue:
        cur, dist = queue.popleft()
        if dist > max_steps:
            continue
        for nxt in _skeleton_neighbors(cur[0], cur[1], skeleton):
            if nxt in visited:
                continue
            step = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])
            ndist = dist + step
            if nxt == p1:
                return ndist
            if ndist <= max_steps:
                visited.add(nxt)
                queue.append((nxt, ndist))
    return None


# ---------------------------------------------------------------------------
# Step 1 — Preserve / recover genuine short branches removed during pruning
# ---------------------------------------------------------------------------

def recover_short_branches(
    pruned_skeleton: np.ndarray,
    repaired_mask: np.ndarray,
    probability_map: np.ndarray,
    config: ConnectivityRefinementConfig,
) -> tuple[np.ndarray, list[dict]]:
    """Recover genuine short road branches dropped by spur pruning.

    Only considers pixels present in extract_skeleton(repaired_mask) that are
    missing from *pruned_skeleton*, attached at a single valid anchor pixel,
    and strongly supported by both the U-Net probability map and repaired mask.
    Never removes any existing skeleton pixel.
    """
    skel = (pruned_skeleton > 0).astype(np.uint8).copy()
    branch_mask = np.zeros_like(skel, dtype=np.uint8)
    recovered: list[dict] = []

    if not config.enable_short_branch_recovery:
        return branch_mask, recovered

    unpruned = (extract_skeleton(repaired_mask > 0) > 0).astype(np.uint8)
    removed = ((unpruned > 0) & (skel == 0)).astype(np.uint8)
    if not np.any(removed):
        return branch_mask, recovered

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(removed, connectivity=8)
    h, w = skel.shape
    mask_u8 = (repaired_mask > 0).astype(np.uint8)

    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < int(math.floor(config.short_branch_min_length_px)) or area > int(
            math.ceil(config.short_branch_max_length_px) * 1.5
        ):
            continue

        ys, xs = np.where(labels == label)
        pixels = [(int(y), int(x)) for y, x in zip(ys.tolist(), xs.tolist())]

        # Find skeleton pixels touching this removed component.
        anchors: set[tuple[int, int]] = set()
        for y, x in pixels:
            for dy, dx in _N8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] > 0:
                    anchors.add((ny, nx))

        # Only recover true single-attachment side branches. With 8-connectivity
        # a perpendicular branch touching a horizontal/vertical line typically
        # borders 2-3 adjacent pixels along that same attachment point, whereas
        # a loop/bridge touches two separate locations.
        if not anchors:
            continue
        anchor_list = sorted(anchors)
        max_anchor_spread = max(
            (
                math.hypot(a[0] - b[0], a[1] - b[1])
                for i, a in enumerate(anchor_list)
                for b in anchor_list[i + 1 :]
            ),
            default=0.0,
        )
        if max_anchor_spread > 2.5:
            continue
        anchor = min(
            anchor_list,
            key=lambda a: min(math.hypot(y - a[0], x - a[1]) for y, x in pixels),
        )
        anchor_degree = len(_skeleton_neighbors(anchor[0], anchor[1], skel))
        if anchor_degree + 1 > config.max_junction_degree:
            continue

        # Approximate branch length via max Euclidean span from anchor.
        span = max(math.hypot(y - anchor[0], x - anchor[1]) for y, x in pixels)
        if span < config.short_branch_min_length_px or span > config.short_branch_max_length_px:
            continue

        mean_prob = float(np.mean([probability_map[y, x] for y, x in pixels]))
        mask_support = float(np.mean([mask_u8[y, x] for y, x in pixels]))
        if mean_prob < config.short_branch_min_prob:
            continue
        if mask_support < config.short_branch_min_mask_support:
            continue

        # Ensure recovered component itself is simple (no dense blob).
        comp_local = (labels == label).astype(np.uint8)
        branch_endpoints = sum(
            1 for y, x in pixels if len(_skeleton_neighbors(y, x, comp_local)) <= 1
        )
        if branch_endpoints > 2:
            continue

        for y, x in pixels:
            branch_mask[y, x] = 1
        recovered.append(
            {
                "anchor": [int(anchor[0]), int(anchor[1])],
                "pixel_count": area,
                "span_px": round(float(span), 2),
                "mean_prob": round(mean_prob, 4),
                "mask_support": round(mask_support, 4),
            }
        )

    return branch_mask, recovered


# ---------------------------------------------------------------------------
# Step 2 — Endpoint detection
# ---------------------------------------------------------------------------

def detect_endpoints(
    skeleton: np.ndarray,
    probability_map: np.ndarray,
    repaired_mask: np.ndarray,
    config: ConnectivityRefinementConfig,
) -> tuple[list[EndpointInfo], np.ndarray]:
    """Identify all degree-1 skeleton endpoints with direction and confidence."""
    skel = (skeleton > 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(skel, connectivity=8)
    _, ep_set = _classify_pixels(skel)
    ep_points = sorted(ep_set)

    infos: list[EndpointInfo] = []
    for pt in ep_points:
        direction = _smoothed_outward_direction(
            pt, skel, lookahead_px=config.tangent_lookahead_px
        )
        if direction is None:
            continue
        conf = _local_endpoint_confidence(
            pt,
            probability_map,
            repaired_mask,
            radius=config.endpoint_prob_radius_px,
        )
        infos.append(
            EndpointInfo(
                point=pt,
                component_id=int(labels[pt[0], pt[1]]),
                direction=direction,
                local_confidence=conf,
            )
        )

    # Populate nearest-neighbor distances for auditability.
    for i, info in enumerate(infos):
        dists = []
        for j, other in enumerate(infos):
            if i == j:
                continue
            d = math.hypot(other.point[0] - info.point[0], other.point[1] - info.point[1])
            dists.append((d, other.point))
        dists.sort(key=lambda item: item[0])
        info.nearest_endpoints = [
            {"point": [int(p[0]), int(p[1])], "distance_px": round(float(d), 2)}
            for d, p in dists[: config.nearest_endpoints_k]
        ]

    return infos, labels


# ---------------------------------------------------------------------------
# Step 3 — Candidate identification, direction & confidence gating
# ---------------------------------------------------------------------------

def _score_candidate(
    distance_px: float,
    max_gap_px: float,
    angle_a_deg: float,
    angle_b_deg: float,
    path_mean_prob: float,
    mask_support: float,
    kind: str,
) -> float:
    prox = max(0.0, 1.0 - distance_px / max(max_gap_px, 1e-6))
    align_a = max(0.0, 1.0 - angle_a_deg / 90.0)
    align_b = max(0.0, 1.0 - angle_b_deg / 90.0)
    align = 0.5 * (align_a + align_b)
    prob = max(0.0, min(1.0, path_mean_prob))
    support = max(0.0, min(1.0, mask_support))
    score = 0.35 * prob + 0.30 * align + 0.25 * prox + 0.10 * support
    if kind == "endpoint_to_segment":
        # Slightly prefer clean endpoint-to-endpoint continuations over T-snaps.
        score *= 0.92
    return float(score)


def _find_endpoint_to_endpoint_candidates(
    endpoints: list[EndpointInfo],
    skeleton: np.ndarray,
    probability_map: np.ndarray,
    dilated_mask: np.ndarray,
    config: ConnectivityRefinementConfig,
) -> list[GapCandidate]:
    candidates: list[GapCandidate] = []
    for i in range(len(endpoints)):
        a = endpoints[i]
        for j in range(i + 1, len(endpoints)):
            b = endpoints[j]
            dy = float(b.point[0] - a.point[0])
            dx = float(b.point[1] - a.point[1])
            dist = math.hypot(dy, dx)
            if dist < config.min_gap_px or dist > config.max_gap_px:
                continue

            gap_vec = _normalize(dy, dx)
            if gap_vec is None:
                continue
            neg_gap = (-gap_vec[0], -gap_vec[1])
            neg_dir_b = (-b.direction[0], -b.direction[1])

            angle_a = _angle_deg(a.direction, gap_vec)
            angle_b = _angle_deg(b.direction, neg_gap)
            mismatch = _angle_deg(a.direction, neg_dir_b)
            same_comp = a.component_id == b.component_id
            ep_conf = 0.5 * (a.local_confidence + b.local_confidence)

            cand = GapCandidate(
                start=a.point,
                end=b.point,
                kind="endpoint_to_endpoint",
                distance_px=dist,
                angle_a_deg=angle_a,
                angle_b_deg=angle_b,
                direction_mismatch_deg=mismatch,
                endpoint_confidence=ep_conf,
                path_mean_prob=0.0,
                path_p25_prob=0.0,
                mask_support=0.0,
                path_ratio=1.0,
                crosses_structure=False,
                same_component=same_comp,
                score=0.0,
            )

            if (
                a.local_confidence < config.min_endpoint_prob
                or b.local_confidence < config.min_endpoint_prob
            ):
                cand.reason = "low_endpoint_confidence"
                candidates.append(cand)
                continue

            if (
                angle_a > config.max_angle_deviation_deg
                or angle_b > config.max_angle_deviation_deg
                or mismatch > config.max_direction_mismatch_deg
            ):
                cand.reason = "incompatible_direction"
                candidates.append(cand)
                continue

            # Guard against diagonal bridges between unrelated parallel roads
            # (e.g. dual carriageways or opposite roof edges).
            if config.max_parallel_lateral_ratio is not None and mismatch <= 28.0:
                lat_a = abs(math.sin(math.radians(angle_a)))
                lat_b = abs(math.sin(math.radians(angle_b)))
                if lat_a > config.max_parallel_lateral_ratio and lat_b > config.max_parallel_lateral_ratio:
                    cand.reason = "parallel_road_offset"
                    candidates.append(cand)
                    continue

            if same_comp:
                detour = _skeleton_shortest_path_length(
                    a.point,
                    b.point,
                    skeleton,
                    max_steps=int(math.ceil(dist * config.same_component_min_detour_ratio)),
                )
                if detour is not None and detour <= dist * config.same_component_min_detour_ratio:
                    cand.reason = "same_component_redundant"
                    candidates.append(cand)
                    continue

            path = _route_gap_path(a.point, b.point, probability_map, config.max_gap_px)
            if len(path) < 2:
                cand.reason = "invalid_path"
                candidates.append(cand)
                continue

            path_len = _path_arc_length(path)
            path_ratio = path_len / max(dist, 1e-6)
            mean_prob, p25_prob, mask_support = _evaluate_path_evidence(
                path, probability_map, dilated_mask
            )
            crosses = _crosses_unrelated_skeleton(
                a.point, b.point, path, skeleton, clearance_px=config.crossing_clearance_px
            )

            cand.path = path
            cand.path_ratio = path_ratio
            cand.path_mean_prob = mean_prob
            cand.path_p25_prob = p25_prob
            cand.mask_support = mask_support
            cand.crosses_structure = crosses
            cand.score = _score_candidate(
                dist, config.max_gap_px, angle_a, angle_b, mean_prob, mask_support, cand.kind
            )

            if path_ratio > config.max_path_ratio:
                cand.reason = "path_too_curved"
            elif crosses:
                cand.reason = "crosses_unrelated_structure"
            else:
                # Allow very short, strongly aligned gaps between high-confidence
                # endpoints (e.g., narrow tree/shadow occlusion) if mean prob is
                # positive, while still rejecting completely unsupported voids.
                short_aligned_ok = (
                    dist <= config.short_occlusion_max_gap_px
                    and ep_conf >= config.short_occlusion_min_endpoint_prob
                    and angle_a <= config.short_occlusion_max_angle_deg
                    and angle_b <= config.short_occlusion_max_angle_deg
                    and mismatch <= config.short_occlusion_max_angle_deg * 1.25
                    and mean_prob >= config.min_gap_mean_prob * 0.65
                )
                prob_ok = (
                    mean_prob >= config.min_gap_mean_prob
                    and p25_prob >= config.min_gap_p25_prob
                    and (mask_support >= config.min_mask_support_ratio or mean_prob >= config.min_gap_mean_prob + 0.08)
                )
                if not (prob_ok or short_aligned_ok):
                    cand.reason = "insufficient_probability_evidence"
                else:
                    cand.reason = "candidate_valid"
            candidates.append(cand)

    return candidates


def _find_t_junction_candidates(
    endpoints: list[EndpointInfo],
    labels: np.ndarray,
    skeleton: np.ndarray,
    probability_map: np.ndarray,
    dilated_mask: np.ndarray,
    junction_pixels: set[tuple[int, int]],
    config: ConnectivityRefinementConfig,
) -> list[GapCandidate]:
    """Identify high-confidence endpoint-to-segment (T-junction) gaps."""
    if not config.enable_t_junction_snapping:
        return []

    h, w = skeleton.shape
    max_r = int(math.ceil(config.t_junction_max_gap_px))
    candidates: list[GapCandidate] = []
    j_arr = (
        np.array(sorted(junction_pixels), dtype=np.float32)
        if junction_pixels
        else np.zeros((0, 2), dtype=np.float32)
    )

    for ep in endpoints:
        if ep.local_confidence < config.min_endpoint_prob:
            continue
        ey, ex = ep.point
        y0, y1 = max(0, ey - max_r), min(h, ey + max_r + 1)
        x0, x1 = max(0, ex - max_r), min(w, ex + max_r + 1)
        local_labels = labels[y0:y1, x0:x1]
        ys, xs = np.where((local_labels > 0) & (local_labels != ep.component_id))
        if ys.size == 0:
            continue

        best_target: Optional[tuple[float, tuple[int, int], float, float]] = None
        for ly, lx in zip(ys.tolist(), xs.tolist()):
            ty, tx = y0 + ly, x0 + lx
            dist = math.hypot(ty - ey, tx - ex)
            if dist < config.min_gap_px or dist > config.t_junction_max_gap_px:
                continue
            # Only snap to clean interior segment pixels (degree == 2).
            if len(_skeleton_neighbors(ty, tx, skeleton)) != 2:
                continue
            gap_vec = _normalize(float(ty - ey), float(tx - ex))
            if gap_vec is None:
                continue
            angle_a = _angle_deg(ep.direction, gap_vec)
            if angle_a > config.t_junction_max_approach_deg:
                continue
            # Avoid creating tight grazing slivers or >4-way junction knots.
            tangent = _local_tangent_at_interior((ty, tx), skeleton)
            if tangent is None:
                continue
            raw_inc = _angle_deg(gap_vec, tangent)
            incident_deg = min(raw_inc, 180.0 - raw_inc)
            if incident_deg < config.t_junction_min_incident_deg:
                continue
            if j_arr.size > 0:
                min_j_dist = float(
                    np.min(np.hypot(j_arr[:, 0] - ty, j_arr[:, 1] - tx))
                )
                if min_j_dist < config.t_junction_min_junction_clearance_px:
                    continue

            if best_target is None or dist < best_target[0]:
                best_target = (dist, (ty, tx), angle_a, incident_deg)

        if best_target is None:
            continue

        dist, target, angle_a, incident_deg = best_target
        path = _route_gap_path(ep.point, target, probability_map, config.t_junction_max_gap_px)
        path_len = _path_arc_length(path)
        path_ratio = path_len / max(dist, 1e-6)
        mean_prob, p25_prob, mask_support = _evaluate_path_evidence(
            path, probability_map, dilated_mask
        )
        crosses = _crosses_unrelated_skeleton(
            ep.point, target, path, skeleton, clearance_px=config.crossing_clearance_px
        )
        score = _score_candidate(
            dist,
            config.t_junction_max_gap_px,
            angle_a,
            max(0.0, 90.0 - incident_deg),
            mean_prob,
            mask_support,
            "endpoint_to_segment",
        )
        cand = GapCandidate(
            start=ep.point,
            end=target,
            kind="endpoint_to_segment",
            distance_px=dist,
            angle_a_deg=angle_a,
            angle_b_deg=90.0 - incident_deg,
            direction_mismatch_deg=abs(90.0 - incident_deg),
            endpoint_confidence=ep.local_confidence,
            path_mean_prob=mean_prob,
            path_p25_prob=p25_prob,
            mask_support=mask_support,
            path_ratio=path_ratio,
            crosses_structure=crosses,
            same_component=False,
            score=score,
            path=path,
        )
        min_prob = config.min_gap_mean_prob + config.t_junction_prob_margin
        if path_ratio > config.max_path_ratio:
            cand.reason = "path_too_curved"
        elif crosses:
            cand.reason = "crosses_unrelated_structure"
        elif mean_prob < min_prob or p25_prob < config.min_gap_p25_prob:
            cand.reason = "insufficient_probability_evidence"
        else:
            cand.reason = "candidate_valid"
        candidates.append(cand)

    return candidates


def select_connections(
    candidates: list[GapCandidate],
    labels: np.ndarray,
    skeleton: np.ndarray,
    config: ConnectivityRefinementConfig,
) -> tuple[list[GapCandidate], list[GapCandidate]]:
    """Greedily accept non-conflicting valid candidates highest-score first."""
    valid = [c for c in candidates if c.reason == "candidate_valid"]
    rejected = [c for c in candidates if c.reason != "candidate_valid"]
    valid.sort(key=lambda c: c.score, reverse=True)

    # First pass: endpoint-to-endpoint continuations; second pass: T-junctions.
    ordered = [c for c in valid if c.kind == "endpoint_to_endpoint"] + [
        c for c in valid if c.kind == "endpoint_to_segment"
    ]

    used_endpoints: set[tuple[int, int]] = set()
    used_targets: list[tuple[int, int]] = []
    accepted: list[GapCandidate] = []

    # Union-Find on initial connected component IDs to prevent creating
    # redundant multi-bridge shortcuts between the same two components.
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for cand in ordered:
        if cand.start in used_endpoints:
            cand.reason = "duplicate_endpoint_match"
            rejected.append(cand)
            continue
        if cand.kind == "endpoint_to_endpoint" and cand.end in used_endpoints:
            cand.reason = "duplicate_endpoint_match"
            rejected.append(cand)
            continue
        if cand.kind == "endpoint_to_segment":
            # Prevent clustering multiple T-snaps onto the exact same pixel area.
            if any(math.hypot(cand.end[0] - t[0], cand.end[1] - t[1]) < 6.0 for t in used_targets):
                cand.reason = "implausible_junction"
                rejected.append(cand)
                continue
            target_deg = len(_skeleton_neighbors(cand.end[0], cand.end[1], skeleton))
            if target_deg + 1 > config.max_junction_degree:
                cand.reason = "implausible_junction"
                rejected.append(cand)
                continue

        comp_a = int(labels[cand.start[0], cand.start[1]])
        comp_b = int(labels[cand.end[0], cand.end[1]])
        if not cand.same_component and comp_a > 0 and comp_b > 0:
            if find(comp_a) == find(comp_b):
                # Components were already merged earlier in this refinement pass.
                cand.reason = "duplicate_component_bridge"
                rejected.append(cand)
                continue

        cand.accepted = True
        cand.reason = "accepted"
        accepted.append(cand)
        used_endpoints.add(cand.start)
        if cand.kind == "endpoint_to_endpoint":
            used_endpoints.add(cand.end)
        else:
            used_targets.append(cand.end)
        if comp_a > 0 and comp_b > 0:
            union(comp_a, comp_b)

    return accepted, rejected


# ---------------------------------------------------------------------------
# Step 4 — Trace refined RoadGeometry without altering original geometry
# ---------------------------------------------------------------------------

def _build_refined_geometry(
    refined_skeleton: np.ndarray,
    bridge_mask: np.ndarray,
    repaired_mask: np.ndarray,
    base_geometry: RoadGeometry,
    rgb_image: Optional[np.ndarray],
    config: ConnectivityRefinementConfig,
) -> RoadGeometry:
    """Trace a clean, duplicate-free RoadGeometry from *refined_skeleton*."""
    skel = (refined_skeleton > 0).astype(np.uint8)
    junctions, endpoints = _classify_pixels(skel)
    junction_clusters, junction_cluster_by_pixel = _cluster_pixel_set(junctions)
    junction_representatives = _junction_representatives(junction_clusters)
    special = junctions | endpoints

    # Use a local copy combining repaired mask and refined skeleton solely for
    # distance-transform width estimation. Original masks remain untouched.
    width_mask = np.maximum((repaired_mask > 0).astype(np.uint8), skel)
    dist_transform = _build_distance_transform(width_mask)

    segments: list[RoadSegment] = []
    visited_edges: set[frozenset] = set()
    seg_id = 0
    h_skel, w_skel = skel.shape

    for origin in sorted(special):
        oy, ox = origin
        for dy, dx in _N8:
            ny, nx = oy + dy, ox + dx
            if not (0 <= ny < h_skel and 0 <= nx < w_skel):
                continue
            if skel[ny, nx] == 0:
                continue
            if _same_junction_cluster(origin, (ny, nx), junction_cluster_by_pixel):
                continue
            edge_key = frozenset({origin, (ny, nx)})
            if edge_key in visited_edges:
                continue
            visited_edges.add(edge_key)

            path = _trace_segment(origin, (ny, nx), skel, special)
            for k in range(len(path) - 1):
                visited_edges.add(frozenset({path[k], path[k + 1]}))

            if len(path) < 2:
                continue
            if _same_junction_cluster(path[0], path[-1], junction_cluster_by_pixel):
                continue

            arc = _arc_length(path)
            start_node = (
                ("junction", junction_cluster_by_pixel[path[0]])
                if path[0] in junction_cluster_by_pixel
                else ("endpoint", path[0])
                if path[0] in endpoints
                else None
            )
            end_node = (
                ("junction", junction_cluster_by_pixel[path[-1]])
                if path[-1] in junction_cluster_by_pixel
                else ("endpoint", path[-1])
                if path[-1] in endpoints
                else None
            )
            connects_distinct = (
                start_node is not None and end_node is not None and start_node != end_node
            )
            # Preserve all segments connecting distinct nodes (including short
            # genuine branches and accepted bridges).
            if arc < config.min_segment_length_px and not connects_distinct:
                continue

            has_bridge = any(bridge_mask[y, x] > 0 for y, x in path)
            mean_color = (
                _sample_mean_color(path, rgb_image)
                if rgb_image is not None
                else (0.0, 0.0, 0.0)
            )
            segments.append(
                RoadSegment(
                    segment_id=seg_id,
                    pixel_path=path,
                    length_pixels=arc,
                    direction_deg=_dominant_direction(path),
                    curvature=_mean_curvature(path),
                    width_pixels=_estimate_width(
                        path, dist_transform, config.width_sample_stride
                    ),
                    bbox=_segment_bbox(path),
                    mean_color=mean_color,
                    is_bridge=has_bridge,
                )
            )
            seg_id += 1

    # Preserve base metadata and attach non-breaking copy of clean_mask /
    # probability_bridge_mask for downstream readers.
    metadata = dict(base_geometry.metadata or {})
    n_labels, _ = cv2.connectedComponents(skel, connectivity=8)
    metadata["pruned_skeleton_pixels"] = int(np.count_nonzero(skel))
    metadata["skeleton_connected_components"] = max(0, int(n_labels) - 1)
    metadata["segment_count"] = len(segments)
    metadata["junction_pixel_count"] = len(junctions)
    metadata["junction_count"] = len(junction_clusters)
    metadata["endpoint_count"] = len(endpoints)
    metadata["total_length_pixels"] = round(sum(s.length_pixels for s in segments), 2)

    clean_mask_copy = (
        base_geometry.clean_mask.copy() if base_geometry.clean_mask is not None else None
    )
    prob_bridge_copy = (
        base_geometry.probability_bridge_mask.copy()
        if base_geometry.probability_bridge_mask is not None
        else None
    )

    return RoadGeometry(
        segments=segments,
        junctions=junction_representatives,
        endpoints=sorted(endpoints),
        metadata=metadata,
        skeleton=skel,
        clean_mask=clean_mask_copy,
        probability_bridge_mask=prob_bridge_copy,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def refine_connectivity(
    repaired_mask: np.ndarray,
    geometry: RoadGeometry,
    probability_map: Optional[np.ndarray] = None,
    rgb_image: Optional[np.ndarray] = None,
    config: Optional[ConnectivityRefinementConfig] = None,
) -> RefinementResult:
    """Run optional, read-only connectivity refinement on existing predictions.

    Parameters
    ----------
    repaired_mask : np.ndarray
        Output of repair_road_mask() (treated strictly read-only).
    geometry : RoadGeometry
        Output of extract_geometry() (treated strictly read-only).
    probability_map : np.ndarray | None
        Continuous U-Net probability map (float32, [0, 1]). When None, falls
        back to repaired_mask as float32 binary evidence.
    rgb_image : np.ndarray | None
        Optional original RGB image for segment color sampling.
    config : ConnectivityRefinementConfig | None
        Optional parameter overrides.

    Returns
    -------
    RefinementResult
        Contains the copied refined RoadGeometry, separate refined skeleton and
        bridge masks, and full audit diagnostics.
    """
    cfg = config or ConnectivityRefinementConfig.from_profile()

    if geometry.skeleton is None or repaired_mask is None:
        raise ValueError("Both geometry.skeleton and repaired_mask are required for refinement")

    original_skeleton = (geometry.skeleton > 0).astype(np.uint8).copy()
    mask_u8 = (repaired_mask > 0).astype(np.uint8)
    prob = (
        np.asarray(probability_map, dtype=np.float32)
        if probability_map is not None
        else mask_u8.astype(np.float32)
    )
    if prob.shape != original_skeleton.shape:
        raise ValueError(
            f"probability_map shape {prob.shape} does not match skeleton shape {original_skeleton.shape}"
        )

    metrics_before = _skeleton_metrics(original_skeleton)
    metrics_before["segments"] = int(geometry.segment_count())
    metrics_before["total_length_pixels"] = round(float(geometry.total_length()), 2)

    # 1. Recover genuine short branches dropped during pruning.
    recovered_branch_mask, recovered_branches = recover_short_branches(
        original_skeleton, mask_u8, prob, cfg
    )
    working_skeleton = np.maximum(original_skeleton, recovered_branch_mask)

    # 2. Detect endpoints on working skeleton.
    endpoints, labels = detect_endpoints(working_skeleton, prob, mask_u8, cfg)

    # 3. Identify, evaluate, and greedily select missing connections.
    dilated_mask = cv2.dilate(
        mask_u8,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    junction_pixels, _ = _classify_pixels(working_skeleton)
    ep_candidates = _find_endpoint_to_endpoint_candidates(
        endpoints, working_skeleton, prob, dilated_mask, cfg
    )
    t_candidates = _find_t_junction_candidates(
        endpoints, labels, working_skeleton, prob, dilated_mask, junction_pixels, cfg
    )
    accepted, rejected = select_connections(
        ep_candidates + t_candidates, labels, working_skeleton, cfg
    )

    # 4. Paint accepted bridges onto a separate mask and skeleton copy.
    bridge_mask = np.zeros_like(original_skeleton, dtype=np.uint8)
    for cand in accepted:
        for y, x in cand.path:
            if 0 <= y < bridge_mask.shape[0] and 0 <= x < bridge_mask.shape[1]:
                if working_skeleton[y, x] == 0:
                    bridge_mask[y, x] = 1
    refined_skeleton = np.maximum(working_skeleton, bridge_mask)

    # 5. Build a refined RoadGeometry copy if anything changed; otherwise copy
    #    the original metadata/structure cleanly without touching input arrays.
    if accepted or recovered_branches:
        existing_bridge_mask = (
            (geometry.probability_bridge_mask > 0).astype(np.uint8)
            if geometry.probability_bridge_mask is not None
            else np.zeros_like(bridge_mask)
        )
        combined_bridge_mask = np.maximum(existing_bridge_mask, bridge_mask)
        refined_geometry = _build_refined_geometry(
            refined_skeleton=refined_skeleton,
            bridge_mask=combined_bridge_mask,
            repaired_mask=mask_u8,
            base_geometry=geometry,
            rgb_image=rgb_image,
            config=cfg,
        )
    else:
        refined_geometry = RoadGeometry(
            segments=list(geometry.segments),
            junctions=list(geometry.junctions),
            endpoints=list(geometry.endpoints),
            metadata=dict(geometry.metadata or {}),
            skeleton=original_skeleton.copy(),
            clean_mask=geometry.clean_mask.copy() if geometry.clean_mask is not None else None,
            probability_bridge_mask=(
                geometry.probability_bridge_mask.copy()
                if geometry.probability_bridge_mask is not None
                else None
            ),
        )

    metrics_after = _skeleton_metrics(refined_skeleton)
    metrics_after["segments"] = int(refined_geometry.segment_count())
    metrics_after["total_length_pixels"] = round(float(refined_geometry.total_length()), 2)

    logger.info(
        "Connectivity refinement complete [profile=%s]: %d bridge(s) accepted, %d rejected, "
        "%d short branch(es) recovered (components %d -> %d, endpoints %d -> %d)",
        cfg.profile,
        len(accepted),
        len(rejected),
        len(recovered_branches),
        metrics_before["connected_components"],
        metrics_after["connected_components"],
        metrics_before["endpoints"],
        metrics_after["endpoints"],
    )

    return RefinementResult(
        refined_geometry=refined_geometry,
        original_skeleton=original_skeleton,
        refined_skeleton=refined_skeleton,
        bridge_mask=bridge_mask,
        recovered_branch_mask=recovered_branch_mask,
        endpoints=endpoints,
        accepted_connections=accepted,
        rejected_connections=rejected,
        recovered_branches=recovered_branches,
        metrics_before=metrics_before,
        metrics_after=metrics_after,
        config=cfg,
    )


def save_refinement_artifacts(
    result: RefinementResult,
    rgb_image: Optional[np.ndarray],
    output_dir: str | Path,
) -> list[str]:
    """Save refined skeleton, visual overlay, and audit JSON separately.

    Never overwrites raw_mask.png, repaired_mask.png, raw_skeleton.png,
    geometry_skeleton.png, or geometry_summary.json.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    skel_path = out / "refined_skeleton.png"
    cv2.imwrite(str(skel_path), (result.refined_skeleton > 0).astype(np.uint8) * 255)
    saved.append(str(skel_path))

    summary_path = out / "connectivity_refinement_summary.json"
    summary_path.write_text(json.dumps(result.to_summary(), indent=2), encoding="utf-8")
    saved.append(str(summary_path))

    if rgb_image is not None:
        overlay = (rgb_image.astype(np.float32) * 0.65).astype(np.uint8)
        # Original skeleton in cyan (RGB)
        orig_dilated = cv2.dilate(
            (result.original_skeleton > 0).astype(np.uint8),
            np.ones((2, 2), dtype=np.uint8),
        )
        overlay[orig_dilated > 0] = (0, 220, 255)
        # Recovered short branches in lime green
        rec_dilated = cv2.dilate(
            (result.recovered_branch_mask > 0).astype(np.uint8),
            np.ones((3, 3), dtype=np.uint8),
        )
        overlay[rec_dilated > 0] = (80, 255, 100)
        # Newly accepted bridge paths in bright magenta
        br_dilated = cv2.dilate(
            (result.bridge_mask > 0).astype(np.uint8),
            np.ones((3, 3), dtype=np.uint8),
        )
        overlay[br_dilated > 0] = (255, 40, 220)

        bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        for y, x in result.refined_geometry.endpoints:
            cv2.circle(bgr, (int(x), int(y)), radius=3, color=(0, 0, 255), thickness=-1)
        for y, x in result.refined_geometry.junctions:
            cv2.circle(bgr, (int(x), int(y)), radius=4, color=(255, 120, 0), thickness=1)

        overlay_path = out / "refined_connectivity_overlay.png"
        cv2.imwrite(str(overlay_path), bgr)
        saved.append(str(overlay_path))

    return saved
