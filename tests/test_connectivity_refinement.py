"""Unit tests for the optional road connectivity refinement module."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from unittest import mock

import cv2
import networkx as nx
import numpy as np
import pytest

from road_extractor.config import ExtractionConfig
from road_extractor.connectivity_refinement import (
    ConnectivityRefinementConfig,
    detect_endpoints,
    refine_connectivity,
    save_refinement_artifacts,
)
from road_extractor.geometry import RoadGeometry, RoadSegment, extract_skeleton
from road_extractor.graph import export_geojson, export_graphml
from road_extractor.pipeline import _is_connectivity_refinement_enabled, extract_roads
from road_extractor.topology import build_topology


def _make_geometry_from_skeleton(skel: np.ndarray, mask: np.ndarray) -> RoadGeometry:
    """Create a minimal RoadGeometry wrapper for unit tests."""
    from road_extractor.geometry import (
        _arc_length,
        _build_distance_transform,
        _classify_pixels,
        _cluster_pixel_set,
        _dominant_direction,
        _estimate_width,
        _junction_representatives,
        _mean_curvature,
        _same_junction_cluster,
        _segment_bbox,
        _trace_segment,
        _N8,
    )

    junctions, endpoints = _classify_pixels(skel)
    clusters, c_map = _cluster_pixel_set(junctions)
    j_reps = _junction_representatives(clusters)
    special = junctions | endpoints
    dist = _build_distance_transform(mask)

    segments = []
    visited = set()
    sid = 0
    h, w = skel.shape
    for origin in sorted(special):
        oy, ox = origin
        for dy, dx in _N8:
            ny, nx_ = oy + dy, ox + dx
            if not (0 <= ny < h and 0 <= nx_ < w) or skel[ny, nx_] == 0:
                continue
            if _same_junction_cluster(origin, (ny, nx_), c_map):
                continue
            ek = frozenset({origin, (ny, nx_)})
            if ek in visited:
                continue
            visited.add(ek)
            path = _trace_segment(origin, (ny, nx_), skel, special)
            for k in range(len(path) - 1):
                visited.add(frozenset({path[k], path[k + 1]}))
            if len(path) < 2:
                continue
            segments.append(
                RoadSegment(
                    segment_id=sid,
                    pixel_path=path,
                    length_pixels=_arc_length(path),
                    direction_deg=_dominant_direction(path),
                    curvature=_mean_curvature(path),
                    width_pixels=_estimate_width(path, dist),
                    bbox=_segment_bbox(path),
                )
            )
            sid += 1

    return RoadGeometry(
        segments=segments,
        junctions=j_reps,
        endpoints=sorted(endpoints),
        metadata={"pruned_skeleton_pixels": int(np.count_nonzero(skel))},
        skeleton=skel.copy(),
        clean_mask=mask.copy(),
    )


def _horizontal_gap_scene(gap_prob: float = 0.50, gap_len: int = 20):
    h, w = 128, 160
    mask = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    y = 64
    x1_end = 60
    x2_start = x1_end + gap_len

    # Two horizontal road segments separated by gap_len
    cv2.line(mask, (15, y), (x1_end, y), 1, thickness=5)
    cv2.line(mask, (x2_start, y), (145, y), 1, thickness=5)
    cv2.line(prob, (15, y), (x1_end, y), 0.85, thickness=5)
    cv2.line(prob, (x2_start, y), (145, y), 0.85, thickness=5)

    if gap_prob > 0:
        cv2.line(prob, (x1_end, y), (x2_start, y), gap_prob, thickness=3)

    skel = np.zeros((h, w), dtype=np.uint8)
    cv2.line(skel, (15, y), (x1_end, y), 1, thickness=1)
    cv2.line(skel, (x2_start, y), (145, y), 1, thickness=1)

    geom = _make_geometry_from_skeleton(skel, mask)
    return mask, prob, skel, geom


def test_detect_endpoints_direction_and_confidence():
    mask, prob, skel, _ = _horizontal_gap_scene(gap_prob=0.5, gap_len=20)
    cfg = ConnectivityRefinementConfig()
    endpoints, _ = detect_endpoints(skel, prob, mask, cfg)
    assert len(endpoints) == 4

    left_inner = [e for e in endpoints if e.point == (64, 60)][0]
    right_inner = [e for e in endpoints if e.point == (64, 80)][0]
    assert left_inner.direction[1] > 0.95  # pointing right
    assert right_inner.direction[1] < -0.95  # pointing left
    assert left_inner.local_confidence > 0.6
    assert left_inner.nearest_endpoints[0]["point"] == [64, 80]
    assert abs(left_inner.nearest_endpoints[0]["distance_px"] - 20.0) < 0.01


def test_connects_aligned_probability_supported_gap_and_preserves_inputs():
    mask, prob, skel, geom = _horizontal_gap_scene(gap_prob=0.55, gap_len=20)
    mask_copy = mask.copy()
    prob_copy = prob.copy()
    skel_copy = geom.skeleton.copy()

    result = refine_connectivity(mask, geom, prob)
    assert len(result.accepted_connections) == 1
    assert result.metrics_before["connected_components"] == 2
    assert result.metrics_after["connected_components"] == 1
    assert result.metrics_after["endpoints"] == 2

    # Inputs must remain completely untouched.
    assert np.array_equal(mask, mask_copy)
    assert np.array_equal(prob, prob_copy)
    assert np.array_equal(geom.skeleton, skel_copy)


def test_rejects_unsupported_empty_gap():
    mask, prob, skel, geom = _horizontal_gap_scene(gap_prob=0.0, gap_len=25)
    result = refine_connectivity(mask, geom, prob)
    assert len(result.accepted_connections) == 0
    assert any(
        c.reason == "insufficient_probability_evidence"
        for c in result.rejected_connections
    )
    assert result.metrics_after["connected_components"] == 2


def test_rejects_too_long_gap():
    mask, prob, skel, geom = _horizontal_gap_scene(gap_prob=0.70, gap_len=70)
    result = refine_connectivity(
        mask, geom, prob, config=ConnectivityRefinementConfig(max_gap_px=50.0)
    )
    assert len(result.accepted_connections) == 0
    assert result.metrics_after["connected_components"] == 2


def test_rejects_incompatible_directions():
    h, w = 128, 128
    mask = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)
    skel = np.zeros((h, w), dtype=np.uint8)

    # Two segments pointing away from each other horizontally with a gap.
    cv2.line(mask, (10, 40), (50, 40), 1, thickness=5)
    cv2.line(mask, (55, 65), (100, 65), 1, thickness=5)
    cv2.line(prob, (10, 40), (50, 40), 0.85, thickness=5)
    cv2.line(prob, (55, 65), (100, 65), 0.85, thickness=5)
    cv2.line(prob, (50, 40), (55, 65), 0.70, thickness=3)
    cv2.line(skel, (10, 40), (50, 40), 1, thickness=1)
    cv2.line(skel, (55, 65), (100, 65), 1, thickness=1)

    geom = _make_geometry_from_skeleton(skel, mask)
    cfg = ConnectivityRefinementConfig(enable_t_junction_snapping=False)
    result = refine_connectivity(mask, geom, prob, config=cfg)
    assert len(result.accepted_connections) == 0
    assert any(c.reason == "incompatible_direction" for c in result.rejected_connections)


def test_rejects_bridge_crossing_unrelated_skeleton():
    mask, prob, skel, geom = _horizontal_gap_scene(gap_prob=0.65, gap_len=30)
    # Add an unrelated vertical road directly between the two horizontal tips.
    cv2.line(mask, (75, 20), (75, 110), 1, thickness=3)
    cv2.line(prob, (75, 20), (75, 110), 0.85, thickness=3)
    cv2.line(skel, (75, 20), (75, 110), 1, thickness=1)
    geom = _make_geometry_from_skeleton(skel, mask)

    cfg = ConnectivityRefinementConfig(enable_t_junction_snapping=False)
    result = refine_connectivity(mask, geom, prob, config=cfg)
    assert len(result.accepted_connections) == 0
    assert any(
        c.reason == "crosses_unrelated_structure" for c in result.rejected_connections
    )


def test_t_junction_snapping_connects_side_road_to_main_road():
    h, w = 128, 128
    mask = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)
    skel = np.zeros((h, w), dtype=np.uint8)

    # Main horizontal road.
    cv2.line(mask, (15, 40), (115, 40), 1, thickness=5)
    cv2.line(prob, (15, 40), (115, 40), 0.9, thickness=5)
    cv2.line(skel, (15, 40), (115, 40), 1, thickness=1)

    # Vertical side road stopping 16px short of main road.
    cv2.line(mask, (65, 56), (65, 110), 1, thickness=5)
    cv2.line(prob, (65, 56), (65, 110), 0.9, thickness=5)
    cv2.line(prob, (65, 40), (65, 56), 0.65, thickness=3)
    cv2.line(skel, (65, 56), (65, 110), 1, thickness=1)

    geom = _make_geometry_from_skeleton(skel, mask)
    result = refine_connectivity(mask, geom, prob)
    assert len(result.accepted_connections) == 1
    assert result.accepted_connections[0].kind == "endpoint_to_segment"
    assert result.metrics_after["connected_components"] == 1
    assert result.metrics_after["junctions"] == 1


def test_recovers_supported_short_branch():
    h, w = 128, 128
    mask = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)

    # Main road + a genuine 12px vertical side branch present in repaired_mask.
    cv2.line(mask, (15, 64), (115, 64), 1, thickness=5)
    cv2.line(mask, (64, 64), (64, 76), 1, thickness=5)
    cv2.line(prob, (15, 64), (115, 64), 0.9, thickness=5)
    cv2.line(prob, (64, 64), (64, 76), 0.8, thickness=5)

    # Simulate spur pruning having deleted the branch from geometry.skeleton.
    full_skel = extract_skeleton(mask)
    pruned_skel = full_skel.copy()
    pruned_skel[65:, :] = 0
    geom = _make_geometry_from_skeleton(pruned_skel, mask)

    result = refine_connectivity(mask, geom, prob)
    assert len(result.recovered_branches) >= 1
    assert np.count_nonzero(result.recovered_branch_mask) > 0
    assert result.metrics_after["skeleton_pixels"] > result.metrics_before["skeleton_pixels"]


def test_graph_export_compatibility_no_duplicates_or_self_loops(tmp_path: Path):
    mask, prob, skel, geom = _horizontal_gap_scene(gap_prob=0.60, gap_len=20)
    result = refine_connectivity(mask, geom, prob)
    topo = build_topology(result.refined_geometry, repaired_mask=mask, probability_map=prob)

    g = topo.graph
    assert g is not None
    assert nx.number_of_selfloops(g) == 0
    assert topo.component_count() == 1
    assert len(list(g.edges())) >= 1

    geojson_path = tmp_path / "road_network.geojson"
    graphml_path = tmp_path / "road_network.graphml"
    export_geojson(g, geojson_path, export_edge_scores=True)
    export_graphml(g, graphml_path, export_edge_scores=True)

    fc = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert fc["type"] == "FeatureCollection"
    assert any(f["geometry"]["type"] == "LineString" for f in fc["features"])
    loaded = nx.read_graphml(graphml_path)
    assert loaded.number_of_nodes() == g.number_of_nodes()


def test_save_refinement_artifacts_writes_separate_files(tmp_path: Path):
    mask, prob, skel, geom = _horizontal_gap_scene(gap_prob=0.60, gap_len=20)
    rgb = np.full((mask.shape[0], mask.shape[1], 3), 80, dtype=np.uint8)
    result = refine_connectivity(mask, geom, prob, rgb_image=rgb)
    saved = save_refinement_artifacts(result, rgb, tmp_path)

    names = {Path(p).name for p in saved}
    assert names == {
        "refined_skeleton.png",
        "refined_connectivity_overlay.png",
        "connectivity_refinement_summary.json",
    }
    # Original filenames must not be touched by save_refinement_artifacts.
    for forbidden in (
        "raw_mask.png",
        "repaired_mask.png",
        "raw_skeleton.png",
        "geometry_skeleton.png",
        "geometry_summary.json",
    ):
        assert not (tmp_path / forbidden).exists()


def test_feature_flag_defaults_off_and_env_override(monkeypatch):
    cfg = ExtractionConfig()
    monkeypatch.delenv("ENABLE_CONNECTIVITY_REFINEMENT", raising=False)
    assert _is_connectivity_refinement_enabled(cfg) is False

    monkeypatch.setenv("ENABLE_CONNECTIVITY_REFINEMENT", "1")
    assert _is_connectivity_refinement_enabled(cfg) is True

    monkeypatch.setenv("ENABLE_CONNECTIVITY_REFINEMENT", "0")
    assert _is_connectivity_refinement_enabled(cfg) is False


def test_pipeline_falls_back_and_logs_when_module_missing(tmp_path: Path, monkeypatch, caplog):
    # Create a tiny synthetic RGB image (classical fallback, no TF needed).
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.line(img, (10, 64), (55, 64), (220, 220, 220), thickness=5)
    cv2.line(img, (75, 64), (118, 64), (220, 220, 220), thickness=5)
    img_path = tmp_path / "sat.png"
    cv2.imwrite(str(img_path), img)

    out_base = tmp_path / "base"
    out_fallback = tmp_path / "fallback"

    monkeypatch.setenv("ENABLE_CONNECTIVITY_REFINEMENT", "0")
    res_base = extract_roads(img_path, out_base, weights_path=None)

    monkeypatch.setenv("ENABLE_CONNECTIVITY_REFINEMENT", "1")
    with mock.patch.dict(sys.modules, {"road_extractor.connectivity_refinement": None}):
        with caplog.at_level(logging.WARNING, logger="road_extractor.pipeline"):
            res_fallback = extract_roads(img_path, out_fallback, weights_path=None)

    assert any("falling back to original pipeline" in rec.message for rec in caplog.records)
    assert res_fallback["topology_nodes"] == res_base["topology_nodes"]
    assert res_fallback["topology_edges"] == res_base["topology_edges"]
    assert res_fallback["topology_connected_components"] == res_base["topology_connected_components"]
    assert not (out_fallback / "refined_skeleton.png").exists()


def test_profiles_default_and_env_selection(monkeypatch):
    monkeypatch.delenv("CONNECTIVITY_REFINEMENT_PROFILE", raising=False)
    c = ConnectivityRefinementConfig.from_profile()
    assert c.profile == "conservative"
    assert c.max_gap_px == 55.0

    monkeypatch.setenv("CONNECTIVITY_REFINEMENT_PROFILE", "balanced")
    b = ConnectivityRefinementConfig.from_profile()
    assert b.profile == "balanced"
    assert b.max_gap_px > c.max_gap_px
    assert b.min_gap_mean_prob < c.min_gap_mean_prob

    a = ConnectivityRefinementConfig.from_profile("aggressive")
    assert a.profile == "aggressive"
    assert a.max_gap_px > b.max_gap_px
    assert a.min_gap_mean_prob < b.min_gap_mean_prob

    fallback = ConnectivityRefinementConfig.from_profile("nonexistent_profile")
    assert fallback.profile == "conservative"


def test_balanced_profile_rejects_parallel_offset_roads():
    h, w = 128, 160
    mask = np.zeros((h, w), dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.float32)
    skel = np.zeros((h, w), dtype=np.uint8)

    # Two parallel horizontal road stubs laterally offset by 24px (e.g. dual carriageway / opposite roof edges).
    cv2.line(mask, (15, 44), (65, 44), 1, thickness=5)
    cv2.line(mask, (90, 68), (145, 68), 1, thickness=5)
    cv2.line(prob, (15, 44), (65, 44), 0.85, thickness=5)
    cv2.line(prob, (90, 68), (145, 68), 0.85, thickness=5)
    cv2.line(prob, (65, 44), (90, 68), 0.50, thickness=3)
    cv2.line(skel, (15, 44), (65, 44), 1, thickness=1)
    cv2.line(skel, (90, 68), (145, 68), 1, thickness=1)

    geom = _make_geometry_from_skeleton(skel, mask)
    cfg = ConnectivityRefinementConfig.from_profile("balanced", enable_t_junction_snapping=False)
    result = refine_connectivity(mask, geom, prob, config=cfg)
    assert len(result.accepted_connections) == 0
    assert any(c.reason == "parallel_road_offset" for c in result.rejected_connections)


def test_profiles_monotonic_on_moderate_gap():
    # Gap of 62px with modest probability: rejected by conservative, accepted by balanced & aggressive.
    mask, prob, skel, geom = _horizontal_gap_scene(gap_prob=0.16, gap_len=62)

    res_c = refine_connectivity(mask, geom, prob, config=ConnectivityRefinementConfig.from_profile("conservative"))
    res_b = refine_connectivity(mask, geom, prob, config=ConnectivityRefinementConfig.from_profile("balanced"))
    res_a = refine_connectivity(mask, geom, prob, config=ConnectivityRefinementConfig.from_profile("aggressive"))

    assert len(res_c.accepted_connections) == 0
    assert len(res_b.accepted_connections) == 1
    assert len(res_a.accepted_connections) == 1

