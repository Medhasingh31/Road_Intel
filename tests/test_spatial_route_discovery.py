"""
tests/test_spatial_route_discovery.py
======================================
Comprehensive unit tests for Spatial Route Discovery:
- Verifies that existing roads with small deviations/shifts/widths are NOT reported as new routes.
- Verifies that genuinely novel unmapped road corridors ARE reported.
- Verifies that tiny fragments, dead-end tails, and noise specks are filtered out.
- Verifies that connected candidate fragments are merged.
"""

import cv2
import numpy as np
from road_extractor.spatial_route_discovery import (
    discover_unmapped_routes_spatial,
    compute_reference_distance_field,
    rasterize_road_paths,
    merge_nearby_candidate_paths
)


def test_existing_road_with_small_deviation_not_reported_as_new():
    """Rule 1, 3, 4: Small shifts, curvature, and width variations must not become new routes."""
    h, w = 1024, 1024
    ref_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(ref_mask, (100, 500), (900, 500), 255, 3)

    # AI extracted road has a 6-pixel parallel displacement and width variation
    ai_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(ai_mask, (100, 506), (900, 506), 255, 6)

    routes, geojson, unmapped = discover_unmapped_routes_spatial(
        extracted_mask=ai_mask,
        reference_mask=ref_mask,
        spatial_tolerance_pixels=20.0,
        min_route_length_meters=40.0,
        res_m_px=0.15
    )

    assert len(routes) == 0, f"Expected 0 unmapped routes for shifted road, got {len(routes)}"
    assert len(geojson["features"]) == 0


def test_genuinely_new_road_is_detected():
    """Rule 7: Meaningful spatially novel road segments must be detected."""
    h, w = 1024, 1024
    ref_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(ref_mask, (100, 500), (900, 500), 255, 3)

    # AI mask contains both the baseline road and a new 500px perpendicular highway (~75 meters)
    ai_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(ai_mask, (100, 500), (900, 500), 255, 3)
    cv2.line(ai_mask, (500, 500), (500, 1000), 255, 3)

    routes, geojson, unmapped = discover_unmapped_routes_spatial(
        extracted_mask=ai_mask,
        reference_mask=ref_mask,
        spatial_tolerance_pixels=20.0,
        min_route_length_meters=40.0,
        res_m_px=0.15
    )

    assert len(routes) == 1, f"Expected exactly 1 new route, got {len(routes)}"
    assert routes[0]["length_meters"] >= 50.0
    assert routes[0]["status"] == "Potential New Route"
    assert len(geojson["features"]) == 1


def test_tiny_fragments_and_noise_discarded():
    """Rule 2, 5: Small gaps/noise and tiny overshoot tails must be discarded."""
    h, w = 1024, 1024
    ref_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(ref_mask, (100, 500), (900, 500), 255, 3)

    ai_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.line(ai_mask, (100, 500), (925, 500), 255, 3) # 25px tail = 3.75m
    ai_mask[200:208, 200:208] = 255 # isolated speck
    ai_mask[800:810, 800:810] = 255 # isolated speck

    routes, geojson, unmapped = discover_unmapped_routes_spatial(
        extracted_mask=ai_mask,
        reference_mask=ref_mask,
        spatial_tolerance_pixels=20.0,
        min_route_length_meters=40.0,
        res_m_px=0.15
    )

    assert len(routes) == 0, f"Expected 0 false positive routes, got {len(routes)}"


def test_merge_connected_candidate_segments():
    """Rule 6: Nearby/connected candidate fragments must be merged."""
    frag1 = [(100.0, 100.0), (200.0, 100.0)]
    frag2 = [(205.0, 100.0), (350.0, 100.0)]

    merged = merge_nearby_candidate_paths([frag1, frag2], max_gap=10.0)
    assert len(merged) == 1
    assert merged[0][0] == (100.0, 100.0)
    assert merged[0][-1] == (350.0, 100.0)
