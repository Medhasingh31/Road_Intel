"""
road_extractor/spatial_route_discovery.py
=========================================
Robust, mathematically rigorous Spatial Route Discovery & Comparison Engine.

Performs spatial subtraction of AI-extracted road networks against reference road networks
to detect ONLY genuine unmapped/new road candidates while eliminating false positives from:
1. Small positional/registration shifts (within configurable spatial tolerance buffer).
2. Slight road width, skeleton, and curvature differences.
3. Intersection overshoot tails and small dead-end spurs.
4. Isolated tiny noise fragments and speckles.
5. Parallel borderline edge wiggles.

Pipeline:
AI Extracted Mask / Skeleton
  -> Euclidean Distance Transform of Reference Network
  -> Spatial Subtraction (Buffer Masking)
  -> Noise & Speckle Morphological Pruning
  -> Directional Segment Bridging & Skeletonization
  -> Topological Graph Tracing & Segment Merging
  -> Minimum Route Length & Parallel Corridor Filtering
  -> Georeferenced / Pixel Coordinate Alignment & GeoJSON Generation
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from skimage.morphology import skeletonize, remove_small_objects


def parse_geojson_features_to_pixel_paths(
    geojson_data: Dict[str, Any],
    image_shape: Tuple[int, int] = (1024, 1024),
    transform_list: Optional[List[float]] = None
) -> List[List[Tuple[float, float]]]:
    """
    Parses LineString / MultiLineString features from a GeoJSON object into pixel coordinate paths.
    Handles both direct pixel-space GeoJSON and georeferenced (lon, lat) GeoJSON.
    """
    if not geojson_data or "features" not in geojson_data:
        return []

    h, w = image_shape[:2]
    paths: List[List[Tuple[float, float]]] = []

    # Invert affine transform if georeferenced transform is available
    inv_transform = None
    if transform_list and len(transform_list) >= 6:
        a, b, c, d, e, f = transform_list[:6]
        det = a * e - b * d
        if abs(det) > 1e-12:
            inv_transform = (
                e / det, -b / det, (b * f - c * e) / det,
                -d / det, a / det, (c * d - a * f) / det
            )

    for feature in geojson_data.get("features", []):
        geom = feature.get("geometry", {})
        if not geom:
            continue
        g_type = geom.get("type", "")
        coords = geom.get("coordinates", [])

        if g_type == "LineString":
            line_paths = [coords]
        elif g_type == "MultiLineString":
            line_paths = coords
        else:
            continue

        for l_coords in line_paths:
            if not l_coords or len(l_coords) < 2:
                continue

            pixel_line: List[Tuple[float, float]] = []
            for pt in l_coords:
                if len(pt) < 2:
                    continue
                px_x, px_y = float(pt[0]), float(pt[1])

                # If coordinates appear to be geographic (e.g. lon/lat in degrees)
                # and an affine transform is available, convert to pixel space
                if inv_transform and (-180.0 <= px_x <= 180.0 and -90.0 <= px_y <= 90.0):
                    ia, ib, ic, id_v, ie, if_v = inv_transform
                    raw_x = ia * px_x + ib * px_y + ic
                    raw_y = id_v * px_x + ie * px_y + if_v
                    px_x, px_y = raw_x, raw_y

                pixel_line.append((px_x, px_y))

            if len(pixel_line) >= 2:
                paths.append(pixel_line)

    return paths


def rasterize_road_paths(
    paths: List[List[Tuple[float, float]]],
    shape: Tuple[int, int] = (1024, 1024),
    thickness: int = 2
) -> np.ndarray:
    """
    Renders vector road paths onto an exact binary raster grid.
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if not paths:
        return mask

    for path in paths:
        pts = np.array([[int(round(p[0])), int(round(p[1]))] for p in path], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(mask, [pts], isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_8)

    return mask


def compute_reference_distance_field(
    ref_mask: np.ndarray
) -> np.ndarray:
    """
    Computes exact 2D Euclidean Distance Transform from every pixel to the nearest reference road pixel.
    """
    ref_u8 = ((ref_mask > 0) * 255).astype(np.uint8)
    if np.all(ref_u8 == 0):
        return np.full(ref_mask.shape, 99999.0, dtype=np.float32)

    inverted = cv2.bitwise_not(ref_u8)
    dist = cv2.distanceTransform(inverted, cv2.DIST_L2, 5)
    return dist.astype(np.float32)


def simplify_pixel_path(
    path: List[Tuple[float, float]],
    epsilon: float = 1.5
) -> List[Tuple[float, float]]:
    """
    Applies the Douglas-Peucker algorithm to simplify a polyline while retaining exact geometry.
    """
    if len(path) <= 2:
        return path

    pts = np.array([[p[0], p[1]] for p in path], dtype=np.float32).reshape((-1, 1, 2))
    simplified = cv2.approxPolyDP(pts, epsilon=epsilon, closed=False)
    return [(float(pt[0][0]), float(pt[0][1])) for pt in simplified]


def get_path_length_pixels(path: List[Tuple[float, float]]) -> float:
    """Computes total Euclidean length of a polyline in pixels."""
    total = 0.0
    for i in range(len(path) - 1):
        total += math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
    return total


def trace_skeleton_segments(
    skeleton_binary: np.ndarray
) -> List[List[Tuple[float, float]]]:
    """
    Traces continuous connected polyline paths from a 1-pixel thin binary skeleton.
    Merges degree-2 paths between junctions and endpoints.
    """
    skel = (skeleton_binary > 0).astype(np.uint8)
    h, w = skel.shape

    # Neighbor counting kernel
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)
    neighbor_count = cv2.filter2D(skel, -1, kernel) * skel

    # Junctions (degree >= 3) and Endpoints (degree 1)
    junctions = (neighbor_count >= 3) & (skel > 0)
    endpoints = (neighbor_count == 1) & (skel > 0)

    visited_edges = set()
    paths: List[List[Tuple[float, float]]] = []

    # 8-connected offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),           (0, 1),
               (1, -1),  (1, 0),  (1, 1)]

    # Start tracing from endpoints first, then remaining junctions/loops
    start_nodes = np.argwhere(endpoints | junctions)
    for sy, sx in start_nodes:
        for dy, dx in offsets:
            ny, nx_val = sy + dy, sx + dx
            if 0 <= ny < h and 0 <= nx_val < w and skel[ny, nx_val] > 0:
                edge_key = (min((sx, sy), (nx_val, ny)), max((sx, sy), (nx_val, ny)))
                if edge_key in visited_edges:
                    continue

                # Trace path until next junction, endpoint, or loop
                current_path = [(float(sx), float(sy)), (float(nx_val), float(ny))]
                visited_edges.add(edge_key)

                prev_x, prev_y = sx, sy
                cur_x, cur_y = nx_val, ny

                while True:
                    if junctions[cur_y, cur_x] or endpoints[cur_y, cur_x]:
                        if len(current_path) > 2:
                            break

                    # Find next unvisited neighbor
                    next_found = False
                    for ndy, ndx in offsets:
                        nny, nnx = cur_y + ndy, cur_x + ndx
                        if 0 <= nny < h and 0 <= nnx < w and skel[nny, nnx] > 0:
                            if (nnx, nny) == (prev_x, prev_y):
                                continue
                            n_edge = (min((cur_x, cur_y), (nnx, nny)), max((cur_x, cur_y), (nnx, nny)))
                            if n_edge not in visited_edges:
                                visited_edges.add(n_edge)
                                current_path.append((float(nnx), float(nny)))
                                prev_x, prev_y = cur_x, cur_y
                                cur_x, cur_y = nnx, nny
                                next_found = True
                                break

                    if not next_found:
                        break

                if len(current_path) >= 2:
                    paths.append(current_path)

    return paths


def merge_nearby_candidate_paths(
    paths: List[List[Tuple[float, float]]],
    max_gap: float = 25.0
) -> List[List[Tuple[float, float]]]:
    """
    Chains and merges candidate segments whose endpoints are within max_gap of each other.
    """
    if len(paths) <= 1:
        return paths

    merged = [list(p) for p in paths]
    changed = True

    while changed:
        changed = False
        i = 0
        while i < len(merged):
            p1 = merged[i]
            p1_start = p1[0]
            p1_end = p1[-1]

            j = i + 1
            while j < len(merged):
                p2 = merged[j]
                p2_start = p2[0]
                p2_end = p2[-1]

                # Case 1: p1_end to p2_start
                if math.hypot(p1_end[0] - p2_start[0], p1_end[1] - p2_start[1]) <= max_gap:
                    merged[i] = p1 + p2[1:]
                    merged.pop(j)
                    changed = True
                    break
                # Case 2: p1_end to p2_end
                elif math.hypot(p1_end[0] - p2_end[0], p1_end[1] - p2_end[1]) <= max_gap:
                    merged[i] = p1 + list(reversed(p2))[:-1]
                    merged.pop(j)
                    changed = True
                    break
                # Case 3: p1_start to p2_end
                elif math.hypot(p1_start[0] - p2_end[0], p1_start[1] - p2_end[1]) <= max_gap:
                    merged[i] = p2 + p1[1:]
                    merged.pop(j)
                    changed = True
                    break
                # Case 4: p1_start to p2_start
                elif math.hypot(p1_start[0] - p2_start[0], p1_start[1] - p2_start[1]) <= max_gap:
                    merged[i] = list(reversed(p2)) + p1[1:]
                    merged.pop(j)
                    changed = True
                    break

                j += 1
            if changed:
                break
            i += 1

    return [list(dict.fromkeys(p)) for p in merged if len(p) >= 2]


def discover_unmapped_routes_spatial(
    extracted_mask: np.ndarray,
    reference_geojson: Optional[Dict[str, Any]] = None,
    reference_mask: Optional[np.ndarray] = None,
    reference_paths: Optional[List[List[Tuple[float, float]]]] = None,
    spatial_tolerance_pixels: float = 22.0,
    min_route_length_meters: float = 40.0,
    res_m_px: float = 0.15,
    transform_list: Optional[List[float]] = None
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], np.ndarray]:
    """
    Main Spatial Subtraction & Unmapped Route Discovery Engine.

    Parameters:
    -----------
    extracted_mask : np.ndarray
        Binary or probability mask from AI road extraction pipeline (e.g. 1024x1024).
    reference_geojson : Optional[Dict]
        GeoJSON FeatureCollection representing the existing baseline road network.
    reference_mask : Optional[np.ndarray]
        Optional pre-rasterized binary mask of the reference network.
    reference_paths : Optional[List]
        Optional pre-parsed list of polyline coordinate paths.
    spatial_tolerance_pixels : float
        Buffer distance (in pixels) around reference network. Roads within this tolerance
        are considered already mapped (eliminates width, small curvature, and slight shift errors).
    min_route_length_meters : float
        Minimum spatial extent in meters for a novel corridor (eliminates spurs and specks).
    res_m_px : float
        Spatial resolution in meters per pixel (default: 0.15 m/px).
    transform_list : Optional[List]
        Affine georeferencing transform if GeoTIFF spatial metadata is present.

    Returns:
    --------
    candidate_routes : List[Dict]
        List of genuine unmapped road candidates with metrics and coordinates.
    candidate_geojson : Dict
        GeoJSON FeatureCollection ready for direct overlay on satellite imagery.
    unmapped_mask : np.ndarray
        Binary mask of subtracted unmapped road pixels.
    """
    h, w = extracted_mask.shape[:2]
    binary_extracted = (extracted_mask > 0).astype(np.uint8)

    # 1. Obtain Reference Mask and Distance Field
    if reference_mask is not None:
        ref_raster = (reference_mask > 0).astype(np.uint8)
    elif reference_geojson is not None:
        ref_paths_parsed = parse_geojson_features_to_pixel_paths(
            reference_geojson,
            image_shape=(h, w),
            transform_list=transform_list
        )
        ref_raster = rasterize_road_paths(ref_paths_parsed, shape=(h, w), thickness=3)
    elif reference_paths is not None:
        ref_raster = rasterize_road_paths(reference_paths, shape=(h, w), thickness=3)
    else:
        # If no reference is provided, there is nothing to subtract against
        ref_raster = np.zeros((h, w), dtype=np.uint8)

    # If reference raster is completely empty, all extracted roads are technically new
    # (subject to minimum length and quality filters)
    dist_field = compute_reference_distance_field(ref_raster)

    # 2. Skeletonize Extracted Mask for Clean Centerlines
    ai_skeleton = skeletonize(binary_extracted > 0).astype(np.uint8)

    # 3. Spatial Subtraction: Keep only skeleton pixels strictly outside the reference buffer
    raw_subtracted = (ai_skeleton > 0) & (dist_field > float(spatial_tolerance_pixels))
    if not np.any(raw_subtracted):
        return [], {"type": "FeatureCollection", "features": []}, np.zeros((h, w), dtype=np.uint8)

    # 4. Remove Tiny Noise Fragments and Specks
    min_pixels_filter = max(10, int(round((min_route_length_meters / res_m_px) * 0.35)))
    try:
        cleaned_subtracted = remove_small_objects(raw_subtracted.astype(bool), max_size=min_pixels_filter - 1)
    except TypeError:
        cleaned_subtracted = remove_small_objects(raw_subtracted.astype(bool), min_size=min_pixels_filter)
    cleaned_subtracted = cleaned_subtracted.astype(np.uint8)
    if not np.any(cleaned_subtracted):
        return [], {"type": "FeatureCollection", "features": []}, np.zeros((h, w), dtype=np.uint8)

    # Directional morphological closing to bridge hairline breaks along the new corridor
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bridged = cv2.morphologyEx(cleaned_subtracted, cv2.MORPH_CLOSE, bridge_kernel)
    final_skeleton = skeletonize(bridged > 0).astype(np.uint8)

    # 5. Topological Graph Tracing & Segment Merging
    traced_paths = trace_skeleton_segments(final_skeleton)
    merged_paths = merge_nearby_candidate_paths(traced_paths, max_gap=25.0)

    # 6. Candidate Filtering & Metric Evaluation
    min_pixels_required = min_route_length_meters / res_m_px
    candidate_routes: List[Dict[str, Any]] = []
    geojson_features: List[Dict[str, Any]] = []

    route_idx = 1
    for path in merged_paths:
        simplified = simplify_pixel_path(path, epsilon=1.5)
        path_len_px = get_path_length_pixels(simplified)
        path_len_m = round(path_len_px * res_m_px, 1)

        # Rule: Must satisfy minimum length threshold in meters
        if path_len_m < min_route_length_meters:
            continue

        # Rule: Measure maximum and mean distance to reference network
        dists = [float(dist_field[min(h - 1, max(0, int(round(p[1])))), min(w - 1, max(0, int(round(p[0]))))]) for p in simplified]
        max_dist = max(dists) if dists else 0.0
        avg_dist = float(np.mean(dists)) if dists else 0.0

        # Rule: Discard borderline parallel wiggles whose maximum distance barely exceeds tolerance
        if ref_raster.sum() > 0 and max_dist < (spatial_tolerance_pixels * 1.25):
            continue

        # Endpoint-to-endpoint direct displacement (verifies it spans meaningful spatial distance)
        p_start, p_end = simplified[0], simplified[-1]
        displacement_px = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
        displacement_m = round(displacement_px * res_m_px, 1)
        if displacement_m < (min_route_length_meters * 0.40) and path_len_m < (min_route_length_meters * 1.5):
            continue

        # Format candidate item
        coords_formatted = [[round(p[0], 1), round(p[1], 1)] for p in simplified]
        route_item = {
            "route_id": route_idx,
            "route_type": "unmapped_candidate",
            "title": f"Unmapped Route Candidate #{route_idx}",
            "badge": "NEW CORRIDOR",
            "description": f"Spatially novel road segment ({path_len_m} m) extending beyond mapped network.",
            "coordinates": coords_formatted,
            "length_meters": path_len_m,
            "length_km": round(path_len_m / 1000.0, 2),
            "avg_separation_meters": round(avg_dist * res_m_px, 1),
            "max_separation_meters": round(max_dist * res_m_px, 1),
            "status": "Potential New Route"
        }
        candidate_routes.append(route_item)

        geojson_features.append({
            "type": "Feature",
            "id": f"unmapped-{route_idx}",
            "properties": {
                "route_id": route_idx,
                "length_meters": path_len_m,
                "length_km": round(path_len_m / 1000.0, 2),
                "avg_separation_meters": round(avg_dist * res_m_px, 1),
                "status": "Potential New Route"
            },
            "geometry": {
                "type": "LineString",
                "coordinates": coords_formatted
            }
        })
        route_idx += 1

    candidate_geojson = {
        "type": "FeatureCollection",
        "features": geojson_features
    }

    return candidate_routes, candidate_geojson, final_skeleton
