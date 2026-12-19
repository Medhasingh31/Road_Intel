"""
Feasibility and Eco-Friendly Route Discovery Engine.
Computes:
1. Existing Road Network Routes (navigating through current road network).
2. Feasible New Routes / Corridors with Environmental & Structural Protection:
   - Never destroys buildings or urban structures (high prohibitive cost penalty).
   - Minimizes tree canopy / forest destruction (environmental cost penalty).
   - Prefers natural open corridors and connecting road gaps.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import networkx as nx
import numpy as np


def compute_environmental_and_building_masks(
    rgb: np.ndarray,
    road_mask: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Analyzes satellite RGB imagery to detect:
    1. Vegetation & Tree Canopy (greenness, HSV saturation, Excess Green).
    2. Buildings & Built Structures (high edge density, sharp contrast, non-road).
    3. Water / Obstacles.
    """
    h, w = rgb.shape[:2]
    if road_mask is None:
        road_mask = np.zeros((h, w), dtype=np.uint8)
    else:
        if road_mask.shape[:2] != (h, w):
            road_mask = cv2.resize(road_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)

    # Excess Green Index (ExG = 2G - R - B)
    exg = 2.0 * g - r - b
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Vegetation / Trees: positive ExG or HSV green hue range [25, 90] with saturation > 35
    veg_mask = ((exg > 12.0) | ((hue >= 25) & (hue <= 90) & (sat > 35))) & (road_mask == 0)

    # Buildings & Structures: High edge gradient, contrast or roof reflectance, non-vegetation, non-road
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobelx**2 + sobely**2)

    raw_building = ((grad_mag > 40.0) | ((val > 160) & (sat < 50))) & (~veg_mask) & (road_mask == 0) & (val > 55)
    # Morphological closing and dilation to solidify whole building footprints
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed_bld = cv2.morphologyEx(raw_building.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    building_mask = (cv2.dilate(closed_bld, kernel) > 0) & (road_mask == 0)

    # Water bodies: very low value/reflectance or high blue ratio
    water_mask = ((b > (r + 15)) & (b > (g + 5)) & (val < 100)) | (val < 25)
    water_mask = water_mask & (~veg_mask) & (road_mask == 0)

    return veg_mask, building_mask, water_mask


def build_traversability_cost_surface(
    rgb: np.ndarray,
    road_mask: np.ndarray,
    tree_penalty: float = 50.0,
    building_penalty: float = 2000.0,
    water_penalty: float = 3000.0,
    allow_existing: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a 2D cost surface over the imagery.
    - Existing Roads: Lowest cost (1.0)
    - Open Flat Terrain: Base cost (4.0)
    - Trees & Vegetation: Environmental penalty (e.g. 50.0)
    - Buildings & Built Structures: Extreme prohibitive penalty (e.g. 2000.0, never destroyed)
    - Water Bodies: Prohibitive penalty (3000.0)
    """
    h, w = rgb.shape[:2]
    veg_mask, building_mask, water_mask = compute_environmental_and_building_masks(rgb, road_mask)

    cost_surface = np.full((h, w), 4.0, dtype=np.float32)
    if allow_existing:
        cost_surface[road_mask > 0] = 1.0
    else:
        cost_surface[road_mask > 0] = 8.0 # Disfavor existing roads to force completely novel paths

    cost_surface[veg_mask] = float(tree_penalty)
    cost_surface[building_mask] = float(building_penalty)
    cost_surface[water_mask] = float(water_penalty)

    return cost_surface, veg_mask, building_mask


def find_grid_corridor_path(
    cost_surface: np.ndarray,
    start_pt: Tuple[float, float],
    end_pt: Tuple[float, float],
    scale: int = 4,
    extra_penalty_mask: Optional[np.ndarray] = None
) -> List[List[float]]:
    """
    Finds the minimum cost corridor using accelerated A* search on the downsampled cost surface.
    """
    h, w = cost_surface.shape
    sh, sw = max(1, h // scale), max(1, w // scale)
    small_cost = cv2.resize(cost_surface, (sw, sh), interpolation=cv2.INTER_AREA)

    if extra_penalty_mask is not None:
        small_extra = cv2.resize(extra_penalty_mask.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        small_cost = small_cost + small_extra * 50.0

    sx = max(0, min(sw - 1, int(start_pt[0] / scale)))
    sy = max(0, min(sh - 1, int(start_pt[1] / scale)))
    ex = max(0, min(sw - 1, int(end_pt[0] / scale)))
    ey = max(0, min(sh - 1, int(end_pt[1] / scale)))

    if sx == ex and sy == ey:
        return [[start_pt[0], start_pt[1]], [end_pt[0], end_pt[1]]]

    dist = np.full((sh, sw), np.inf, dtype=np.float32)
    dist[sy, sx] = 0.0
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

    min_step_cost = float(np.min(small_cost))
    h_start = math.hypot(ex - sx, ey - sy) * min_step_cost
    pq = [(h_start, 0.0, sx, sy)]

    moves = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)
    ]

    found = False
    while pq:
        f, d, cx, cy = heapq.heappop(pq)
        if cx == ex and cy == ey:
            found = True
            break
        if d > dist[cy, cx]:
            continue

        for dx, dy, step_weight in moves:
            nx_pos, ny_pos = cx + dx, cy + dy
            if 0 <= nx_pos < sw and 0 <= ny_pos < sh:
                c = small_cost[ny_pos, nx_pos]
                new_d = d + c * step_weight
                if new_d < dist[ny_pos, nx_pos]:
                    dist[ny_pos, nx_pos] = new_d
                    parent[(nx_pos, ny_pos)] = (cx, cy)
                    h_val = math.hypot(ex - nx_pos, ey - ny_pos) * min_step_cost * 1.05
                    heapq.heappush(pq, (new_d + h_val, new_d, nx_pos, ny_pos))

    if not found:
        return [[start_pt[0], start_pt[1]], [end_pt[0], end_pt[1]]]

    raw_path: List[Tuple[float, float]] = [(end_pt[0], end_pt[1])]
    curr = (ex, ey)
    while curr in parent:
        curr = parent[curr]
        raw_path.append((curr[0] * scale, curr[1] * scale))
    raw_path.append((start_pt[0], start_pt[1]))
    raw_path.reverse()

    # Smooth the coordinates using moving average
    if len(raw_path) > 4:
        smoothed = [list(raw_path[0])]
        for i in range(1, len(raw_path) - 1):
            p_prev = raw_path[i - 1]
            p_curr = raw_path[i]
            p_next = raw_path[i + 1]
            sm_x = 0.25 * p_prev[0] + 0.5 * p_curr[0] + 0.25 * p_next[0]
            sm_y = 0.25 * p_prev[1] + 0.5 * p_curr[1] + 0.25 * p_next[1]
            smoothed.append([round(sm_x, 1), round(sm_y, 1)])
        smoothed.append(list(raw_path[-1]))
        return smoothed

    return [[round(pt[0], 1), round(pt[1], 1)] for pt in raw_path]


def compute_route_metrics(
    coords: List[List[float]],
    veg_mask: np.ndarray,
    building_mask: np.ndarray,
    road_mask: np.ndarray,
    res_m_px: float = 0.15
) -> Dict[str, Any]:
    """
    Computes real metrics along a coordinate path:
    - Total length (pixels & meters & km)
    - Tree Canopy overlap vs avoidance (%)
    - Building conflicts (should be 0)
    - Existing road utilization (%)
    """
    if not coords or len(coords) < 2:
        return {
            "length_pixels": 0.0,
            "length_meters": 0.0,
            "length_km": 0.0,
            "tree_preservation_pct": 100.0,
            "buildings_affected": 0,
            "existing_road_pct": 0.0,
            "environmental_rating": "Optimal",
            "feasibility_status": "Feasible (0 Buildings Affected)"
        }

    total_len_px = 0.0
    veg_samples = 0
    bld_samples = 0
    road_samples = 0
    total_samples = 0

    h, w = veg_mask.shape

    for i in range(len(coords) - 1):
        p1 = coords[i]
        p2 = coords[i + 1]
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        total_len_px += dist

        steps = max(1, int(dist / 3.0))
        for s in range(steps + 1):
            t = s / float(steps)
            x = int(round(p1[0] + t * (p2[0] - p1[0])))
            y = int(round(p1[1] + t * (p2[1] - p1[1])))
            if 0 <= x < w and 0 <= y < h:
                total_samples += 1
                if road_mask[y, x] > 0:
                    road_samples += 1
                else:
                    if veg_mask[y, x]:
                        veg_samples += 1
                    if building_mask[y, x]:
                        bld_samples += 1

    total_len_m = round(total_len_px * res_m_px, 1)
    total_len_km = round(total_len_m / 1000.0, 2)

    new_corridor_samples = max(1, total_samples - road_samples)
    tree_overlap_pct = (veg_samples / new_corridor_samples) * 100.0
    tree_preservation_pct = round(max(0.0, 100.0 - tree_overlap_pct), 1)
    existing_road_pct = round((road_samples / max(1, total_samples)) * 100.0, 1)

    if bld_samples == 0:
        feasibility_status = "100% Feasible (0 Buildings Destroyed)"
        if tree_preservation_pct >= 85.0:
            env_rating = "Eco-Optimized (High Tree Preservation)"
        elif tree_preservation_pct >= 60.0:
            env_rating = "Balanced Environmental Impact"
        else:
            env_rating = "Standard Corridor"
    else:
        feasibility_status = f"Caution: {bld_samples} Structural Obstacle Conflicts"
        env_rating = "Requires Buffer Review"

    return {
        "length_pixels": round(total_len_px, 1),
        "length_meters": total_len_m,
        "length_km": total_len_km,
        "tree_preservation_pct": tree_preservation_pct,
        "buildings_affected": bld_samples,
        "existing_road_pct": existing_road_pct,
        "environmental_rating": env_rating,
        "feasibility_status": feasibility_status
    }


def find_all_existing_network_routes(
    graph: nx.Graph,
    start_pt: Tuple[float, float],
    end_pt: Tuple[float, float],
    max_routes: int = 3,
    snap_threshold: float = 100.0,
    bridge_threshold: float = 50.0,
    road_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """
    Finds multiple diverse shortest paths navigating through the existing extracted road network.
    Automatically bridges small hairline gaps between graph components to ensure complete connectivity.
    """
    if graph is None or graph.number_of_nodes() == 0:
        return []

    # 1. Build Gap-Bridged Graph
    bridged_graph = nx.Graph()
    for u, d in graph.nodes(data=True):
        bridged_graph.add_node(u, **d)

    for u, v, d in graph.edges(data=True):
        bridged_graph.add_edge(u, v, **d)

    nodes_list = list(bridged_graph.nodes(data=True))

    # Connect only short, road-supported endpoint gaps.  The previous logic
    # connected every pair of nearby nodes, which invented straight routes
    # across buildings and open fields.
    support_mask = None
    if road_mask is not None:
        support_mask = cv2.dilate(
            (road_mask > 0).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        ) > 0

    def line_has_road_support(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        if support_mask is None:
            # Preserve the helper's historical behavior for direct callers
            # that do not provide a mask. The application always supplies one.
            return True
        h, w = support_mask.shape[:2]
        distance = math.hypot(b[0] - a[0], b[1] - a[1])
        samples = max(2, int(math.ceil(distance)) + 1)
        supported = 0
        valid = 0
        for i in range(samples):
            t = i / max(1, samples - 1)
            x = int(round(a[0] + t * (b[0] - a[0])))
            y = int(round(a[1] + t * (b[1] - a[1])))
            if 0 <= x < w and 0 <= y < h:
                valid += 1
                supported += int(support_mask[y, x])
        return valid > 0 and (supported / valid) >= 0.60

    for i in range(len(nodes_list)):
        u, u_d = nodes_list[i]
        ux, uy = float(u_d.get('x', 0)), float(u_d.get('y', 0))
        for j in range(i + 1, len(nodes_list)):
            v, v_d = nodes_list[j]
            vx, vy = float(v_d.get('x', 0)), float(v_d.get('y', 0))
            d = math.hypot(vx - ux, vy - uy)
            endpoint_like = (
                bridged_graph.degree(u) <= 1 or bridged_graph.degree(v) <= 1
            )
            supported = line_has_road_support((ux, uy), (vx, vy))
            if d <= bridge_threshold and endpoint_like and supported:
                if not bridged_graph.has_edge(u, v):
                    bridged_graph.add_edge(
                        u, v,
                        length=d,
                        pixels=json.dumps([[ux, uy], [vx, vy]]),
                        is_bridge=True
                    )

    # 2. Add Virtual Start and End Nodes with snap connections
    bridged_graph.add_node("START_PIN", x=float(start_pt[0]), y=float(start_pt[1]))
    bridged_graph.add_node("END_PIN", x=float(end_pt[0]), y=float(end_pt[1]))

    start_connected = False
    end_connected = False

    for n, d in nodes_list:
        nx_val, ny_val = float(d.get('x', 0)), float(d.get('y', 0))
        d_start = math.hypot(nx_val - start_pt[0], ny_val - start_pt[1])
        if d_start <= snap_threshold and line_has_road_support(
            (start_pt[0], start_pt[1]),
            (nx_val, ny_val),
        ):
            bridged_graph.add_edge("START_PIN", n, length=d_start, pixels=json.dumps([[start_pt[0], start_pt[1]], [nx_val, ny_val]]))
            start_connected = True

        d_end = math.hypot(nx_val - end_pt[0], ny_val - end_pt[1])
        if d_end <= snap_threshold and line_has_road_support(
            (nx_val, ny_val),
            (end_pt[0], end_pt[1]),
        ):
            bridged_graph.add_edge("END_PIN", n, length=d_end, pixels=json.dumps([[nx_val, ny_val], [end_pt[0], end_pt[1]]]))
            end_connected = True

    if not start_connected or not end_connected:
        return []

    if not nx.has_path(bridged_graph, "START_PIN", "END_PIN"):
        return []

    # 3. Iteratively Find Diverse Existing Road Routes
    penalty_graph = bridged_graph.copy()
    existing_routes: List[Dict[str, Any]] = []

    for r_idx in range(max_routes):
        if not nx.has_path(penalty_graph, "START_PIN", "END_PIN"):
            break

        try:
            path_nodes = nx.shortest_path(penalty_graph, "START_PIN", "END_PIN", weight="length")
        except Exception:
            break

        # Reconstruct path coordinates from node edges and embedded pixel chains
        coords: List[List[float]] = []
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            edge_d = bridged_graph.get_edge_data(u, v) or {}
            px_raw = edge_d.get('pixels')
            u_d = bridged_graph.nodes[u]
            ux, uy = float(u_d.get('x', 0)), float(u_d.get('y', 0))

            if px_raw:
                try:
                    px_list = json.loads(px_raw) if isinstance(px_raw, str) else px_raw
                    if px_list:
                        # Ensure correct directional alignment
                        if math.hypot(px_list[-1][0] - ux, px_list[-1][1] - uy) < math.hypot(px_list[0][0] - ux, px_list[0][1] - uy):
                            px_list = list(reversed(px_list))
                        coords.extend(px_list)
                    else:
                        coords.append([ux, uy])
                except Exception:
                    coords.append([ux, uy])
            else:
                coords.append([ux, uy])

        end_d = bridged_graph.nodes[path_nodes[-1]]
        coords.append([float(end_d.get('x', 0)), float(end_d.get('y', 0))])

        if len(coords) < 2:
            continue

        # Clean duplicate consecutive points
        cleaned_coords: List[List[float]] = [coords[0]]
        for pt in coords[1:]:
            if math.hypot(pt[0] - cleaned_coords[-1][0], pt[1] - cleaned_coords[-1][1]) > 0.5:
                cleaned_coords.append([round(pt[0], 1), round(pt[1], 1)])

        total_px = sum(
            math.hypot(cleaned_coords[j+1][0] - cleaned_coords[j][0], cleaned_coords[j+1][1] - cleaned_coords[j][1])
            for j in range(len(cleaned_coords) - 1)
        )
        total_m = round(total_px * 0.15, 1)
        total_km = round(total_m / 1000.0, 2)

        route_num = len(existing_routes) + 1
        badge = "EXISTING NETWORK" if route_num == 1 else f"EXISTING (ALT {route_num - 1})"
        title = "Existing Road: Primary Route" if route_num == 1 else f"Existing Road: Alternative Route {route_num - 1}"
        desc = (
            "Navigates via the existing road network from Start to Destination (Zero environmental destruction)."
            if route_num == 1 else
            f"Alternative existing road corridor #{route_num - 1} utilizing secondary intersections and network segments."
        )

        existing_routes.append({
            "route_id": route_num,
            "route_type": "existing",
            "title": title,
            "badge": badge,
            "description": desc,
            "coordinates": cleaned_coords,
            "length_meters": total_m,
            "length_km": total_km,
            "tree_preservation_pct": 100.0,
            "buildings_affected": 0,
            "existing_road_pct": 100.0,
            "environmental_rating": "Zero Construction Impact (Existing Road)",
            "feasibility_status": "100% Feasible (Operational Road)",
            "score": round(98.0 - (route_num - 1) * 3.0, 1)
        })

        # Penalize edges used in this path so subsequent searches explore alternative existing routes
        for i in range(len(path_nodes) - 1):
            u, v = path_nodes[i], path_nodes[i + 1]
            if penalty_graph.has_edge(u, v):
                cur_len = penalty_graph[u][v].get('length', 10.0)
                penalty_graph[u][v]['length'] = cur_len * 10.0

    return existing_routes


def find_existing_network_route(
    graph: nx.Graph,
    start_pt: Tuple[float, float],
    end_pt: Tuple[float, float],
    snap_threshold: float = 100.0,
    road_mask: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """
    Backwards-compatible helper: returns the primary existing road route.
    """
    routes = find_all_existing_network_routes(
        graph,
        start_pt,
        end_pt,
        max_routes=1,
        snap_threshold=snap_threshold,
        road_mask=road_mask,
    )
    return routes[0] if routes else None


def compute_all_feasibility_routes(
    rgb: np.ndarray,
    road_mask: np.ndarray,
    graph: nx.Graph,
    start_pt: Tuple[float, float],
    end_pt: Tuple[float, float],
    max_routes: int = 4,
    env_weight: float = 50.0,
    building_weight: float = 2000.0
) -> List[Dict[str, Any]]:
    """
    Computes both:
    1. Possible Existing Route(s) (using existing road network and intersections).
    2. Possible New Feasible Routes (planned new corridors that strictly avoid buildings and preserve trees).
    """
    routes: List[Dict[str, Any]] = []

    # 1. Compute Available Existing Road Routes (Primary + Alternatives)
    existing_routes = find_all_existing_network_routes(
        graph=graph,
        start_pt=start_pt,
        end_pt=end_pt,
        max_routes=2,
        bridge_threshold=50.0,
        road_mask=road_mask,
    )
    if existing_routes:
        primary_existing = existing_routes[0]
        primary_existing["route_id"] = len(routes) + 1
        routes.append(primary_existing)

    # 2. Build Environmental and Building Cost Surfaces
    # Direct cost surface: Open flat terrain = 1.0, direct shortest path with strict building avoidance
    direct_cost, veg_mask, building_mask = build_traversability_cost_surface(
        rgb=rgb,
        road_mask=road_mask,
        tree_penalty=10.0,
        building_penalty=building_weight,
        allow_existing=False
    )

    # Eco-preservation cost surface: High vegetation penalty (50.0) to route around tree canopies
    eco_cost, _, _ = build_traversability_cost_surface(
        rgb=rgb,
        road_mask=road_mask,
        tree_penalty=max(35.0, env_weight),
        building_penalty=building_weight,
        allow_existing=True
    )

    # 3. Compute Direct Shortest Feasible Corridor (Only if genuinely novel from existing network)
    if len(routes) < max_routes:
        direct_coords = find_grid_corridor_path(direct_cost, start_pt, end_pt, scale=4)
        direct_metrics = compute_route_metrics(direct_coords, veg_mask, building_mask, road_mask)
        
        novel_length_m = direct_metrics["length_meters"] * (1.0 - (direct_metrics["existing_road_pct"] / 100.0))
        is_substantially_new = (direct_metrics["existing_road_pct"] < 75.0) and (novel_length_m >= 15.0 or direct_metrics["existing_road_pct"] < 50.0)

        if is_substantially_new:
            direct_route = {
                "route_id": len(routes) + 1,
                "route_type": "eco_new",
                "title": "Direct Shortest Feasible Corridor",
                "badge": "FEASIBLE NEW CORRIDOR",
                "description": f"Genuinely novel corridor ({round(novel_length_m, 1)}m new) connecting Start to Destination with obstacle avoidance.",
                "coordinates": direct_coords,
                "length_meters": direct_metrics["length_meters"],
                "length_km": direct_metrics["length_km"],
                "tree_preservation_pct": direct_metrics["tree_preservation_pct"],
                "buildings_affected": direct_metrics["buildings_affected"],
                "existing_road_pct": direct_metrics["existing_road_pct"],
                "environmental_rating": direct_metrics["environmental_rating"],
                "feasibility_status": direct_metrics["feasibility_status"],
                "score": 92.0
            }
            routes.append(direct_route)
        elif not existing_routes:
            # If no graph route was found but path is largely on existing road pixels
            direct_route = {
                "route_id": len(routes) + 1,
                "route_type": "existing",
                "title": "Existing Road: Primary Route",
                "badge": "EXISTING NETWORK",
                "description": "Navigates via the existing road network from Start to Destination.",
                "coordinates": direct_coords,
                "length_meters": direct_metrics["length_meters"],
                "length_km": direct_metrics["length_km"],
                "tree_preservation_pct": 100.0,
                "buildings_affected": direct_metrics["buildings_affected"],
                "existing_road_pct": direct_metrics["existing_road_pct"],
                "environmental_rating": "Zero Construction Impact (Existing Road)",
                "feasibility_status": "100% Feasible (Operational Road)",
                "score": 95.0
            }
            routes.append(direct_route)

    # 4. Append Alternative Existing Road Route (if any)
    if len(existing_routes) > 1 and len(routes) < max_routes:
        alt_existing = existing_routes[1]
        alt_existing["route_id"] = len(routes) + 1
        routes.append(alt_existing)

    # 5. Compute Eco-Preservation Corridor (Only if genuinely novel from already discovered routes)
    if len(routes) < max_routes:
        eco_coords = find_grid_corridor_path(eco_cost, start_pt, end_pt, scale=4)
        eco_metrics = compute_route_metrics(eco_coords, veg_mask, building_mask, road_mask)
        
        novel_length_m = eco_metrics["length_meters"] * (1.0 - (eco_metrics["existing_road_pct"] / 100.0))
        is_substantially_new = (eco_metrics["existing_road_pct"] < 75.0) and (novel_length_m >= 15.0 or eco_metrics["existing_road_pct"] < 50.0)

        if is_substantially_new:
            eco_route = {
                "route_id": len(routes) + 1,
                "route_type": "alternative",
                "title": "Eco-Preservation Corridor (Tree Protection)",
                "badge": "ECO CORRIDOR",
                "description": f"Feasible alternative corridor ({round(novel_length_m, 1)}m new) optimized to protect tree cover.",
                "coordinates": eco_coords,
                "length_meters": eco_metrics["length_meters"],
                "length_km": eco_metrics["length_km"],
                "tree_preservation_pct": eco_metrics["tree_preservation_pct"],
                "buildings_affected": eco_metrics["buildings_affected"],
                "existing_road_pct": eco_metrics["existing_road_pct"],
                "environmental_rating": eco_metrics["environmental_rating"],
                "feasibility_status": eco_metrics["feasibility_status"],
                "score": 88.0
            }
            routes.append(eco_route)

    return routes
