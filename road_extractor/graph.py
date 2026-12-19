import json
from pathlib import Path
import json

import networkx as nx
import numpy as np


NEIGHBORS = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
]


def _neighbor_pixels(y: int, x: int, skeleton: np.ndarray) -> list[tuple[int, int]]:
    height, width = skeleton.shape
    points = []
    for dy, dx in NEIGHBORS:
        yy, xx = y + dy, x + dx
        if 0 <= yy < height and 0 <= xx < width and skeleton[yy, xx] > 0:
            points.append((yy, xx))
    return points


def skeleton_to_graph(skeleton: np.ndarray) -> nx.Graph:
    graph = nx.Graph()
    pixels = np.argwhere(skeleton > 0)
    skeleton_points = {tuple(point) for point in pixels}

    important = set()
    for y, x in skeleton_points:
        degree = len(_neighbor_pixels(y, x, skeleton))
        if degree != 2:
            important.add((y, x))

    for index, point in enumerate(sorted(important)):
        y, x = point
        degree = len(_neighbor_pixels(y, x, skeleton))
        graph.add_node(
            index,
            y=int(y),
            x=int(x),
            kind="endpoint" if degree == 1 else "junction",
        )

    point_to_node = {(data["y"], data["x"]): node for node, data in graph.nodes(data=True)}
    visited_edges = set()

    for start in important:
        start_node = point_to_node[start]
        for neighbor in _neighbor_pixels(*start, skeleton):
            edge_key = frozenset((start, neighbor))
            if edge_key in visited_edges:
                continue

            path = [start, neighbor]
            previous = start
            current = neighbor
            visited_edges.add(edge_key)

            while current not in important:
                next_candidates = [point for point in _neighbor_pixels(*current, skeleton) if point != previous]
                if not next_candidates:
                    break
                next_point = next_candidates[0]
                visited_edges.add(frozenset((current, next_point)))
                previous, current = current, next_point
                path.append(current)

            if current in point_to_node and current != start:
                end_node = point_to_node[current]
                graph.add_edge(
                    start_node,
                    end_node,
                    length=len(path),
                    pixels=json.dumps([[int(x), int(y)] for y, x in path]),
                )

    return graph


_EDGE_SCORE_FIELDS = {
    "length_px",
    "length_m",
    "mean_prob",
    "min_prob",
    "straightness",
    "width_mean",
    "width_std",
    "is_bridge",
    "ridge_score",
    "building_outline_score",
    "low_class_confidence",
    "road_confidence",
    "edge_filter_flagged",
    "edge_filter_reason",
    "ridge_recovered",
    "source",
    "road_prob",
}


def _graph_for_export(graph: nx.Graph, export_edge_scores: bool) -> nx.Graph:
    """Copy the graph and expose optional score fields safely to exporters."""
    export_graph = graph.copy()
    # Diagnostics are kept on the in-memory graph but are not GraphML scalar
    # attributes. Edge scores themselves are handled below.
    export_graph.graph.pop("edge_classification", None)
    export_graph.graph.pop("edge_filter_diagnostics", None)
    export_graph.graph.pop("edge_classifier", None)
    for _, _, data in export_graph.edges(data=True):
        if not export_edge_scores:
            for field in _EDGE_SCORE_FIELDS:
                data.pop(field, None)
            continue
        for field in _EDGE_SCORE_FIELDS:
            if data.get(field) is None:
                data.pop(field, None)
            elif field in {"is_bridge", "low_class_confidence", "edge_filter_flagged", "ridge_recovered"}:
                data[field] = bool(data[field])
            elif field in {"edge_filter_reason", "source"}:
                data[field] = str(data[field])
            else:
                data[field] = float(data[field])
    return export_graph


def export_graphml(
    graph: nx.Graph,
    path: str | Path,
    export_edge_scores: bool = False,
) -> None:
    nx.write_graphml(_graph_for_export(graph, export_edge_scores), path)


def export_geojson(
    graph: nx.Graph,
    path: str | Path,
    export_edge_scores: bool = False,
) -> None:
    features = []
    
    transform_val_raw = graph.graph.get('transform')
    if isinstance(transform_val_raw, str):
        transform_vals = json.loads(transform_val_raw)
    else:
        transform_vals = transform_val_raw
    crs_wkt = graph.graph.get('crs')
    coordinate_space = graph.graph.get('coordinate_space', 'geographic' if crs_wkt else 'pixel')
    is_projected_or_geographic = coordinate_space == 'geographic' and crs_wkt not in (None, 'pixel', 'world')
    
    def transform_pt(x, y):
        if transform_vals and is_projected_or_geographic:
            from rasterio.transform import Affine
            import rasterio.warp
            try:
                t = Affine(*transform_vals)
                wx, wy = t * (x, y)
                xs, ys = rasterio.warp.transform(crs_wkt, 'EPSG:4326', [wx], [wy])
                return [xs[0], ys[0]]
            except Exception as e:
                print(f"CRS Transformation failed: {e}")
                if transform_vals:
                    t = Affine(*transform_vals)
                    wx, wy = t * (x, y)
                    return [wx, wy]
        return [x, y]

    for node, data in graph.nodes(data=True):
        node_kind = "endpoint" if data.get("kind") == "endpoint" else "junction"
        coords = transform_pt(data["x"], data["y"])
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": coords},
                "properties": {"id": int(node), "kind": node_kind},
            }
        )

    for source, target, data in graph.edges(data=True):
        pixel_coords = json.loads(data["pixels"])
        geo_coords = [transform_pt(pt[0], pt[1]) for pt in pixel_coords]
        properties = {
            "source": int(source),
            "target": int(target),
            "length_pixels": int(data.get("length", round(float(data.get("length_pixels", 0.0))))),
            "kind": "road_segment",
            **({"is_bridge": True} if data.get("is_bridge") else {}),
        }
        if export_edge_scores:
            for field in _EDGE_SCORE_FIELDS:
                if field == "source":
                    continue
                if field in data and data[field] is not None:
                    properties[field] = data[field]
            if data.get("source") is not None:
                properties["edge_source"] = data["source"]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": geo_coords},
                "properties": properties,
            }
        )

    geojson = {"type": "FeatureCollection", "features": features}
    
    if coordinate_space == 'pixel':
        geojson["crs"] = {"type": "name", "properties": {"name": "pixel"}}
    elif coordinate_space == 'world' and not is_projected_or_geographic:
        geojson["crs"] = {"type": "name", "properties": {"name": "world"}}
    elif crs_wkt:
        geojson["crs"] = {
            "type": "name",
            "properties": {
                "name": "urn:ogc:def:crs:OGC:1.3:CRS84"
            }
        }
        
    Path(path).write_text(json.dumps(geojson, indent=2), encoding="utf-8")
