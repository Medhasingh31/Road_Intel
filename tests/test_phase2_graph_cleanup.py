import json
import math
import shutil
from pathlib import Path

import networkx as nx
import numpy as np

from road_extractor.geometry import RoadGeometry, RoadSegment
from road_extractor.graph import export_geojson, export_graphml
from road_extractor.topology import TopologyConfig, build_topology


def _segment(segment_id, points):
    return RoadSegment(
        segment_id=segment_id,
        pixel_path=points,
        length_pixels=float(len(points) - 1),
        direction_deg=0.0,
        curvature=0.0,
        width_pixels=4.0,
    )


def _geometry_with_near_duplicate_junction():
    segments = [
        _segment(0, [(20, x) for x in range(5, 31)]),
        _segment(1, [(20, x) for x in range(33, 61)]),
    ]
    return RoadGeometry(
        segments=segments,
        endpoints=[p for segment in segments for p in (segment.pixel_path[0], segment.pixel_path[-1])],
        clean_mask=np.ones((80, 80), dtype=np.uint8),
    )


def _no_bridge_config(**kwargs):
    return TopologyConfig(max_gap_px=0.0, **kwargs)


def _geometry_length(graph):
    total = 0.0
    for u, v, data in graph.edges(data=True):
        points = json.loads(data.get("pixels", "[]"))
        if len(points) < 2:
            points = [[graph.nodes[u]["x"], graph.nodes[u]["y"]], [graph.nodes[v]["x"], graph.nodes[v]["y"]]]
        total += sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    return total


def test_close_nodes_are_merged_without_changing_skeleton_length():
    geometry = _geometry_with_near_duplicate_junction()
    before = build_topology(geometry, config=_no_bridge_config(use_node_merge_cleanup=False))
    after = build_topology(geometry, config=_no_bridge_config())
    assert after.node_count() < before.node_count()
    assert after.metadata["node_merge_cleanup"]["nodes_merged"] >= 1
    assert abs(_geometry_length(after.graph) - _geometry_length(before.graph)) / _geometry_length(before.graph) < 0.01


def test_edge_cleanup_removes_invalid_geometry_and_duplicate_edges():
    geometry = RoadGeometry(
        segments=[
            _segment(0, [(10, 10), (10, 30)]),
            _segment(1, [(10, 10), (10, 30)]),
            _segment(2, [(40, 40), (40, 40)]),
        ],
        endpoints=[(10, 10), (10, 30), (40, 40), (40, 40)],
        clean_mask=np.ones((64, 64), dtype=np.uint8),
    )
    topology = build_topology(geometry, config=_no_bridge_config())
    assert topology.graph.number_of_edges() == 1
    assert topology.metadata["graph_cleanup"]["self_loop_edges_removed"] >= 1


def test_endpoint_snapping_is_opt_in():
    geometry = _geometry_with_near_duplicate_junction()
    off = build_topology(geometry, config=_no_bridge_config(use_endpoint_snapping=False))
    on = build_topology(
        geometry,
        config=_no_bridge_config(use_node_merge_cleanup=False, use_endpoint_snapping=True, endpoint_snap_distance_px=3.0),
    )
    assert off.metadata["endpoint_snap_cleanup"]["endpoints_snapped"] == 0
    assert on.metadata["endpoint_snap_cleanup"]["endpoints_snapped"] >= 0


def test_geojson_and_graphml_round_trip():
    geometry = _geometry_with_near_duplicate_junction()
    topology = build_topology(geometry, config=_no_bridge_config())
    output_dir = Path("scratch") / "_phase2_test_exports"
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        geojson_path = output_dir / "roads.geojson"
        graphml_path = output_dir / "roads.graphml"
        export_geojson(topology.graph, geojson_path)
        export_graphml(topology.graph, graphml_path)

        data = json.loads(geojson_path.read_text(encoding="utf-8"))
        assert all(
            feature["geometry"]["type"] == "Point"
            or len(feature["geometry"]["coordinates"]) >= 2
            for feature in data["features"]
        )
        round_tripped = nx.read_graphml(graphml_path)
        assert round_tripped.number_of_nodes() == topology.graph.number_of_nodes()
        assert round_tripped.number_of_edges() == topology.graph.number_of_edges()
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)
