import json
import math
import shutil
from pathlib import Path

import networkx as nx
import numpy as np

from road_extractor.graph import export_geojson, export_graphml
from road_extractor.topology import score_graph_edges


def _graph(points):
    graph = nx.Graph()
    graph.add_node(0, x=points[0][0], y=points[0][1])
    graph.add_node(1, x=points[-1][0], y=points[-1][1])
    graph.add_edge(0, 1, pixels=json.dumps([[x, y] for x, y in points]))
    return graph


def test_straight_edge_scores():
    graph = _graph([(5, 10), (10, 10), (15, 10)])
    repaired = np.ones((30, 30), dtype=np.uint8)
    repaired[[0, -1], :] = 0
    repaired[:, [0, -1]] = 0
    score_graph_edges(graph, np.full((30, 30), 0.7, dtype=np.float32), repaired)
    data = graph.edges[0, 1]
    assert math.isclose(data["length_px"], 10.0)
    assert math.isclose(data["straightness"], 1.0)
    assert math.isclose(data["mean_prob"], 0.7, abs_tol=1e-6)
    assert data["width_mean"] > 0
    assert np.isfinite(data["width_std"])


def test_curved_edge_has_lower_straightness():
    points = [(5, 5), (6, 6), (7, 8), (8, 10)]
    graph = _graph(points)
    repaired = np.ones((30, 30), dtype=np.uint8)
    repaired[[0, -1], :] = 0
    repaired[:, [0, -1]] = 0
    score_graph_edges(graph, np.ones((30, 30), dtype=np.float32), repaired)
    data = graph.edges[0, 1]
    chord = math.dist(points[0], points[-1])
    assert data["length_px"] > chord
    assert 0 < data["straightness"] < 1


def test_scores_are_exported_only_when_enabled():
    graph = _graph([(5, 5), (15, 5)])
    repaired = np.ones((20, 20), dtype=np.uint8)
    repaired[[0, -1], :] = 0
    repaired[:, [0, -1]] = 0
    score_graph_edges(graph, np.full((20, 20), 0.8, dtype=np.float32), repaired)
    output_dir = Path("scratch") / "_phase4_test_exports"
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        legacy_geojson = output_dir / "legacy.geojson"
        scored_geojson = output_dir / "scored.geojson"
        scored_graphml = output_dir / "scored.graphml"
        export_geojson(graph, legacy_geojson)
        export_geojson(graph, scored_geojson, export_edge_scores=True)
        export_graphml(graph, scored_graphml, export_edge_scores=True)
        legacy_edge = next(item for item in __import__("json").loads(legacy_geojson.read_text())["features"] if item["geometry"]["type"] == "LineString")
        scored_edge = next(item for item in __import__("json").loads(scored_geojson.read_text())["features"] if item["geometry"]["type"] == "LineString")
        assert "mean_prob" not in legacy_edge["properties"]
        assert scored_edge["properties"]["mean_prob"] == 0.8
        round_tripped = nx.read_graphml(scored_graphml)
        assert round_tripped.number_of_edges() == 1
        assert "mean_prob" in next(iter(round_tripped.edges(data=True)))[2]
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)
