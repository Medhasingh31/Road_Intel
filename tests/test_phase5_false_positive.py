import json

import networkx as nx
import numpy as np

from road_extractor.config import ExtractionConfig
from road_extractor.topology import apply_edge_filter, score_graph_edges


def _edge(graph, u, v, confidence=0.8):
    graph.add_edge(
        u,
        v,
        pixels=json.dumps([[0, 5], [5, 5], [10, 5]]),
        mean_prob=confidence,
        min_prob=confidence,
        length_px=10.0,
        straightness=1.0,
        width_std=0.5,
    )


def test_edge_classification_is_additive_and_off_is_non_destructive():
    graph = nx.Graph()
    graph.add_node(0, x=0, y=5, kind="endpoint")
    graph.add_node(1, x=10, y=5, kind="endpoint")
    _edge(graph, 0, 1, confidence=0.8)
    before = graph.number_of_edges()
    score_graph_edges(graph, np.full((20, 20), 0.8, dtype=np.float32), np.ones((20, 20), dtype=np.uint8))
    report = apply_edge_filter(graph, ExtractionConfig(edge_filter_mode="off"))
    assert graph.number_of_edges() == before
    assert report["removed"] == 0
    assert "ridge_score" in graph.edges[0, 1]
    assert "road_confidence" in graph.edges[0, 1]


def test_remove_mode_keeps_bridges_but_removes_redundant_low_edge():
    graph = nx.Graph()
    for node in range(3):
        graph.add_node(node, x=node * 10, y=5, kind="endpoint")
    _edge(graph, 0, 1, confidence=0.1)
    _edge(graph, 1, 2, confidence=0.8)
    _edge(graph, 0, 2, confidence=0.8)
    for _, _, data in graph.edges(data=True):
        data["edge_filter_flagged"] = data["mean_prob"] < 0.3
        data["edge_filter_reason"] = "below_min_edge_confidence" if data["edge_filter_flagged"] else ""
    report = apply_edge_filter(graph, ExtractionConfig(edge_filter_mode="remove", min_edge_confidence=0.3))
    assert report["removed"] == 1
    assert graph.number_of_edges() == 2


def test_remove_mode_preserves_low_edge_that_disconnects_graph():
    graph = nx.Graph()
    graph.add_node(0, kind="endpoint")
    graph.add_node(1, kind="endpoint")
    _edge(graph, 0, 1, confidence=0.1)
    graph.edges[0, 1]["edge_filter_flagged"] = True
    graph.edges[0, 1]["edge_filter_reason"] = "below_min_edge_confidence"
    report = apply_edge_filter(graph, ExtractionConfig(edge_filter_mode="remove", min_edge_confidence=0.3))
    assert report["removed"] == 0
    assert report["kept_for_connectivity"] == 1
    assert graph.number_of_edges() == 1
