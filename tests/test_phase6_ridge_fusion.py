import json

import networkx as nx
import numpy as np

from road_extractor.config import ExtractionConfig
from road_extractor.ridge import detect_ridge_fusion, mark_ridge_edges


def test_ridge_fusion_is_empty_when_disabled():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    probability = np.zeros((32, 32), dtype=np.float32)
    mask, report = detect_ridge_fusion(image, probability, ExtractionConfig(use_ridge_fusion=False))
    assert not np.any(mask)
    assert report["accepted"] == 0


def test_ridge_edges_are_marked_additively():
    graph = nx.Graph()
    graph.add_edge(0, 1, pixels=json.dumps([[2, 2], [3, 2], [4, 2]]))
    ridge_mask = np.zeros((8, 8), dtype=np.uint8)
    ridge_mask[2, 2:5] = 1
    marked = mark_ridge_edges(graph, ridge_mask)
    assert marked == 1
    assert graph.edges[0, 1]["source"] == "ridge"
    assert graph.edges[0, 1]["ridge_recovered"] is True

