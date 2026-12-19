import json
import shutil
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression

from road_extractor.config import ExtractionConfig
from road_extractor.topology import apply_edge_classifier, apply_edge_filter


def test_classifier_load_score_and_filter_synthetic_graph():
    work = Path("scratch") / "_edge_classifier_test"
    work.mkdir(parents=True, exist_ok=True)
    try:
        model = LogisticRegression().fit(np.array([[0.1] * 9, [0.9] * 9]), np.array([0, 1]))
        model_path = work / "model.joblib"
        joblib.dump(model, model_path)
        graph = nx.Graph()
        graph.add_node(0, kind="endpoint")
        graph.add_node(1, kind="endpoint")
        graph.add_edge(
            0, 1,
            pixels=json.dumps([[0, 0], [1, 0]]),
            mean_prob=0.1, min_prob=0.1, length_px=1.0,
            straightness=1.0, width_mean=1.0, width_std=0.1,
            ridge_score=0.1, building_outline_score=0.1, is_bridge=False,
        )
        report = apply_edge_classifier(graph, str(model_path), threshold=0.5)
        assert report["scored"] == 1
        assert "road_prob" in graph.edges[0, 1]
        assert graph.edges[0, 1]["edge_filter_flagged"] is True
        filter_report = apply_edge_filter(graph, ExtractionConfig(edge_filter_mode="remove"))
        assert filter_report["removed"] == 0
        assert filter_report["kept_for_connectivity"] == 1
    finally:
        shutil.rmtree(work, ignore_errors=True)
