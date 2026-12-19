"""Train and validate an optional edge-level road classifier from hand labels."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import joblib
import networkx as nx
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from road_extractor.config import ExtractionConfig
from road_extractor.data import read_rgb
from road_extractor.topology import apply_edge_filter
from scratch.phase4_audit import _ground_truth_for, _graph_skeleton, _load_image_set, _run_probability_case, _centerline_tolerance_metrics

FEATURES = ["mean_prob", "min_prob", "length_px", "straightness", "width_mean", "width_std", "ridge_score", "building_score", "is_bridge"]


def _edge_label(data: dict, gt_distance: np.ndarray) -> int:
    try:
        pixels = json.loads(data.get("pixels", "[]"))
    except (TypeError, ValueError, json.JSONDecodeError):
        pixels = []
    valid = 0
    matched = 0
    for point in pixels:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x, y = int(round(point[0])), int(round(point[1]))
        if 0 <= y < gt_distance.shape[0] and 0 <= x < gt_distance.shape[1]:
            valid += 1
            matched += int(gt_distance[y, x] <= 3.0)
    return int(valid > 0 and matched / valid >= 0.70)


def _feature_row(data: dict) -> list[float]:
    return [
        float(data.get("mean_prob") or 0.0),
        float(data.get("min_prob") or 0.0),
        float(data.get("length_px") or 0.0),
        float(data.get("straightness") or 0.0),
        float(data.get("width_mean") or 0.0),
        float(data.get("width_std") or 0.0),
        float(data.get("ridge_score") or 0.0),
        float(data.get("building_outline_score") or 0.0),
        float(bool(data.get("is_bridge", False))),
    ]


def _load_labeled_graphs():
    graphs = {}
    rows = []
    for image_path in _load_image_set("all"):
        gt_path = _ground_truth_for(image_path)
        if gt_path is None:
            continue
        image = read_rgb(image_path)
        cache = ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy"
        probability = np.load(cache) if cache.exists() else None
        if probability is None:
            continue
        result = _run_probability_case(
            image_path, image, probability, ExtractionConfig(),
            ROOT / "scratch/edge_classifier_work" / image_path.stem, "classifier_training", return_graph=True,
        )
        graph = result.pop("_graph")
        gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
        distance = cv2.distanceTransform((gt <= 0).astype(np.uint8), cv2.DIST_L2, 5)
        graphs[image_path.stem] = {"image": image, "gt": gt, "graph": graph}
        for source, target, data in graph.edges(data=True):
            row = {"image_id": image_path.stem, "source_node": source, "target": target}
            row.update(dict(zip(FEATURES, _feature_row(data))))
            row["label"] = _edge_label(data, distance)
            rows.append(row)
    return graphs, rows


def _metrics(y_true, probability):
    prediction = (np.asarray(probability) >= 0.5).astype(int)
    result = {
        "precision": round(float(precision_score(y_true, prediction, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, prediction, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, prediction, zero_division=0)), 6),
        "auc": None,
    }
    if len(set(y_true)) > 1:
        result["auc"] = round(float(roc_auc_score(y_true, probability)), 6)
    return result


def _feature_importance(model, name):
    if name == "logistic":
        estimator = model[-1]
        values = np.abs(estimator.coef_[0])
    else:
        values = model.feature_importances_
    return {feature: round(float(value), 6) for feature, value in zip(FEATURES, values)}


def main() -> None:
    output_dir = ROOT / "scratch/edge_classifier"
    output_dir.mkdir(parents=True, exist_ok=True)
    graphs, rows = _load_labeled_graphs()
    table_path = output_dir / "training_table.csv"
    columns = ["image_id", "source_node", "target", *FEATURES, "label"]
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    if not rows:
        report = {"ground_truth_available": False, "message": "No GT centerline files found under scratch/gt.", "training_table": str(table_path)}
        (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2)); return

    X = np.asarray([[row[feature] for feature in FEATURES] for row in rows], dtype=np.float32)
    y = np.asarray([row["label"] for row in rows], dtype=np.int32)
    groups = np.asarray([row["image_id"] for row in rows])
    models = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "gradient_boosting": lambda: GradientBoostingClassifier(random_state=0),
    }
    logo = LeaveOneGroupOut()
    comparisons = {name: [] for name in models}
    cv_models = {}
    for train_idx, test_idx in logo.split(X, y, groups):
        held_out = str(groups[test_idx[0]])
        if len(np.unique(y[train_idx])) < 2:
            continue
        for name, factory in models.items():
            model = factory(); model.fit(X[train_idx], y[train_idx])
            probabilities = model.predict_proba(X[test_idx])[:, 1]
            metrics = _metrics(y[test_idx], probabilities)
            comparisons[name].append({"image_id": held_out, **metrics})
            if name == "gradient_boosting":
                cv_models[held_out] = model
    summaries = {}
    for name, values in comparisons.items():
        summaries[name] = {"per_image": values, "mean": {key: round(float(np.mean([v[key] for v in values if v[key] is not None])), 6) if any(v[key] is not None for v in values) else None for key in ("precision", "recall", "f1", "auc")}}
    best_name = max(summaries, key=lambda name: summaries[name]["mean"].get("f1") or -1)
    best_model = models[best_name](); best_model.fit(X, y)
    model_dir = ROOT / "models_edge"; model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "edge_classifier.joblib"
    joblib.dump(best_model, model_path)
    comparison = []
    for train_idx, test_idx in logo.split(X, y, groups):
        held_out = str(groups[test_idx[0]])
        if len(np.unique(y[train_idx])) < 2:
            continue
        fold_model = models[best_name](); fold_model.fit(X[train_idx], y[train_idx])
        graph_info = graphs[held_out]
        base_graph = graph_info["graph"]
        base_metrics = _centerline_tolerance_metrics(_graph_skeleton(base_graph, graph_info["gt"].shape), graph_info["gt"])
        classified_graph = base_graph.copy()
        probabilities = fold_model.predict_proba(np.asarray([_feature_row(data) for _, _, data in classified_graph.edges(data=True)], dtype=np.float32))[:, 1]
        for (_, _, data), probability in zip(list(classified_graph.edges(data=True)), probabilities):
            data["road_prob"] = float(probability)
            data["edge_filter_flagged"] = bool(probability < 0.50)
        apply_edge_filter(classified_graph, ExtractionConfig(edge_filter_mode="remove", edge_classifier_threshold=0.50))
        classified_metrics = _centerline_tolerance_metrics(_graph_skeleton(classified_graph, graph_info["gt"].shape), graph_info["gt"])
        comparison.append({"image_id": held_out, "no_classifier_f1_3": base_metrics["3"]["f1"], "classifier_f1_3": classified_metrics["3"]["f1"], "no_classifier_f1_5": base_metrics["5"]["f1"], "classifier_f1_5": classified_metrics["5"]["f1"]})
    report = {"ground_truth_available": True, "features": FEATURES, "training_table": str(table_path), "models": summaries, "selected_model": best_name, "feature_importance": _feature_importance(best_model, best_name), "model_path": str(model_path), "f1_comparison_leave_one_image_out": comparison, "images_worse_at_3px": [row["image_id"] for row in comparison if row["classifier_f1_3"] < row["no_classifier_f1_3"]], "images_worse_at_5px": [row["image_id"] for row in comparison if row["classifier_f1_5"] < row["no_classifier_f1_5"]]}
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
