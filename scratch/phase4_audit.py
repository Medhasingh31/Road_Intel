"""Read-only Phase 4 pipeline trace.

This diagnostic intentionally calls existing ROADINTEL functions and records
intermediate copies. It does not change project code or thresholds.
"""
from __future__ import annotations

import json
import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import networkx as nx

from road_extractor.config import ExtractionConfig
from road_extractor.data import read_rgb, resize_image
from road_extractor.geometry import (
    GeometryConfig,
    _classify_pixels,
    clean_binary_mask,
    extract_geometry,
    extract_skeleton,
    prune_skeleton_spurs,
    prune_unsupported_branches,
    prune_tiny_internal_branches,
    _remove_small_skeleton_components,
    bridge_small_gaps,
    bridge_collinear_dead_ends,
    _N8,
    _trace_segment,
    _arc_length,
    _same_junction_cluster,
    _cluster_pixel_set,
    save_clean_mask_image,
    save_skeleton_image,
)
from road_extractor.model import build_light_unet
from road_extractor.postprocess import (
    _remove_small_components_preserving_roads,
    _remove_isolated_thin_artifacts,
    _remove_small_holes,
)
from road_extractor.pipeline import _predict_single_frame, _predict_tiled
from road_extractor.ridge import detect_ridge_fusion, mark_ridge_edges, save_ridge_overlay
from road_extractor.pipeline import (
    _tta_transforms,
    _apply_tta_transform,
    _invert_tta_transform,
    _controlled_hysteresis_mask,
)
from road_extractor.model import build_light_unet
from road_extractor.postprocess import repair_road_mask
from road_extractor.visualize import (
    save_rgb_image,
    save_mask as save_mask_image,
    save_overlay,
    save_final_graph_overlay,
)
from road_extractor.topology import TopologyConfig, apply_edge_filter, build_topology, score_graph_edges
from road_extractor.pipeline import extract_roads


ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "projects/proj-1797663489-b7a6ce/images/img-1797663505-c7639e/18182_sat.jpg"
WEIGHTS = ROOT / "models/road_unet_occlusion.keras"
OUT = ROOT / "scratch/phase4_audit_18182"
HARD_SET = ROOT / "scratch/hard_set.json"


def cc_stats(mask: np.ndarray) -> dict:
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)]
    return {"pixels": int(np.count_nonzero(mask)), "components": int(n - 1), "areas": sorted(areas)}


def save_mask(mask: np.ndarray, name: str) -> None:
    cv2.imwrite(str(OUT / f"{name}.png"), ((mask > 0).astype(np.uint8) * 255))


def diff(before: np.ndarray, after: np.ndarray) -> dict:
    removed = (before > 0) & (after == 0)
    added = (before == 0) & (after > 0)
    return {"removed_pixels": int(removed.sum()), "added_pixels": int(added.sum()), "after_pixels": int((after > 0).sum())}


def removed_component_areas(before: np.ndarray, after: np.ndarray) -> list[int]:
    n, labels, stats, _ = cv2.connectedComponentsWithStats((before > 0).astype(np.uint8), 8)
    out = []
    for label in range(1, n):
        pixels = labels == label
        if not np.any(after[pixels] > 0):
            out.append(int(stats[label, cv2.CC_STAT_AREA]))
    return sorted(out)


def geometry_rejection_counts(skeleton: np.ndarray, cfg: GeometryConfig) -> dict:
    junctions, endpoints = _classify_pixels(skeleton)
    clusters, by_pixel = _cluster_pixel_set(junctions)
    special = junctions | endpoints
    visited: set[frozenset] = set()
    total = short = same_cluster = accepted = 0
    for origin in special:
        oy, ox = origin
        for dy, dx in _N8:
            ny, nx = oy + dy, ox + dx
            if not (0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1]) or skeleton[ny, nx] == 0:
                continue
            if _same_junction_cluster(origin, (ny, nx), by_pixel):
                continue
            key = frozenset({origin, (ny, nx)})
            if key in visited:
                continue
            visited.add(key)
            path = _trace_segment(origin, (ny, nx), skeleton, special)
            for k in range(len(path) - 1):
                visited.add(frozenset({path[k], path[k + 1]}))
            total += 1
            arc = _arc_length(path)
            if arc < cfg.min_segment_length_px or len(path) < 2:
                short += 1
                continue
            if _same_junction_cluster(path[0], path[-1], by_pixel):
                same_cluster += 1
                continue
            accepted += 1
    return {"candidate_paths": total, "accepted_by_geometry": accepted, "rejected_short_or_degenerate": short, "rejected_same_junction_cluster": same_cluster}


def probability_map(image: np.ndarray, cfg: ExtractionConfig) -> np.ndarray:
    from tensorflow import keras
    keras.backend.clear_session()
    model = build_light_unet(image_size=cfg.tile_size)
    model.load_weights(str(WEIGHTS))
    h, w = image.shape[:2]
    global_in = resize_image(image, cfg.tile_size).astype(np.float32) / 255.0
    global_pred = cv2.resize(_predict_single_frame(model, global_in), (w, h), interpolation=cv2.INTER_LINEAR)
    if cfg.use_multiscale and (h > cfg.tile_size or w > cfg.tile_size):
        tiled = _predict_tiled(model, image, tile_size=cfg.tile_size, stride=cfg.tile_stride)
        return (cfg.global_weight * global_pred + cfg.local_weight * tiled) / (cfg.global_weight + cfg.local_weight)
    if cfg.use_tiling and (h > cfg.tile_size or w > cfg.tile_size):
        return _predict_tiled(model, image, tile_size=cfg.tile_size, stride=cfg.tile_stride)
    return global_pred


def color_overlay(image: np.ndarray, before: np.ndarray, after: np.ndarray, name: str) -> None:
    # green retained, red removed, orange added
    canvas = image.copy()
    retained = (before > 0) & (after > 0)
    removed = (before > 0) & (after == 0)
    added = (before == 0) & (after > 0)
    canvas[retained] = (0.55 * canvas[retained] + 0.45 * np.array([0, 210, 0])).astype(np.uint8)
    canvas[removed] = np.array([0, 0, 255], dtype=np.uint8)
    canvas[added] = np.array([0, 165, 255], dtype=np.uint8)
    cv2.imwrite(str(OUT / f"{name}.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true", help="run legacy vs new pipeline on testttttt")
    parser.add_argument("--summarize-existing", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--prob-bridging", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="run the Phase 0 baseline report")
    parser.add_argument("--graph-cleanup", action="store_true", help="compare graph cleanup off/on")
    parser.add_argument("--edge-scores", action="store_true", help="write per-edge score CSVs and feature summary")
    parser.add_argument("--false-positive", action="store_true", help="evaluate reversible edge false-positive controls")
    parser.add_argument("--ridge-fusion", action="store_true", help="compare opt-in classical ridge recovery")
    parser.add_argument("--final-ablation", action="store_true", help="run final all/hard-set phase ablation")
    parser.add_argument("--set", choices=("all", "hard"), default="all", help="image set for baseline audit")
    args = parser.parse_args()
    if args.baseline:
        run_baseline_audit(args.set)
        return
    if args.graph_cleanup:
        run_graph_cleanup_audit()
        return
    if args.edge_scores:
        run_edge_score_audit()
        return
    if args.false_positive:
        run_false_positive_audit()
        return
    if args.ridge_fusion:
        run_ridge_fusion_audit()
        return
    if args.final_ablation:
        run_final_ablation()
        return
    if args.compare:
        run_before_after_audit()
        return
    if args.summarize_existing:
        summarize_existing_audit()
        return
    if args.ablation:
        run_ablation_audit()
        return
    if args.prob_bridging:
        run_probability_bridging_audit()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    image = read_rgb(IMAGE)
    cfg = ExtractionConfig()
    prob = probability_map(image, cfg)
    np.save(OUT / "unet_probability.npy", prob.astype(np.float32))
    prob_png = np.clip(prob * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUT / "unet_probability.png"), prob_png)

    raw = (prob >= cfg.threshold).astype(np.uint8)
    stages: dict[str, np.ndarray] = {"raw_binary": raw}
    work = raw.astype(bool)
    work = _remove_small_components_preserving_roads(work, min_size=cfg.min_object_size)
    stages["after_component_filter"] = work.astype(np.uint8)
    work = _remove_isolated_thin_artifacts(work, min_size=cfg.min_object_size)
    stages["after_thin_artifact_filter"] = work.astype(np.uint8)
    work = _remove_small_holes(work, min_size=cfg.min_object_size)
    stages["after_hole_fill"] = work.astype(np.uint8)
    kernel_size = cfg.closing_radius * 2 + 1
    selem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(work.astype(np.uint8), cv2.MORPH_CLOSE, selem) > 0
    support_radius = max(2, min(int(cfg.closing_radius), 3))
    support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * support_radius + 1, 2 * support_radius + 1))
    supported = cv2.dilate(work.astype(np.uint8), support_kernel) > 0
    work = work | (closed & supported)
    stages["after_elliptical_close_supported"] = work.astype(np.uint8)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.bridge_kernel_size, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, cfg.bridge_kernel_size))
    d1_kernel = np.eye(max(3, cfg.bridge_kernel_size), dtype=np.uint8)
    d2_kernel = np.fliplr(d1_kernel).astype(np.uint8)
    closed_u8 = work.astype(np.uint8)
    directional = (
        cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, h_kernel)
        | cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, v_kernel)
        | cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, d1_kernel)
        | cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, d2_kernel)
    ) > 0
    work = work | (directional & supported)
    stages["after_directional_close_supported"] = work.astype(np.uint8)
    raw_skel = extract_skeleton(raw)
    bridged, bridge_count = bridge_small_gaps(raw_skel, raw, max_gap=min(40.0, max(8.0, float(cfg.bridge_kernel_size) * 2.0)), angle_tolerance_deg=32.0, mask_support_ratio=0.0, crossing_clearance=1)
    inferred = (bridged > 0) & (raw_skel == 0)
    bridge_width = max(1, min(2, int(cfg.closing_radius) // 3))
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bridge_width + 1, 2 * bridge_width + 1))
    work = work | (cv2.dilate(inferred.astype(np.uint8), bridge_kernel) > 0)
    stages["repaired_mask"] = work.astype(np.uint8)

    gcfg = GeometryConfig(collinear_max_gap_px=cfg.collinear_max_gap, collinear_max_angle_deg=cfg.collinear_max_angle)
    clean = clean_binary_mask(work, min_area=gcfg.min_road_area_px, close_radius=gcfg.morphology_close_radius, min_small_component_span=gcfg.min_small_component_span_px, min_small_component_aspect=gcfg.min_small_component_aspect, context_radius=gcfg.small_component_context_radius_px)
    clean = np.maximum(clean, work)
    skeleton_before = extract_skeleton(clean)
    spur, spur_removed = prune_skeleton_spurs(skeleton_before, min_branch_length=gcfg.min_branch_length_px, iterations=gcfg.prune_iterations, clean_mask=clean, support_radius=gcfg.branch_support_radius_px, hard_spur_length=gcfg.hard_spur_length_px, legitimate_branch_angle=gcfg.legitimate_branch_angle_deg, legitimate_branch_mask_support=gcfg.legitimate_branch_mask_support, legitimate_branch_min_fraction=gcfg.legitimate_branch_min_fraction)
    unsupported, unsupported_removed = prune_unsupported_branches(spur, clean, max_branch_length=gcfg.max_unsupported_branch_length_px, angle_tolerance_deg=gcfg.unsupported_branch_angle_deg, support_radius=gcfg.branch_support_radius_px)
    internal, internal_removed = prune_tiny_internal_branches(unsupported, clean, max_branch_length=gcfg.max_internal_branch_length_px, min_mask_support=gcfg.internal_branch_mask_support, support_radius=gcfg.branch_support_radius_px)
    component_clean, component_removed = _remove_small_skeleton_components(internal, min_size=gcfg.min_skeleton_component_px, min_road_like_pixels=max(10, gcfg.min_skeleton_component_px // 2), min_road_like_span=gcfg.min_small_component_span_px)
    skeleton_after, gap_added = bridge_small_gaps(component_clean, clean, max_gap=gcfg.max_gap_bridge_px, angle_tolerance_deg=gcfg.bridge_angle_tolerance_deg, mask_support_ratio=gcfg.bridge_mask_support_ratio, crossing_clearance=gcfg.bridge_crossing_clearance_px)
    skeleton_after, collinear_added = bridge_collinear_dead_ends(skeleton_after, max_gap=gcfg.collinear_max_gap_px, angle_tolerance_deg=gcfg.collinear_max_angle_deg, clean_mask=clean, mask_support_ratio=gcfg.collinear_bridge_mask_support_ratio)
    stages["skeleton_before_pruning"] = skeleton_before
    stages["skeleton_after_pruning"] = skeleton_after
    geometry = extract_geometry(image, work, config=gcfg)
    topology = build_topology(geometry)

    for n, mask in stages.items():
        save_mask(mask, n)
    for a, b in zip(list(stages), list(stages)[1:]):
        color_overlay(image, stages[a], stages[b], f"transition_{a}_to_{b}")
    for n, mask in (("clean_mask", clean), ("geometry_skeleton", geometry.skeleton)):
        save_mask(mask, n)

    stage_rows = []
    previous = None
    for name, mask in stages.items():
        s = cc_stats(mask)
        row = {"stage": name, "road_pixels": s["pixels"], "components": s["components"]}
        if previous is not None:
            row.update(diff(previous, mask))
        else:
            row.update({"removed_pixels": 0, "added_pixels": s["pixels"], "after_pixels": s["pixels"]})
        stage_rows.append(row)
        previous = mask
    endpoints_before, junctions_before = _classify_pixels(skeleton_before)
    endpoints_after, junctions_after = _classify_pixels(skeleton_after)
    rejected = [c.__dict__ for c in getattr(topology, "rejected", [])]
    component_loss = {
        "raw_to_component_filter": {"removed_component_areas": removed_component_areas(raw, stages["after_component_filter"])},
        "component_to_thin_artifact_filter": {"removed_component_areas": removed_component_areas(stages["after_component_filter"], stages["after_thin_artifact_filter"])},
    }
    report = {
        "image": str(IMAGE), "weights": str(WEIGHTS), "config": cfg.__dict__,
        "stages": stage_rows,
        "probability": {"min": float(prob.min()), "max": float(prob.max()), "mean": float(prob.mean()), "threshold": cfg.threshold, "pixels_at_or_above_threshold": int(raw.sum())},
        "morphology": {"bridge_count": int(bridge_count), "directional_added": diff(stages["after_elliptical_close_supported"], stages["after_directional_close_supported"]), "repaired_added_from_raw": diff(raw, work), "component_loss": component_loss},
        "skeleton": {"before_pixels": int(skeleton_before.sum()), "after_pixels": int(skeleton_after.sum()), "before_endpoints": len(endpoints_before), "before_junction_pixels": len(junctions_before), "after_endpoints": len(endpoints_after), "after_junction_pixels": len(junctions_after), "spur_removed": int(spur_removed), "unsupported_removed": int(unsupported_removed), "internal_removed": int(internal_removed), "small_component_removed": int(component_removed), "gap_added": int(gap_added), "collinear_added": int(collinear_added)},
        "geometry": {"metadata": geometry.metadata, "segments": len(geometry.segments), "endpoints": len(geometry.endpoints), "junctions": len(geometry.junctions), "segment_rejection_audit": geometry_rejection_counts(skeleton_after, gcfg)},
        "topology": {"nodes": topology.node_count(), "edges": topology.edge_count(), "components": topology.metadata.get("component_count"), "metadata": topology.metadata, "rejected_connections": rejected, "disconnected_segments": topology.disconnected_segs},
    }
    (OUT / "phase4_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "stages": stage_rows, "skeleton": report["skeleton"], "geometry": report["geometry"], "topology": {k: report["topology"][k] for k in ("nodes", "edges", "components")}}, indent=2))


def run_before_after_audit() -> None:
    """Run unchanged legacy settings and new settings into separate folders."""
    project = ROOT / "projects/proj-1797663489-b7a6ce/images"
    image_paths = sorted(project.glob("**/*_sat.jpg"))
    output_root = ROOT / "scratch/phase4_before_after"
    output_root.mkdir(parents=True, exist_ok=True)
    before_cfg = ExtractionConfig(
        use_hysteresis=False,
        use_tta=False,
        use_score_based_component_filter=False,
        use_probability_topology_support=False,
        use_adaptive_topology_bridging=False,
        use_connection_aware_pruning=False,
        bridge_before_pruning=False,
    )
    after_cfg = ExtractionConfig()
    rows = []
    for image_path in image_paths:
        case = output_root / image_path.stem
        before_dir = case / "before"
        after_dir = case / "after"
        before = extract_roads(image_path, before_dir, WEIGHTS, before_cfg)
        after = extract_roads(image_path, after_dir, WEIGHTS, after_cfg)
        before_topology = json.loads((before_dir / "topology_summary.json").read_text(encoding="utf-8"))
        after_topology = json.loads((after_dir / "topology_summary.json").read_text(encoding="utf-8"))
        rows.append({
            "image": image_path.name,
            "before": {
                "road_pixels": before["road_pixels"],
                "skeleton_pixels": before["skeleton_pixels"],
                "segments": before["segments"],
                "total_skeleton_length": before["total_length_pixels"],
                "network_components": before["topology_connected_components"],
                "edges": before["topology_edges"],
                "rejected_bridges": before_topology.get("rejected_connections", 0),
                "rejection_reasons": before_topology.get("bridge_rejection_reasons", {}),
            },
            "after": {
                "road_pixels": after["road_pixels"],
                "skeleton_pixels": after["skeleton_pixels"],
                "segments": after["segments"],
                "total_skeleton_length": after["total_length_pixels"],
                "network_components": after["topology_connected_components"],
                "edges": after["topology_edges"],
                "rejected_bridges": after_topology.get("rejected_connections", 0),
                "rejection_reasons": after_topology.get("bridge_rejection_reasons", {}),
            },
            "artifacts": {
                "before": str(before_dir),
                "after": str(after_dir),
                "overlays": [
                    str(before_dir / "overlay.png"),
                    str(before_dir / "geometry_skeleton.png"),
                    str(before_dir / "road_graph.png"),
                    str(after_dir / "overlay.png"),
                    str(after_dir / "geometry_skeleton.png"),
                    str(after_dir / "road_graph.png"),
                ],
            },
        })
        print(json.dumps(rows[-1]))
    (output_root / "before_after_report.json").write_text(
        json.dumps({"images": rows, "ground_truth_available": False}, indent=2),
        encoding="utf-8",
    )


def summarize_existing_audit() -> None:
    """Repair the comparison summary from already-generated artifacts."""
    output_root = ROOT / "scratch/phase4_before_after"
    report = json.loads((output_root / "before_after_report.json").read_text(encoding="utf-8"))
    for row in report["images"]:
        for mode in ("before", "after"):
            topo_path = Path(row["artifacts"][mode]) / "topology_summary.json"
            topo = json.loads(topo_path.read_text(encoding="utf-8"))
            row[mode]["rejected_bridges"] = topo.get("rejected_connections", 0)
            row[mode]["rejection_reasons"] = topo.get("bridge_rejection_reasons", {})
    (output_root / "before_after_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def _cached_probability_maps(image: np.ndarray, modes: list[str], cache_stem: str | None = None) -> dict[str, np.ndarray]:
    cache_dir = ROOT / "scratch/phase4_probability_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if cache_stem:
        cached = {
            mode: np.load(cache_dir / f"{cache_stem}_{mode}.npy")
            for mode in modes
            if (cache_dir / f"{cache_stem}_{mode}.npy").exists()
        }
        if len(cached) == len(modes):
            return cached
    from tensorflow import keras
    keras.backend.clear_session()
    cfg = ExtractionConfig(use_tta=False)
    model = build_light_unet(image_size=cfg.tile_size)
    model.load_weights(str(WEIGHTS))
    maps = {}
    for mode in modes:
        mode_cfg = ExtractionConfig(use_tta=mode != "none", tta_mode=mode)
        predictions = []
        for name, rotation in _tta_transforms(mode_cfg):
            frame = _apply_tta_transform(image, name, rotation)
            global_input = resize_image(frame, mode_cfg.tile_size).astype(np.float32) / 255.0
            global_pred = _predict_single_frame(model, global_input)
            global_up = cv2.resize(global_pred, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            if mode_cfg.use_multiscale and (frame.shape[0] > mode_cfg.tile_size or frame.shape[1] > mode_cfg.tile_size):
                tiled = _predict_tiled(model, frame, tile_size=mode_cfg.tile_size, stride=mode_cfg.tile_stride)
                prediction = (mode_cfg.global_weight * global_up + mode_cfg.local_weight * tiled) / (mode_cfg.global_weight + mode_cfg.local_weight)
            else:
                prediction = global_up
            predictions.append(_invert_tta_transform(prediction, name, rotation).astype(np.float32))
        maps[mode] = np.mean(np.stack(predictions), axis=0)
        if cache_stem:
            np.save(cache_dir / f"{cache_stem}_{mode}.npy", maps[mode])
    return maps


def _is_centerline_mask(path: Path) -> bool:
    """Reject accidental satellite-image copies from the GT directory."""
    try:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim == 3:
            return False
        binary_support = float(np.mean(image > 0))
        return binary_support <= 0.50
    except Exception:
        return False


def _ground_truth_for(image_path: Path) -> Path | None:
    candidates = [
        ROOT / "scratch/gt" / f"{image_path.stem}.png",
        ROOT / "scratch/gt" / f"{image_path.stem}_mask.png",
        ROOT / "scratch/gt" / f"{image_path.stem}.jpg",
        ROOT / "scratch/gt" / f"{image_path.stem}_mask.jpg",
        ROOT / "scratch/gt" / f"{image_path.stem}.jpeg",
        ROOT / "scratch/gt" / f"{image_path.stem}_mask.jpeg",
        image_path.with_name(image_path.name.replace("_sat.jpg", "_mask.png")),
        image_path.with_name(image_path.stem + "_mask.png"),
    ]
    return next((p for p in candidates if p.exists() and _is_centerline_mask(p)), None)


def _centerline_tolerance_metrics(predicted_skeleton: np.ndarray, ground_truth: np.ndarray) -> dict:
    """Score centerlines by nearest-pixel distance at 3 px and 5 px.

    Precision counts predicted skeleton pixels close to any GT pixel. Recall
    counts GT pixels close to any predicted skeleton pixel. This deliberately
    uses the skeleton rather than a repaired/widened mask.
    """
    predicted = predicted_skeleton > 0
    truth = ground_truth > 0
    predicted_length = int(np.count_nonzero(predicted))
    truth_length = int(np.count_nonzero(truth))
    result = {
        "predicted_skeleton_length_px": predicted_length,
        "gt_length_px": truth_length,
    }
    if predicted_length == 0 or truth_length == 0:
        for tolerance in (3, 5):
            result[str(tolerance)] = {
                "precision": 0.0 if predicted_length else None,
                "recall": 0.0 if truth_length else None,
                "f1": 0.0 if predicted_length and truth_length else None,
            }
        return result

    # DistanceTransform returns the distance to the nearest zero pixel. By
    # passing the inverse mask, foreground pixels measure distance to the
    # nearest centerline pixel in the other mask.
    distance_to_truth = cv2.distanceTransform((~truth).astype(np.uint8), cv2.DIST_L2, 5)
    distance_to_prediction = cv2.distanceTransform((~predicted).astype(np.uint8), cv2.DIST_L2, 5)
    for tolerance in (3, 5):
        precision = float(np.count_nonzero(predicted & (distance_to_truth <= tolerance)) / predicted_length)
        recall = float(np.count_nonzero(truth & (distance_to_prediction <= tolerance)) / truth_length)
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[str(tolerance)] = {"precision": precision, "recall": recall, "f1": f1}
    return result


def _tolerance_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict:
    """Backward-compatible alias for the centerline tolerance metric."""
    return _centerline_tolerance_metrics(prediction, ground_truth)


def _load_image_set(set_name: str) -> list[Path]:
    project = ROOT / "projects/proj-1797663489-b7a6ce/images"
    image_paths = sorted(project.glob("**/*_sat.jpg"))
    if set_name != "hard":
        return image_paths
    if not HARD_SET.exists():
        return []
    data = json.loads(HARD_SET.read_text(encoding="utf-8"))
    requested = {
        str(filename)
        for filenames in data.values()
        if isinstance(filenames, list)
        for filename in filenames
    }
    return [p for p in image_paths if p.name in requested or p.stem in requested]


def _metric_value(report: dict, tolerance: str, key: str) -> float | None:
    value = report.get("ground_truth")
    if not isinstance(value, dict):
        return None
    item = value.get(tolerance)
    if not isinstance(item, dict):
        return None
    raw = item.get(key)
    return float(raw) if isinstance(raw, (int, float)) else None


def _print_baseline_table(rows: list[dict], mean: dict) -> None:
    headers = ["image", "skeleton_px", "components", "segments", "edges", "P3", "R3", "F1_3", "P5", "R5", "F1_5"]
    print("\t".join(headers))
    for row in rows + [{"image": "MEAN", **mean}]:
        values = [
            row.get("image", ""), row.get("skeleton_length", "n/a"),
            row.get("network_components", "n/a"), row.get("segments", "n/a"),
            row.get("edges", "n/a"), row.get("precision_3", "n/a"),
            row.get("recall_3", "n/a"), row.get("f1_3", "n/a"),
            row.get("precision_5", "n/a"), row.get("recall_5", "n/a"),
            row.get("f1_5", "n/a"),
        ]
        print("\t".join(str(v) for v in values))


def _probability_bridge_metrics(
    probability: np.ndarray,
    raw_mask: np.ndarray,
    geometry,
    topology,
    high_threshold: float,
) -> dict:
    """Measure bridge/low-threshold contribution without treating widening as roads."""
    skeleton = geometry.skeleton > 0
    low_only_skeleton = skeleton & (probability < high_threshold) & (raw_mask == 0)
    new_skeleton_length = 0.0
    ys, xs = np.where(low_only_skeleton)
    if len(ys):
        new_skeleton_length = float(len(ys))

    strict = (probability >= 0.38).astype(np.uint8)
    low_candidate = ((raw_mask > 0) & (strict == 0)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(low_candidate, 8)
    isolated_components = 0
    touch_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    strict_dilated = cv2.dilate(strict, touch_kernel) > 0
    joined_components = 0
    for label in range(1, n):
        component = labels == label
        if not np.any(component & strict_dilated):
            isolated_components += 1
        elif int(stats[label, cv2.CC_STAT_AREA]) > 0:
            joined_components += 1

    diagnostics = geometry.metadata.get("probability_bridge_diagnostics", [])
    accepted = [item for item in diagnostics if item.get("accepted")]
    rejected = [item for item in diagnostics if not item.get("accepted")]
    reasons = {}
    for item in rejected:
        reason = str(item.get("reason", "unknown"))
        reasons[reason] = reasons.get(reason, 0) + 1
    added_bridge_length = float(sum(float(item.get("path_length_px", 0.0)) for item in accepted))
    return {
        "new_skeleton_length_low_only": round(new_skeleton_length, 2),
        "new_components_not_touching_strict": int(isolated_components),
        "components_joined_by_recovered_pixels": int(joined_components),
        "bridges_accepted": len(accepted),
        "bridges_rejected": len(rejected),
        "bridge_rejection_reasons": reasons,
        "added_bridge_length": round(added_bridge_length, 2),
    }


def _save_bridge_overlay(image: np.ndarray, geometry, output_path: Path) -> None:
    canvas = image.copy()
    for item in geometry.metadata.get("probability_bridge_diagnostics", []):
        if not item.get("accepted"):
            continue
        for y, x in item.get("path", []):
            if 0 <= y < canvas.shape[0] and 0 <= x < canvas.shape[1]:
                canvas[y, x] = np.array([255, 0, 255], dtype=np.uint8)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def _run_probability_case(
    image_path: Path,
    image: np.ndarray,
    probability: np.ndarray,
    cfg: ExtractionConfig,
    output_dir: Path,
    label: str,
    return_graph: bool = False,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.use_hysteresis:
        raw, hysteresis_stats = _controlled_hysteresis_mask(probability, cfg)
        _, high = cfg.hysteresis_thresholds()
        low_only = int(np.sum((raw > 0) & (probability < high)))
    else:
        raw = (probability >= cfg.threshold).astype(np.uint8)
        hysteresis_stats = {"seed_pixels": 0, "low_threshold_only_pixels": 0, "rejected_low_pixels": 0, "candidate_low_pixels": 0}
        low_only = 0
    ridge_mask, ridge_report = detect_ridge_fusion(image, probability, cfg)
    if getattr(cfg, "use_ridge_fusion", False):
        raw = np.maximum(raw, ridge_mask.astype(np.uint8))
        probability = np.maximum(probability, ridge_mask.astype(np.float32) * float(getattr(cfg, "ridge_min_prob", 0.15)))
    repaired = repair_road_mask(
        raw,
        min_object_size=cfg.min_object_size,
        closing_radius=cfg.closing_radius,
        bridge_kernel_size=cfg.bridge_kernel_size,
        probability_map=probability,
        use_score_based_filter=cfg.use_score_based_component_filter,
        confidence_threshold=cfg.component_confidence_threshold,
        neighbor_distance_px=cfg.component_neighbor_distance_px,
        min_skeleton_length_px=cfg.min_component_skeleton_length_px,
        thin_component_max_length_px=cfg.thin_component_max_length_px,
    )
    geometry = extract_geometry(
        image,
        repaired,
        config=GeometryConfig(
            min_road_area_px=cfg.min_object_size,
            collinear_max_gap_px=cfg.collinear_max_gap,
            collinear_max_angle_deg=cfg.collinear_max_angle,
            probability_map=probability,
            connection_aware_pruning=cfg.use_connection_aware_pruning,
            pruning_nearby_distance_px=cfg.component_neighbor_distance_px,
            component_confidence_threshold=cfg.component_confidence_threshold,
            bridge_before_pruning=cfg.bridge_before_pruning,
            use_prob_bridging=cfg.use_prob_bridging,
            max_bridge_gap_px=cfg.max_bridge_gap_px,
            bridge_min_mean_prob=cfg.bridge_min_mean_prob,
            bridge_max_path_ratio=cfg.bridge_max_path_ratio,
            bridge_direction_min_alignment=cfg.bridge_direction_min_alignment,
            bridge_max_direction_opposition_deg=cfg.bridge_max_direction_opposition_deg,
            bridge_min_endpoint_prob=cfg.bridge_min_endpoint_prob,
            border_margin_px=cfg.border_margin_px,
            bridge_dilation_radius_px=cfg.bridge_dilation_radius_px,
        ),
    )
    if getattr(geometry, "probability_bridge_mask", None) is not None:
        repaired = np.maximum(repaired, geometry.probability_bridge_mask.astype(np.uint8))
    if getattr(cfg, "use_ridge_fusion", False):
        repaired = np.maximum(repaired, ridge_mask.astype(np.uint8))
    topology = build_topology(
        geometry,
        repaired_mask=repaired,
        probability_map=probability if cfg.use_probability_topology_support else None,
        config=TopologyConfig(
            use_node_merge_cleanup=cfg.use_node_merge_cleanup,
            node_merge_distance_px=cfg.node_merge_distance_px,
            use_edge_cleanup=cfg.use_edge_cleanup,
            use_endpoint_snapping=cfg.use_endpoint_snapping,
            endpoint_snap_distance_px=cfg.endpoint_snap_distance_px,
        ),
    )
    score_graph_edges(
        topology.graph,
        probability_map=probability,
        repaired_mask=repaired,
        gsd_m_per_px=getattr(cfg, "gsd_m_per_px", None),
        image=image,
        config=cfg,
    )
    ridge_edge_count = mark_ridge_edges(topology.graph, ridge_mask if getattr(cfg, "use_ridge_fusion", False) else None)
    edge_filter_report = apply_edge_filter(topology.graph, config=cfg)
    save_rgb_image(image, output_dir / "original_rgb.png")
    save_mask_image(raw, output_dir / "raw_mask.png")
    save_mask_image(repaired, output_dir / "repaired_mask.png")
    save_clean_mask_image(geometry, output_dir / "geometry_clean_mask.png")
    save_skeleton_image(geometry, output_dir / "geometry_skeleton.png")
    save_overlay(image, repaired, output_dir / "mask_overlay.png")
    save_final_graph_overlay(image, topology.graph, output_dir / "road_graph.png")
    _save_bridge_overlay(image, geometry, output_dir / "probability_bridges_overlay.png")
    if getattr(cfg, "use_ridge_fusion", False):
        save_ridge_overlay(image, ridge_mask, output_dir / "ridge_recovery_overlay.png")
    gt = _ground_truth_for(image_path)
    gt_metrics = {
        "predicted_skeleton_length_px": int(np.count_nonzero(geometry.skeleton)),
        "gt_length_px": "n/a",
        "3": "n/a",
        "5": "n/a",
    }
    if gt is not None:
        gt_image = cv2.imread(str(gt), cv2.IMREAD_GRAYSCALE)
        gt_metrics = _centerline_tolerance_metrics(geometry.skeleton, gt_image)
    _, high_threshold = cfg.hysteresis_thresholds()
    result = {
        "label": label,
        "road_pixels": int(np.sum(repaired > 0)),
        "skeleton_pixels": int(geometry.metadata.get("pruned_skeleton_pixels", 0)),
        "skeleton_length": round(float(geometry.total_length()), 2),
        "network_components": int(topology.component_count()),
        "segments": int(len(geometry.segments)),
        "edges": int(topology.edge_count()),
        "nodes": int(topology.node_count()),
        "degree_histogram": _degree_histogram(topology.graph),
        "invalid_geometry_count": _invalid_geometry_count(topology.graph),
        "edge_geometry_length": _edge_geometry_length(topology.graph),
        "low_threshold_only_pixels": low_only,
        "hysteresis": hysteresis_stats,
        "rejected_bridges": int(len(topology.rejected)),
        "rejection_reasons": topology.metadata.get("bridge_rejection_reasons", {}),
        "probability_bridging": _probability_bridge_metrics(probability, raw, geometry, topology, high_threshold),
        "edge_classification": topology.graph.graph.get("edge_classification", {}),
        "edge_filter": edge_filter_report,
        "ridge_fusion": {**ridge_report, "graph_edges_marked": ridge_edge_count},
        "ground_truth": gt_metrics,
        "output_dir": str(output_dir),
    }
    if return_graph:
        result["_graph"] = topology.graph
    return result


def run_baseline_audit(set_name: str = "all") -> None:
    """Run the current default extraction settings and write the Phase 0 report."""
    image_paths = _load_image_set(set_name)
    output_root = ROOT / "scratch/baseline"
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in image_paths:
        image = read_rgb(image_path)
        probability_path = ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy"
        if probability_path.exists():
            probability = np.load(probability_path)
        else:
            probability = probability_map(image, ExtractionConfig())
        report = _run_probability_case(
            image_path, image, probability, ExtractionConfig(),
            output_root / image_path.stem, "baseline",
        )
        gt = report.get("ground_truth", {})
        rows.append({
            "image": image_path.name,
            "skeleton_length": report["skeleton_length"],
            "network_components": report["network_components"],
            "segments": report["segments"],
            "edges": report["edges"],
            "precision_3": _metric_value(report, "3", "precision") if isinstance(gt, dict) and isinstance(gt.get("3"), dict) else "n/a",
            "recall_3": _metric_value(report, "3", "recall") if isinstance(gt, dict) and isinstance(gt.get("3"), dict) else "n/a",
            "f1_3": _metric_value(report, "3", "f1") if isinstance(gt, dict) and isinstance(gt.get("3"), dict) else "n/a",
            "precision_5": _metric_value(report, "5", "precision") if isinstance(gt, dict) and isinstance(gt.get("5"), dict) else "n/a",
            "recall_5": _metric_value(report, "5", "recall") if isinstance(gt, dict) and isinstance(gt.get("5"), dict) else "n/a",
            "f1_5": _metric_value(report, "5", "f1") if isinstance(gt, dict) and isinstance(gt.get("5"), dict) else "n/a",
            "ground_truth": gt,
            "output_dir": report["output_dir"],
        })

    numeric_fields = ["skeleton_length", "network_components", "segments", "edges", "precision_3", "recall_3", "f1_3", "precision_5", "recall_5", "f1_5"]
    mean = {}
    for field in numeric_fields:
        values = [row[field] for row in rows if isinstance(row[field], (int, float))]
        mean[field] = round(float(np.mean(values)), 4) if values else "n/a"
    report = {
        "set": set_name,
        "ground_truth_directory": str(ROOT / "scratch/gt"),
        "ground_truth_available": any(isinstance(row["ground_truth"].get("3"), dict) for row in rows),
        "images": rows,
        "mean": mean,
    }
    report_path = output_root / ("baseline_hard_report.json" if set_name == "hard" else "baseline_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_baseline_table(rows, mean)
    print(f"Baseline report: {report_path}")


def run_ablation_audit() -> None:
    project = ROOT / "projects/proj-1797663489-b7a6ce/images"
    image_paths = sorted(project.glob("**/*_sat.jpg"))
    output_root = ROOT / "scratch/phase4_ablation_core"
    output_root.mkdir(parents=True, exist_ok=True)
    modes = ["none", "flips", "full"]
    reports = []
    for image_index, image_path in enumerate(image_paths):
        image = read_rgb(image_path)
        probabilities = _cached_probability_maps(image, modes, image_path.stem)
        image_report = {"image": image_path.name, "configs": []}
        for mode in modes:
            for name, hysteresis, preset in (
                ("single_038", False, "balanced"),
                ("hysteresis_high_recall", True, "high_recall"),
            ):
                cfg = ExtractionConfig(
                    use_tta=mode != "none",
                    tta_mode=mode,
                    use_hysteresis=hysteresis,
                    hysteresis_preset=preset,
                )
                out = output_root / image_path.stem / f"{name}_{mode}"
                image_report["configs"].append(_run_probability_case(image_path, image, probabilities[mode], cfg, out, f"{name}_{mode}"))
        # One-parameter-at-a-time grid on the no-TTA probability map. The
        # full core ablation covers every image; the grid is run on the
        # representative first audit image to avoid an impractical O(N^2)
        # topology sweep over every generated segment for every setting.
        grid = []
        base = {"low": 0.26, "high": 0.48, "grow": 20}
        variants = [("base", base["low"], base["high"], base["grow"])]
        variants += [(f"low_{v:.2f}", v, base["high"], base["grow"]) for v in (0.28, 0.30, 0.33)]
        variants += [(f"high_{v:.2f}", base["low"], v, base["grow"]) for v in (0.45, 0.50, 0.55)]
        variants += [(f"grow_{v}", base["low"], base["high"], v) for v in (10, 20, 30)]
        if False and image_index == 0:
            grid_root = ROOT / "scratch/phase4_grid"
            for name, low, high, grow in variants:
                cfg = ExtractionConfig(
                    use_tta=False,
                    tta_mode="none",
                    use_hysteresis=True,
                    hysteresis_preset="custom",
                    hysteresis_low_threshold=low,
                    hysteresis_high_threshold=high,
                    max_grow_distance_px=grow,
                )
                out = grid_root / image_path.stem / name
                grid.append(_run_probability_case(image_path, image, probabilities["none"], cfg, out, name))
        image_report["grid"] = grid
        reports.append(image_report)
        print(json.dumps(image_report))
    report = {"ground_truth_available": any(_ground_truth_for(p) for p in image_paths), "images": reports}
    (output_root / "ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_probability_bridging_audit() -> None:
    """Compare strict, current-default, and high-recall masks with bridges."""
    project = ROOT / "projects/proj-1797663489-b7a6ce/images"
    image_paths = sorted(project.glob("**/*_sat.jpg"))
    output_root = ROOT / "scratch/phase5_prob_bridging"
    output_root.mkdir(parents=True, exist_ok=True)
    cases = [
        ("legacy_default", True, "conservative", False),
        ("prob_default", True, "conservative", True),
        ("high_recall_prob", True, "high_recall", True),
    ]
    report = {"ground_truth_available": any(_ground_truth_for(p) for p in image_paths), "images": []}
    for image_path in image_paths:
        image = read_rgb(image_path)
        probability = np.load(ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy")
        image_report = {"image": image_path.name, "cases": []}
        for label, use_hysteresis, preset, use_prob_bridging in cases:
            cfg = ExtractionConfig(
                use_tta=False,
                tta_mode="none",
                use_hysteresis=use_hysteresis,
                hysteresis_preset=preset,
                use_prob_bridging=use_prob_bridging,
            )
            out = output_root / image_path.stem / label
            image_report["cases"].append(_run_probability_case(image_path, image, probability, cfg, out, label))
        report["images"].append(image_report)
        print(json.dumps(image_report))
    (output_root / "probability_bridging_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def _degree_histogram(graph) -> dict[str, int]:
    return {str(degree): int(sum(1 for _, value in graph.degree() if value == degree)) for degree in sorted(set(dict(graph.degree()).values()))}


def _invalid_geometry_count(graph) -> int:
    invalid = 0
    for u, v, data in graph.edges(data=True):
        try:
            points = json.loads(data.get("pixels", "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            points = []
        if len(points) < 2 or len({tuple(point) for point in points if isinstance(point, (list, tuple))}) < 2:
            invalid += 1
    return invalid


def _edge_geometry_length(graph) -> float:
    total = 0.0
    for u, v, data in graph.edges(data=True):
        try:
            points = json.loads(data.get("pixels", "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            points = []
        if len(points) < 2:
            points = [[graph.nodes[u].get("x", 0), graph.nodes[u].get("y", 0)], [graph.nodes[v].get("x", 0), graph.nodes[v].get("y", 0)]]
        total += sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    return round(total, 4)


def _edge_matches_gt(data: dict, gt_distance: np.ndarray, tolerance: float = 3.0) -> bool:
    try:
        points = json.loads(data.get("pixels", "[]"))
    except (TypeError, ValueError, json.JSONDecodeError):
        points = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x, y = int(round(point[0])), int(round(point[1]))
        if 0 <= y < gt_distance.shape[0] and 0 <= x < gt_distance.shape[1] and gt_distance[y, x] <= tolerance:
            return True
    return False


def _edge_score_rows(graph, gt_image: np.ndarray | None = None) -> list[dict]:
    gt_distance = None
    if gt_image is not None:
        gt_distance = cv2.distanceTransform((gt_image <= 0).astype(np.uint8), cv2.DIST_L2, 5)
    fields = ["length_px", "length_m", "mean_prob", "min_prob", "straightness", "width_mean", "width_std", "is_bridge", "ridge_score", "building_outline_score", "low_class_confidence", "road_confidence", "edge_filter_flagged", "edge_filter_reason", "ridge_recovered", "edge_source"]
    rows = []
    for source, target, data in graph.edges(data=True):
        row = {"source_node": int(source), "target": int(target)}
        row.update({field: data.get("source") if field == "edge_source" else data.get(field) for field in fields})
        row["matches_gt"] = _edge_matches_gt(data, gt_distance) if gt_distance is not None else "n/a"
        rows.append(row)
    return rows


def _auc(labels: list[bool], values: list[float]) -> float | None:
    pairs = [(float(value), bool(label)) for label, value in zip(labels, values) if value is not None and np.isfinite(value)]
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if positives == 0 or negatives == 0:
        return None
    pairs.sort(key=lambda item: item[0])
    rank_sum = sum(index for index, (_, label) in enumerate(pairs, start=1) if label)
    return round((rank_sum - positives * (positives + 1) / 2) / (positives * negatives), 6)


def _edge_feature_summary(rows: list[dict]) -> dict:
    features = ["length_px", "length_m", "mean_prob", "min_prob", "straightness", "width_mean", "width_std"]
    summary = {}
    best = None
    for feature in features:
        matching = [float(row[feature]) for row in rows if row["matches_gt"] is True and row.get(feature) is not None]
        nonmatching = [float(row[feature]) for row in rows if row["matches_gt"] is False and row.get(feature) is not None]
        if not matching or not nonmatching:
            continue
        labels = [True] * len(matching) + [False] * len(nonmatching)
        values = matching + nonmatching
        auc = _auc(labels, values)
        separation = max(auc, 1.0 - auc) if auc is not None else None
        summary[feature] = {
            "matching_mean": round(float(np.mean(matching)), 6),
            "nonmatching_mean": round(float(np.mean(nonmatching)), 6),
            "auc": auc,
            "separation": round(float(separation), 6) if separation is not None else None,
        }
        if separation is not None and (best is None or separation > best["separation"]):
            best = {"feature": feature, "separation": round(float(separation), 6), "auc": auc}
    return {"features": summary, "best_feature": best}


def run_edge_score_audit() -> None:
    """Write additive edge-score CSVs without changing extraction behavior."""
    image_paths = _load_image_set("all")
    output_root = ROOT / "scratch/edge_scores"
    output_root.mkdir(parents=True, exist_ok=True)
    image_reports = []
    for image_path in image_paths:
        image = read_rgb(image_path)
        probability_path = ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy"
        probability = np.load(probability_path) if probability_path.exists() else probability_map(image, ExtractionConfig())
        result = _run_probability_case(
            image_path,
            image,
            probability,
            ExtractionConfig(),
            output_root / image_path.stem,
            "edge_scores",
            return_graph=True,
        )
        graph = result.pop("_graph")
        gt_path = _ground_truth_for(image_path)
        gt_image = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path is not None else None
        rows = _edge_score_rows(graph, gt_image)
        csv_path = output_root / f"{image_path.stem}.csv"
        columns = ["source_node", "target", "length_px", "length_m", "mean_prob", "min_prob", "straightness", "width_mean", "width_std", "is_bridge", "ridge_score", "building_outline_score", "low_class_confidence", "road_confidence", "edge_filter_flagged", "edge_filter_reason", "ridge_recovered", "edge_source", "matches_gt"]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        image_report = {
            "image": image_path.name,
            "csv": str(csv_path),
            "edge_count": len(rows),
            "ground_truth": str(gt_path) if gt_path is not None else "n/a",
            "feature_summary": _edge_feature_summary(rows) if gt_image is not None else "n/a",
        }
        image_reports.append(image_report)
        print(json.dumps(image_report))
    report_path = output_root / "edge_score_report.json"
    report_path.write_text(json.dumps({"images": image_reports}, indent=2), encoding="utf-8")
    print(f"Edge score report: {report_path}")


def _graph_skeleton(graph, shape: tuple[int, int]) -> np.ndarray:
    skeleton = np.zeros(shape, dtype=np.uint8)
    for _, _, data in graph.edges(data=True):
        try:
            points = json.loads(data.get("pixels", "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            points = []
        for point in points:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                x, y = int(round(point[0])), int(round(point[1]))
                if 0 <= y < shape[0] and 0 <= x < shape[1]:
                    skeleton[y, x] = 1
    return skeleton


def _save_removed_edge_overlay(image: np.ndarray, removed_edges: list[dict], output_path: Path) -> None:
    canvas = image.copy()
    for data in removed_edges:
        try:
            points = json.loads(data.get("pixels", "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            points = []
        for point in points:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                x, y = int(round(point[0])), int(round(point[1]))
                if 0 <= y < canvas.shape[0] and 0 <= x < canvas.shape[1]:
                    canvas[y, x] = np.array([255, 0, 0], dtype=np.uint8)
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def run_false_positive_audit() -> None:
    """Evaluate reversible edge flags/removal and save red removed-edge overlays."""
    image_paths = _load_image_set("all")
    output_root = ROOT / "scratch/phase5_false_positive"
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in image_paths:
        image = read_rgb(image_path)
        probability_path = ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy"
        probability = np.load(probability_path) if probability_path.exists() else probability_map(image, ExtractionConfig())
        base = _run_probability_case(
            image_path, image, probability,
            ExtractionConfig(use_tta=False, tta_mode="none", edge_filter_mode="off"),
            output_root / image_path.stem / "base", "base", return_graph=True,
        )
        base_graph = base.pop("_graph")
        for mode in ("off", "flag", "remove"):
            thresholds = (0.25, 0.30, 0.35) if mode == "remove" else (0.30,)
            for threshold in thresholds:
                label = f"{mode}_{threshold:.2f}"
                output_dir = output_root / image_path.stem / label
                output_dir.mkdir(parents=True, exist_ok=True)
                graph = base_graph.copy()
                for _, _, data in graph.edges(data=True):
                    data["edge_filter_flagged"] = bool(float(data.get("road_confidence", 0.0)) < threshold)
                    data["edge_filter_reason"] = "below_min_edge_confidence" if data["edge_filter_flagged"] else ""
                if mode == "off":
                    filter_report = {"mode": mode, "removed": 0, "kept_for_connectivity": 0, "removed_edges": []}
                else:
                    filter_report = apply_edge_filter(graph, config=ExtractionConfig(edge_filter_mode=mode, min_edge_confidence=threshold))
                _save_removed_edge_overlay(image, filter_report.get("removed_edges", []), output_dir / "removed_edges_overlay.png")
                gt_path = _ground_truth_for(image_path)
                gt_image = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) if gt_path is not None else None
                if gt_image is not None:
                    metrics = _centerline_tolerance_metrics(_graph_skeleton(graph, image.shape[:2]), gt_image)
                else:
                    metrics = {"predicted_skeleton_length_px": int(sum(len(json.loads(data.get("pixels", "[]"))) for _, _, data in graph.edges(data=True))), "gt_length_px": "n/a", "3": "n/a", "5": "n/a"}
                rows.append({
                    "image": image_path.name,
                    "mode": mode,
                    "min_edge_confidence": threshold,
                    "skeleton_length": round(_edge_geometry_length(graph), 2),
                    "network_components": int(nx.number_connected_components(graph)) if graph.number_of_nodes() else 0,
                    "segments": int(graph.number_of_edges()),
                    "flagged": int(sum(1 for _, _, data in graph.edges(data=True) if data.get("edge_filter_flagged"))),
                    "railway_like": int(sum(1 for _, _, data in base_graph.edges(data=True) if data.get("low_class_confidence"))),
                    "removed": int(filter_report.get("removed", 0)),
                    "kept_for_connectivity": int(filter_report.get("kept_for_connectivity", 0)),
                    "ground_truth": metrics,
                    "overlay": str(output_dir / "removed_edges_overlay.png"),
                })
        print(f"False-positive audit complete: {image_path.name}")
    report_path = output_root / "false_positive_report.json"
    report_path.write_text(json.dumps({"images": rows, "ground_truth_available": any(row["ground_truth"].get("3") != "n/a" for row in rows)}, indent=2), encoding="utf-8")
    print(f"False-positive report: {report_path}")


def run_ridge_fusion_audit() -> None:
    """Compare disabled/enabled classical ridge recovery on all audit images."""
    image_paths = _load_image_set("all")
    output_root = ROOT / "scratch/phase6_ridge_fusion"
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in image_paths:
        image = read_rgb(image_path)
        probability_path = ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy"
        probability = np.load(probability_path) if probability_path.exists() else probability_map(image, ExtractionConfig())
        for enabled in (False, True):
            cfg = ExtractionConfig(
                use_tta=False,
                tta_mode="none",
                use_ridge_fusion=enabled,
                edge_filter_mode="off",
            )
            label = "ridge_on" if enabled else "ridge_off"
            result = _run_probability_case(
                image_path, image, probability, cfg,
                output_root / image_path.stem / label, label,
            )
            gt = result.get("ground_truth", {})
            ridge = result.get("ridge_fusion", {})
            rows.append({
                "image": image_path.name,
                "ridge_fusion": enabled,
                "skeleton_length": result["skeleton_length"],
                "network_components": result["network_components"],
                "segments": result["segments"],
                "recovered_candidates": int(ridge.get("accepted", 0)) if enabled else 0,
                "recovered_length_px": int(ridge.get("accepted_length_px", 0)) if enabled else 0,
                "graph_edges_marked_ridge": int(ridge.get("graph_edges_marked", 0)) if enabled else 0,
                "precision_3": _metric_value(result, "3", "precision") if isinstance(gt.get("3"), dict) else "n/a",
                "recall_3": _metric_value(result, "3", "recall") if isinstance(gt.get("3"), dict) else "n/a",
                "f1_3": _metric_value(result, "3", "f1") if isinstance(gt.get("3"), dict) else "n/a",
                "precision_5": _metric_value(result, "5", "precision") if isinstance(gt.get("5"), dict) else "n/a",
                "recall_5": _metric_value(result, "5", "recall") if isinstance(gt.get("5"), dict) else "n/a",
                "f1_5": _metric_value(result, "5", "f1") if isinstance(gt.get("5"), dict) else "n/a",
                "ridge_diagnostics": ridge,
                "review_overlay": str(Path(result["output_dir"]) / "ridge_recovery_overlay.png") if enabled else "n/a",
            })
        print(f"Ridge fusion audit complete: {image_path.name}")
    report_path = output_root / "ridge_fusion_report.json"
    report_path.write_text(json.dumps({
        "ground_truth_available": any(row["f1_3"] != "n/a" for row in rows),
        "recommendation": "experimental_off_until_ground_truth_validation",
        "images": rows,
    }, indent=2), encoding="utf-8")
    print(f"Ridge fusion report: {report_path}")


def run_final_ablation() -> None:
    """Run baseline, individual phases, and combined settings on all/hard sets."""
    output_root = ROOT / "scratch/final_ablation"
    output_root.mkdir(parents=True, exist_ok=True)
    cases = {
        "baseline_phase0": ExtractionConfig.legacy(),
        "phase3_bridging": ExtractionConfig.legacy(use_prob_bridging=True),
        "phase4_scoring": ExtractionConfig.legacy(),
        "phase5_edge_flagging": ExtractionConfig.legacy(use_prob_bridging=True, edge_filter_mode="flag"),
        "phase6_ridge": ExtractionConfig.legacy(use_ridge_fusion=True),
        "all_phases": ExtractionConfig(
            hysteresis_preset="high_recall",
            use_hysteresis=True,
            use_prob_bridging=True,
            edge_filter_mode="flag",
            use_ridge_fusion=True,
        ),
    }
    all_rows = []
    for set_name in ("all", "hard"):
        image_paths = _load_image_set(set_name)
        set_rows = []
        for image_path in image_paths:
            image = read_rgb(image_path)
            probability_path = ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy"
            probability = np.load(probability_path) if probability_path.exists() else probability_map(image, ExtractionConfig())
            for label, cfg in cases.items():
                result = _run_probability_case(
                    image_path, image, probability, cfg,
                    output_root / set_name / image_path.stem / label, label,
                )
                gt = result.get("ground_truth", {})
                bridges = result.get("probability_bridging", {})
                edge_filter = result.get("edge_filter", {})
                row = {
                    "set": set_name,
                    "image": image_path.name,
                    "case": label,
                    "skeleton_length": result["skeleton_length"],
                    "network_components": result["network_components"],
                    "segments": result["segments"],
                    "nodes": result["nodes"],
                    "edges": result["edges"],
                    "bridges_accepted": bridges.get("bridges_accepted", 0),
                    "edges_removed": edge_filter.get("removed", 0),
                    "edges_flagged": result.get("edge_classification", {}).get("flagged", 0),
                    "precision_3": _metric_value(result, "3", "precision") if isinstance(gt.get("3"), dict) else "n/a",
                    "recall_3": _metric_value(result, "3", "recall") if isinstance(gt.get("3"), dict) else "n/a",
                    "f1_3": _metric_value(result, "3", "f1") if isinstance(gt.get("3"), dict) else "n/a",
                    "precision_5": _metric_value(result, "5", "precision") if isinstance(gt.get("5"), dict) else "n/a",
                    "recall_5": _metric_value(result, "5", "recall") if isinstance(gt.get("5"), dict) else "n/a",
                    "f1_5": _metric_value(result, "5", "f1") if isinstance(gt.get("5"), dict) else "n/a",
                }
                set_rows.append(row)
        all_rows.extend(set_rows)
        (output_root / f"{set_name}_ablation.json").write_text(json.dumps({"set": set_name, "rows": set_rows}, indent=2), encoding="utf-8")
    columns = ["set", "image", "case", "skeleton_length", "network_components", "segments", "nodes", "edges", "bridges_accepted", "edges_removed", "edges_flagged", "precision_3", "recall_3", "f1_3", "precision_5", "recall_5", "f1_5"]
    with (output_root / "final_ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)
    (output_root / "final_ablation.json").write_text(json.dumps({"rows": all_rows, "ground_truth_available": any(row["f1_3"] != "n/a" for row in all_rows)}, indent=2), encoding="utf-8")
    print(f"Final ablation report: {output_root / 'final_ablation.csv'}")


def run_graph_cleanup_audit() -> None:
    """Compare legacy graph construction with Phase 2 cleanup on all images."""
    image_paths = _load_image_set("all")
    output_root = ROOT / "scratch/phase2_graph_cleanup"
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in image_paths:
        image = read_rgb(image_path)
        probability = np.load(ROOT / "scratch/phase4_probability_cache" / f"{image_path.stem}_none.npy")
        cases = {}
        for label, enabled in (("before", False), ("after", True)):
            cfg = ExtractionConfig(
                use_tta=False,
                tta_mode="none",
                use_node_merge_cleanup=enabled,
                use_edge_cleanup=enabled,
                use_endpoint_snapping=False,
            )
            result = _run_probability_case(
                image_path, image, probability, cfg,
                output_root / image_path.stem / label, label,
            )
            cases[label] = {
                "nodes": result["nodes"],
                "edges": result["edges"],
                "degree_histogram": result["degree_histogram"],
                "skeleton_length": result["skeleton_length"],
                "components": result["network_components"],
                "invalid_geometry_count": result["invalid_geometry_count"],
                "edge_geometry_length": result["edge_geometry_length"],
                "output_dir": result["output_dir"],
            }
        rows.append({"image": image_path.name, **cases})
        print(json.dumps(rows[-1]))

    mean = {}
    for label in ("before", "after"):
        for key in ("nodes", "edges", "skeleton_length", "components", "invalid_geometry_count"):
            values = [row[label][key] for row in rows]
            mean[f"{label}_{key}"] = round(float(np.mean(values)), 4)
        edge_lengths = [row[label]["edge_geometry_length"] for row in rows]
        mean[f"{label}_edge_geometry_length"] = round(float(np.mean(edge_lengths)), 4)
    for row in rows:
        before_length = row["before"]["edge_geometry_length"]
        after_length = row["after"]["edge_geometry_length"]
        row["edge_geometry_length_change_pct"] = round(
            100.0 * abs(after_length - before_length) / max(before_length, 1e-9), 4
        )
    report = {"images": rows, "mean": mean, "endpoint_snapping_default": False}
    report_path = output_root / "graph_cleanup_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Graph cleanup report: {report_path}")


if __name__ == "__main__":
    main()
