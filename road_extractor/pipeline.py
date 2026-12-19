from pathlib import Path
import json
import logging
import os

import cv2
import numpy as np

from road_extractor.config import ExtractionConfig
from road_extractor.data import read_rgb, resize_image
from road_extractor.geometry import (
    GeometryConfig,
    extract_geometry,
    extract_skeleton,
    save_clean_mask_image,
    save_geometry_diagnostic,
    save_geometry_json,
    save_skeleton_image,
)
from road_extractor.graph import export_geojson, export_graphml
from road_extractor.georef import georef_to_dict, resolve_georeference
from road_extractor.postprocess import classical_road_candidate_mask, repair_road_mask
from road_extractor.ridge import detect_ridge_fusion, mark_ridge_edges, save_ridge_overlay
from road_extractor.topology import TopologyConfig, apply_edge_classifier, apply_edge_filter, build_topology, save_topology_json, score_graph_edges
from road_extractor.visualize import (
    save_final_graph_overlay,
    save_mask,
    save_overlay,
    save_rgb_image,
    save_topology_overlay,
)


logger = logging.getLogger(__name__)

# Optional connectivity refinement feature flag (disabled by default).
# Override without editing source code via env var:
#   ENABLE_CONNECTIVITY_REFINEMENT=1
ENABLE_CONNECTIVITY_REFINEMENT = False


def _is_connectivity_refinement_enabled(config: ExtractionConfig) -> bool:
    env_val = os.getenv("ENABLE_CONNECTIVITY_REFINEMENT")
    if env_val is not None:
        return env_val.strip().lower() in {"1", "true", "yes", "on"}
    return bool(getattr(config, "enable_connectivity_refinement", ENABLE_CONNECTIVITY_REFINEMENT))


def _write_stage_progress(path: str | Path, stage: str) -> None:
    """Write a machine-readable pipeline stage for the analysis UI."""
    try:
        Path(path).write_text(f"stage:{stage}\n", encoding="utf-8")
    except OSError:
        pass


def _prepare_graph_exports(topology, geometry) -> None:
    """Attach Geometry paths to the Topology graph for the existing exporters."""
    if topology.graph is None:
        return

    segments = {segment.segment_id: segment for segment in geometry.segments}
    for source, target, data in topology.graph.edges(data=True):
        segment = segments.get(data.get("segment_id"))
        if segment is None:
            # Generate interpolated straight-line pixel path for bridge edges
            src_node = topology.graph.nodes.get(source, {})
            dst_node = topology.graph.nodes.get(target, {})
            if "x" in src_node and "y" in src_node and "x" in dst_node and "y" in dst_node:
                x0, y0 = int(src_node["x"]), int(src_node["y"])
                x1, y1 = int(dst_node["x"]), int(dst_node["y"])
                num_pts = max(abs(x1 - x0), abs(y1 - y0), 1) + 1
                xs = np.linspace(x0, x1, num_pts).round().astype(int)
                ys = np.linspace(y0, y1, num_pts).round().astype(int)
                data["pixels"] = json.dumps([[int(x), int(y)] for x, y in zip(xs, ys)])
            elif "pixels" not in data:
                data["pixels"] = json.dumps([])
            data["length"] = int(round(float(data.get("length_pixels", 0.0))))
            continue
        data["pixels"] = json.dumps(
            [[int(x), int(y)] for y, x in segment.pixel_path]
        )
        data["length"] = int(round(float(segment.length_pixels)))
        data["is_bridge"] = bool(getattr(segment, "is_bridge", False))


def _predict_single_frame(model, image_norm: np.ndarray) -> np.ndarray:
    """Run fast single-pass prediction on a normalized frame."""
    return model.predict(image_norm[None, ...], verbose=0)[0, :, :, 0]


def _predict_tiled(
    model,
    image_rgb: np.ndarray,
    tile_size: int = 256,
    stride: int = 128,
    batch_size: int = 16,
    progress_file_path: str | None = None,
) -> np.ndarray:
    """
    High-speed batched tiled inference at native resolution.
    Applies 2D Hann window blending to eliminate seam artifacts.
    """
    import gc
    h, w = image_rgb.shape[:2]

    # Handle edge case where image is smaller than tile_size
    if h <= tile_size and w <= tile_size:
        resized = cv2.resize(image_rgb, (tile_size, tile_size)).astype(np.float32) / 255.0
        pred = _predict_single_frame(model, resized)
        return cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

    prob_map = np.zeros((h, w), dtype=np.float32)
    weight_map = np.zeros((h, w), dtype=np.float32)

    # 2D Hann weighting window for smooth edge tapering
    w_hann = np.hanning(tile_size)
    window = np.outer(w_hann, w_hann)
    window = np.maximum(window, 1e-4)

    # Compute step coordinates ensuring full image coverage
    ys = list(range(0, max(1, h - tile_size + 1), stride))
    if (h - tile_size) > 0 and (h - tile_size) % stride != 0:
        ys.append(h - tile_size)
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if (w - tile_size) > 0 and (w - tile_size) % stride != 0:
        xs.append(w - tile_size)

    all_coords = []
    for y in ys:
        for x in xs:
            all_coords.append((y, x))

    total_tiles = len(all_coords)

    # Process in optimized mini-batches
    for idx in range(0, total_tiles, batch_size):
        batch_coords = all_coords[idx : idx + batch_size]
        patches = []
        for y, x in batch_coords:
            patch = image_rgb[y:y+tile_size, x:x+tile_size]
            if patch.shape[0] < tile_size or patch.shape[1] < tile_size:
                patch = cv2.resize(patch, (tile_size, tile_size))
            patches.append(patch.astype(np.float32) / 255.0)

        patches_arr = np.array(patches)

        # Direct batched model inference
        preds = model.predict(patches_arr, batch_size=len(patches), verbose=0)[:, :, :, 0]

        # Accumulate into global probability and weight maps
        for (y, x), pred in zip(batch_coords, preds):
            h_eff = min(tile_size, h - y)
            w_eff = min(tile_size, w - x)
            prob_map[y:y+h_eff, x:x+w_eff] += pred[:h_eff, :w_eff] * window[:h_eff, :w_eff]
            weight_map[y:y+h_eff, x:x+w_eff] += window[:h_eff, :w_eff]

        current_count = min(idx + batch_size, total_tiles)
        prog_msg = f"Processing tile {current_count} / {total_tiles}"
        print(prog_msg)
        if progress_file_path:
            try:
                with open(progress_file_path, 'w') as pf:
                    pf.write(prog_msg + "\n")
            except:
                pass

        del patches_arr, preds
        gc.collect()

    return prob_map / np.maximum(weight_map, 1e-6)


def _tta_transforms(config: ExtractionConfig) -> list[tuple[str, int]]:
    """Return transform names and rotation counts for the configured TTA."""
    if not getattr(config, "use_tta", False) or getattr(config, "tta_mode", "full") == "none":
        return [("identity", 0)]
    if getattr(config, "tta_mode", "full") == "flips":
        return [("identity", 0), ("hflip", 0), ("vflip", 0)]
    return [("identity", 0), ("hflip", 0), ("vflip", 0)] + [
        (f"rot{rotation}", rotation) for rotation in (1, 2, 3)
    ] + [
        (f"rot{rotation}_hflip", rotation) for rotation in (1, 2, 3)
    ]


def _apply_tta_transform(image: np.ndarray, name: str, rotation: int) -> np.ndarray:
    frame = np.rot90(image, rotation)
    if name.endswith("hflip") or name == "hflip":
        frame = np.flip(frame, axis=1)
    elif name == "vflip":
        frame = np.flip(frame, axis=0)
    return np.ascontiguousarray(frame)


def _invert_tta_transform(prediction: np.ndarray, name: str, rotation: int) -> np.ndarray:
    frame = prediction
    if name.endswith("hflip") or name == "hflip":
        frame = np.flip(frame, axis=1)
    elif name == "vflip":
        frame = np.flip(frame, axis=0)
    return np.rot90(frame, -rotation)


def _component_skeleton_length(component: np.ndarray) -> float:
    try:
        from skimage.morphology import skeletonize
        return float(np.count_nonzero(skeletonize(component > 0)))
    except ImportError:
        return float(np.count_nonzero(component))


def _controlled_hysteresis_mask(
    probability: np.ndarray,
    config: ExtractionConfig,
) -> tuple[np.ndarray, dict[str, int]]:
    """Grow low-confidence candidates only from validated high-confidence seeds."""
    low_threshold, high_threshold = config.hysteresis_thresholds()
    high = probability >= high_threshold
    low = probability >= low_threshold

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        high.astype(np.uint8), connectivity=8
    )
    seeds = np.zeros_like(high, dtype=bool)
    seed_labels = set()
    for label in range(1, num_labels):
        component = labels == label
        if int(stats[label, cv2.CC_STAT_AREA]) < config.min_seed_size_px:
            continue
        if _component_skeleton_length(component) < config.min_seed_skeleton_length_px:
            continue
        seeds[component] = True
        seed_labels.add(label)

    seed_distance = cv2.distanceTransform((~seeds).astype(np.uint8), cv2.DIST_L2, 5)
    candidate = low & ~seeds & (seed_distance <= float(config.max_grow_distance_px))
    candidate_labels_count, candidate_labels, candidate_stats, _ = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8
    )
    accepted = seeds.copy()
    accepted_low = 0
    rejected_low = 0
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * int(config.low_component_isolation_distance_px) + 1,
         2 * int(config.low_component_isolation_distance_px) + 1),
    )
    for label in range(1, candidate_labels_count):
        component = candidate_labels == label
        area = int(candidate_stats[label, cv2.CC_STAT_AREA])
        skeleton_length = _component_skeleton_length(component)
        ys, xs = np.where(component)
        if len(xs) == 0:
            continue
        major = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        minor = max(1, min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
        elongation = major / minor
        width_estimate = area / max(skeleton_length, 1.0)
        nearby_seed_labels = np.unique(labels[cv2.dilate(component.astype(np.uint8), kernel) > 0])
        nearby_seed_labels = [int(v) for v in nearby_seed_labels if int(v) in seed_labels]
        bridges_two_seeds = len(set(nearby_seed_labels)) >= 2
        isolated = len(nearby_seed_labels) == 0
        shape_supported = (
            skeleton_length >= config.low_component_min_skeleton_length_px
            or elongation >= config.low_component_min_elongation
        ) and width_estimate <= config.low_component_max_width_px
        keep = bridges_two_seeds or shape_supported or not isolated
        if keep:
            accepted[component] = True
            accepted_low += area
        else:
            rejected_low += area
    return accepted.astype(np.uint8), {
        "seed_pixels": int(seeds.sum()),
        "low_threshold_only_pixels": int(accepted_low),
        "rejected_low_pixels": int(rejected_low),
        "candidate_low_pixels": int(candidate.sum()),
    }


def predict_mask_with_model(
    image: np.ndarray,
    weights_path: str | Path,
    config: ExtractionConfig,
    progress_file_path: str | None = None,
    return_probability: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    from tensorflow import keras
    from road_extractor.model import build_light_unet

    original_height, original_width = image.shape[:2]

    # Clear session to prevent threading/graph memory leaks
    keras.backend.clear_session()

    model = build_light_unet(image_size=config.tile_size)
    model.load_weights(str(weights_path))

    def predict_probability(frame: np.ndarray) -> np.ndarray:
        """Run the configured global/local inference blend on one frame."""
        resized_global = resize_image(frame, config.tile_size).astype(np.float32) / 255.0
        pred_global = _predict_single_frame(model, resized_global)
        pred_global_up = cv2.resize(
            pred_global,
            (frame.shape[1], frame.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        if getattr(config, "use_multiscale", True) and (
            frame.shape[0] > config.tile_size or frame.shape[1] > config.tile_size
        ):
            pred_tiled = _predict_tiled(
                model,
                frame,
                tile_size=config.tile_size,
                stride=config.tile_stride,
                progress_file_path=progress_file_path,
            )
            gw = getattr(config, "global_weight", 0.25)
            lw = getattr(config, "local_weight", 0.75)
            return (gw * pred_global_up + lw * pred_tiled) / max(gw + lw, 1e-6)
        if getattr(config, "use_tiling", False) and (
            frame.shape[0] > config.tile_size or frame.shape[1] > config.tile_size
        ):
            return _predict_tiled(
                model,
                frame,
                tile_size=config.tile_size,
                stride=config.tile_stride,
                progress_file_path=progress_file_path,
            )
        return pred_global_up

    probability_maps = []
    for name, rotation in _tta_transforms(config):
        augmented = _apply_tta_transform(image, name, rotation)
        predicted = predict_probability(np.ascontiguousarray(augmented))
        predicted = _invert_tta_transform(predicted, name, rotation)
        probability_maps.append(predicted.astype(np.float32, copy=False))
    prediction = np.mean(np.stack(probability_maps, axis=0), axis=0)

    # Keep the configured threshold as the only decision threshold unless
    # hysteresis is explicitly enabled.  The previous implementation always
    # admitted weak connected components and could lower the strong threshold
    # based on background confidence, producing large false-positive regions.
    if getattr(config, "use_hysteresis", False):
        try:
            from skimage.filters import apply_hysteresis_threshold
            # The controlled implementation validates seeds, growth distance,
            # and shape of low-threshold additions. It preserves the standard
            # skimage hysteresis behavior when the new controls are disabled.
            mask, _ = _controlled_hysteresis_mask(prediction, config)
        except ImportError:
            high_thresh = float(getattr(config, "hysteresis_high_threshold", config.threshold))
            low_thresh = high_thresh * getattr(config, "hysteresis_low_ratio", 0.50)
            weak = (prediction >= low_thresh).astype(np.uint8)
            strong = (prediction >= high_thresh).astype(np.uint8)
            num_labels, labels = cv2.connectedComponents(weak, connectivity=8)
            mask = np.zeros_like(strong)
            for label in range(1, num_labels):
                component_mask = labels == label
                if np.any(strong[component_mask]):
                    mask[component_mask] = 1
    else:
        mask = (prediction >= config.threshold).astype(np.uint8)
    if return_probability:
        return mask, prediction
    return mask


def extract_roads(
    image_path: str | Path,
    output_dir: str | Path,
    weights_path: str | Path | None = None,
    config: ExtractionConfig | None = None,
    crs: str | None = None,
    transform: list[float] | None = None,
) -> dict[str, object]:
    config = config or ExtractionConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = read_rgb(image_path)
    georef = resolve_georeference(
        image_path,
        image.shape[1],
        image.shape[0],
        bounds=getattr(config, "georef_bounds", None),
        crs=crs or getattr(config, "georef_crs", None),
        transform=transform,
    )
    progress_path = output_dir / "progress.txt"
    _write_stage_progress(progress_path, "input")
    if weights_path:
        _write_stage_progress(progress_path, "segmentation")
        model_mask, probability_map = predict_mask_with_model(
            image,
            weights_path,
            config,
            progress_file_path=str(progress_path),
            return_probability=True,
        )
        if getattr(config, "use_classical_ensemble", False):
            classical_mask = classical_road_candidate_mask(image)
            raw_mask = cv2.bitwise_or(model_mask.astype(np.uint8), classical_mask.astype(np.uint8))
        else:
            raw_mask = model_mask
    else:
        raw_mask = classical_road_candidate_mask(image)
        probability_map = raw_mask.astype(np.float32)
    ridge_mask, ridge_report = detect_ridge_fusion(image, probability_map, config)
    if getattr(config, "use_ridge_fusion", False):
        raw_mask = np.maximum(raw_mask, ridge_mask.astype(np.uint8))
        probability_map = np.maximum(
            probability_map,
            ridge_mask.astype(np.float32) * float(getattr(config, "ridge_min_prob", 0.15)),
        )
    _write_stage_progress(progress_path, "raw_mask")

    _write_stage_progress(progress_path, "mask_repair")
    repaired_mask = repair_road_mask(
        raw_mask,
        min_object_size=config.min_object_size,
        closing_radius=config.closing_radius,
        bridge_kernel_size=config.bridge_kernel_size,
        probability_map=probability_map,
        use_score_based_filter=getattr(config, "use_score_based_component_filter", True),
        confidence_threshold=getattr(config, "component_confidence_threshold", 0.50),
        neighbor_distance_px=getattr(config, "component_neighbor_distance_px", 25),
        min_skeleton_length_px=getattr(config, "min_component_skeleton_length_px", 18.0),
        thin_component_max_length_px=getattr(config, "thin_component_max_length_px", 25.0),
    )
    _write_stage_progress(progress_path, "skeletonization")
    geometry = extract_geometry(
        image,
        repaired_mask,
        config=GeometryConfig(
            min_road_area_px=config.min_object_size,
            collinear_max_gap_px=getattr(config, "collinear_max_gap", 120.0),
            collinear_max_angle_deg=getattr(config, "collinear_max_angle", 22.0),
            probability_map=probability_map,
            connection_aware_pruning=getattr(config, "use_connection_aware_pruning", True),
            pruning_nearby_distance_px=getattr(config, "component_neighbor_distance_px", 25),
            component_confidence_threshold=getattr(config, "component_confidence_threshold", 0.50),
            bridge_before_pruning=getattr(config, "bridge_before_pruning", True),
            use_prob_bridging=getattr(config, "use_prob_bridging", True),
            max_bridge_gap_px=getattr(config, "max_bridge_gap_px", 40.0),
            bridge_min_mean_prob=getattr(config, "bridge_min_mean_prob", 0.25),
            bridge_max_path_ratio=getattr(config, "bridge_max_path_ratio", 1.30),
            bridge_direction_min_alignment=getattr(config, "bridge_direction_min_alignment", 0.10),
            bridge_max_direction_opposition_deg=getattr(config, "bridge_max_direction_opposition_deg", 120.0),
            bridge_min_endpoint_prob=getattr(config, "bridge_min_endpoint_prob", 0.20),
            border_margin_px=getattr(config, "border_margin_px", 3),
            bridge_dilation_radius_px=getattr(config, "bridge_dilation_radius_px", 1),
        ),
    )
    _write_stage_progress(progress_path, "geometry")
    # Keep the persisted repaired mask consistent with probability-guided
    # bridges. Only the newly accepted bridge pixels are merged; the legacy
    # repair output is otherwise unchanged.
    if getattr(geometry, "probability_bridge_mask", None) is not None:
        repaired_mask = np.maximum(repaired_mask, geometry.probability_bridge_mask.astype(np.uint8))
    if getattr(config, "use_ridge_fusion", False):
        repaired_mask = np.maximum(repaired_mask, ridge_mask.astype(np.uint8))
    # Optional, independently removable connectivity refinement module.
    geometry_for_topology = geometry
    refinement_result = None
    _save_refinement_artifacts = None
    if _is_connectivity_refinement_enabled(config):
        try:
            from road_extractor.connectivity_refinement import (
                refine_connectivity,
                save_refinement_artifacts,
            )
            _save_refinement_artifacts = save_refinement_artifacts
        except ImportError as exc:
            logger.warning(
                "ENABLE_CONNECTIVITY_REFINEMENT is enabled, but connectivity_refinement "
                "could not be imported (%s); falling back to original pipeline.",
                exc,
            )
        else:
            try:
                refinement_result = refine_connectivity(
                    repaired_mask=repaired_mask,
                    geometry=geometry,
                    probability_map=probability_map,
                    rgb_image=image,
                )
                geometry_for_topology = refinement_result.refined_geometry
            except Exception as exc:
                logger.warning(
                    "Connectivity refinement failed (%s); falling back to original pipeline.",
                    exc,
                    exc_info=True,
                )
                refinement_result = None
                geometry_for_topology = geometry

    topology = build_topology(
        geometry_for_topology,
        repaired_mask=repaired_mask,
        probability_map=(probability_map if getattr(config, "use_probability_topology_support", True) else None),
        config=TopologyConfig(
            probability_support_radius_px=getattr(config, "topology_probability_support_radius_px", 2),
            short_gap_px=getattr(config, "topology_short_gap_px", 15.0),
            short_gap_score=getattr(config, "topology_short_gap_score", 0.48),
            short_gap_support=getattr(config, "topology_short_gap_support", 0.35),
            use_adaptive_short_gap=getattr(config, "use_adaptive_topology_bridging", True),
            use_node_merge_cleanup=getattr(config, "use_node_merge_cleanup", True),
            node_merge_distance_px=getattr(config, "node_merge_distance_px", 4.0),
            use_edge_cleanup=getattr(config, "use_edge_cleanup", True),
            use_endpoint_snapping=getattr(config, "use_endpoint_snapping", False),
            endpoint_snap_distance_px=getattr(config, "endpoint_snap_distance_px", 3.0),
        ),
    )
    _write_stage_progress(progress_path, "topology")
    if topology.graph is not None:
        topology.graph.graph['coordinate_space'] = georef.coordinate_space
        topology.graph.graph['crs'] = georef.crs or georef.coordinate_space
        if georef.transform:
            topology.graph.graph['transform'] = json.dumps(list(georef.transform))
    _prepare_graph_exports(topology, geometry_for_topology)
    ridge_edge_count = mark_ridge_edges(topology.graph, ridge_mask if getattr(config, "use_ridge_fusion", False) else None)
    score_graph_edges(
        topology.graph,
        probability_map=probability_map,
        repaired_mask=repaired_mask,
        gsd_m_per_px=getattr(config, "gsd_m_per_px", None),
        image=image,
        config=config,
    )
    classifier_report = apply_edge_classifier(
        topology.graph,
        getattr(config, "edge_classifier_path", None),
        getattr(config, "edge_classifier_threshold", 0.50),
    )
    edge_filter_report = apply_edge_filter(topology.graph, config=config)
    topology.metadata["edge_classification"] = topology.graph.graph.get("edge_classification", {})
    topology.metadata["edge_filter"] = edge_filter_report
    if getattr(config, "use_ridge_fusion", False):
        topology.metadata["ridge_fusion"] = {**ridge_report, "graph_edges_marked": ridge_edge_count}
    if getattr(config, "edge_classifier_path", None):
        topology.metadata["edge_classifier"] = classifier_report
    _write_stage_progress(progress_path, "graph")
    raw_skeleton = extract_skeleton(geometry.clean_mask) if geometry.clean_mask is not None else np.zeros_like(repaired_mask)

    from road_extractor.confidence import score_topology
    confidence_report = score_topology(image, repaired_mask, geometry_for_topology, topology)

    save_rgb_image(image, output_dir / "original_rgb.png")
    save_mask(raw_mask, output_dir / "raw_mask.png")
    save_mask(repaired_mask, output_dir / "repaired_mask.png")
    save_clean_mask_image(geometry, output_dir / "geometry_clean_mask.png")
    save_mask(raw_skeleton, output_dir / "raw_skeleton.png")
    save_skeleton_image(geometry, output_dir / "geometry_skeleton.png")
    save_overlay(image, repaired_mask, output_dir / "overlay.png")
    save_geometry_diagnostic(image, geometry, output_dir / "geometry_diagnostic.png")
    save_topology_overlay(image, geometry_for_topology, topology, output_dir / "topology_overlay.png")
    save_final_graph_overlay(image, topology.graph, output_dir / "road_graph.png")
    if refinement_result is not None and _save_refinement_artifacts is not None:
        try:
            _save_refinement_artifacts(refinement_result, image, output_dir)
        except Exception as exc:
            logger.warning(
                "Failed to save connectivity refinement artifacts (%s).",
                exc,
                exc_info=True,
            )
    if getattr(config, "use_ridge_fusion", False):
        save_ridge_overlay(image, ridge_mask, output_dir / "ridge_recovery_overlay.png")
    save_geometry_json(geometry, output_dir / "geometry_summary.json")
    save_topology_json(topology, output_dir / "topology_summary.json")
    with open(output_dir / "confidence_summary.json", "w") as f:
        json.dump(confidence_report.to_summary(), f, indent=4)

    geojson_path = output_dir / "road_network.geojson"
    graphml_path = output_dir / "road_network.graphml"
    export_geojson(topology.graph, geojson_path, export_edge_scores=getattr(config, "export_edge_scores", False))
    export_graphml(topology.graph, graphml_path, export_edge_scores=getattr(config, "export_edge_scores", False))
    _write_stage_progress(progress_path, "complete")

    output_files = [
        "original_rgb.png",
        "raw_mask.png",
        "repaired_mask.png",
        "geometry_clean_mask.png",
        "raw_skeleton.png",
        "geometry_skeleton.png",
        "overlay.png",
        "geometry_diagnostic.png",
        "topology_overlay.png",
        "road_graph.png",
        "geometry_summary.json",
        "topology_summary.json",
        "confidence_summary.json",
        "road_network.geojson",
        "road_network.graphml",
    ]
    if getattr(config, "use_ridge_fusion", False):
        output_files.append("ridge_recovery_overlay.png")
    metadata = geometry.metadata
    topology_metadata = topology.metadata

    result = {
        "input_mask_size": metadata["input_mask_shape"],
        "road_pixels": metadata["input_road_pixels"],
        "skeleton_pixels": metadata["pruned_skeleton_pixels"],
        "connected_components": metadata["skeleton_connected_components"],
        "segments": geometry.segment_count(),
        "junctions": geometry.junction_count(),
        "endpoints": len(geometry.endpoints),
        "total_length_pixels": round(geometry.total_length(), 2),
        "gsd_m_per_px": getattr(config, "gsd_m_per_px", None),
        "total_length_meters": (
            round(geometry.total_length() * float(config.gsd_m_per_px), 2)
            if getattr(config, "gsd_m_per_px", None) is not None else None
        ),
        "georeference": georef_to_dict(georef),
        "coordinate_space": georef.coordinate_space,
        "georeferenced": georef.coordinate_space == "geographic",
        "topology_nodes": topology.node_count(),
        "topology_edges": topology.edge_count(),
        "topology_bridge_edges": topology_metadata["bridge_edges"],
        "topology_intersections": topology_metadata["intersection_count"],
        "topology_endpoints": topology_metadata["endpoint_count"],
        "topology_connected_components": topology_metadata["component_count"],
        "confidence_summary": confidence_report.to_summary(),
        "quantitative_metrics": {
            "road_pixels": int(metadata["input_road_pixels"]),
            "skeleton_pixels": int(metadata["pruned_skeleton_pixels"]),
            "connected_components": int(topology_metadata["component_count"]),
            "endpoints": int(topology_metadata["endpoint_count"]),
            "junctions_intersections": int(topology_metadata["intersection_count"]),
            "edges": int(topology.edge_count()),
            "suspicious_disconnected_segments": int(len(topology.disconnected_segs)),
            "total_centerline_length": round(float(geometry.total_length()), 2),
        },
        "geojson_path": str(geojson_path),
        "graphml_path": str(graphml_path),
        "suspicious_disconnected_segments": topology.disconnected_segs,
        "major_geometric_changes": {
            "dead_end_spur_pixels_removed": metadata["dead_end_spur_pixels_removed"],
            "small_component_pixels_removed": metadata["small_component_pixels_removed"],
            "small_gaps_bridged": metadata["small_gaps_bridged"],
            "junction_pixels_collapsed_to_junctions": [
                metadata["junction_pixel_count"],
                metadata["junction_count"],
            ],
        },
        "output_files": [str(output_dir / name) for name in output_files],
        "output_dir": str(output_dir),
    }
    if getattr(config, "use_ridge_fusion", False):
        result["ridge_fusion"] = {**ridge_report, "graph_edges_marked": ridge_edge_count}
    return result
