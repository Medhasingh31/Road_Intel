"""Compare conservative, balanced, and aggressive profiles on identical U-Net predictions."""

import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault(
    "KERAS_HOME",
    str(Path(__file__).resolve().parent / ".keras"),
)

ROOT = Path(r"C:\Users\MEDHA SINGH\Downloads\Road_Intel-main (1)\Road_Intel-main")
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import networkx as nx
import numpy as np

from road_extractor.config import ExtractionConfig, get_default_weights_path
from road_extractor.connectivity_refinement import (
    ConnectivityRefinementConfig,
    refine_connectivity,
    save_refinement_artifacts,
)
from road_extractor.data import read_rgb
from road_extractor.geometry import GeometryConfig, extract_geometry
from road_extractor.graph import export_geojson, export_graphml
from road_extractor.pipeline import _prepare_graph_exports, predict_mask_with_model
from road_extractor.postprocess import repair_road_mask
from road_extractor.topology import TopologyConfig, build_topology, score_graph_edges
from road_extractor.visualize import save_final_graph_overlay

OUT_ROOT = Path(__file__).resolve().parent / "profile_comparison"
if OUT_ROOT.exists():
    shutil.rmtree(OUT_ROOT)
OUT_ROOT.mkdir(parents=True, exist_ok=True)

IMAGES = [
    ("58949_sat", ROOT / "projects/proj-1787485061-9b380c/images/img-1787485067-86d3fe/58949_sat.jpg"),
    ("17193_sat", ROOT / "projects/proj-1787639353-f24a2c/images/img-1787639547-3faa43/17193_sat.jpg"),
    ("8584_sat", ROOT / "projects/proj-1787639353-f24a2c/images/img-1787731304-87cb2e/8584_sat.jpg"),
]

PROFILES = ("conservative", "balanced", "aggressive")

weights = get_default_weights_path()
cfg = ExtractionConfig(export_edge_scores=True)

report = []
for name, img_path in IMAGES:
    print(f"\n=== Running U-Net once for {name} ===")
    image = read_rgb(img_path)
    raw_mask, probability_map = predict_mask_with_model(
        image, weights, cfg, return_probability=True
    )
    repaired_mask = repair_road_mask(
        raw_mask,
        min_object_size=cfg.min_object_size,
        closing_radius=cfg.closing_radius,
        bridge_kernel_size=cfg.bridge_kernel_size,
        probability_map=probability_map,
        use_score_based_filter=getattr(cfg, "use_score_based_component_filter", True),
        confidence_threshold=getattr(cfg, "component_confidence_threshold", 0.50),
        neighbor_distance_px=getattr(cfg, "component_neighbor_distance_px", 25),
        min_skeleton_length_px=getattr(cfg, "min_component_skeleton_length_px", 18.0),
        thin_component_max_length_px=getattr(cfg, "thin_component_max_length_px", 25.0),
    )
    geometry = extract_geometry(
        image,
        repaired_mask,
        config=GeometryConfig(
            min_road_area_px=cfg.min_object_size,
            collinear_max_gap_px=getattr(cfg, "collinear_max_gap", 120.0),
            collinear_max_angle_deg=getattr(cfg, "collinear_max_angle", 22.0),
            probability_map=probability_map,
            connection_aware_pruning=getattr(cfg, "use_connection_aware_pruning", True),
            pruning_nearby_distance_px=getattr(cfg, "component_neighbor_distance_px", 25),
            component_confidence_threshold=getattr(cfg, "component_confidence_threshold", 0.50),
            bridge_before_pruning=getattr(cfg, "bridge_before_pruning", True),
            use_prob_bridging=getattr(cfg, "use_prob_bridging", True),
            max_bridge_gap_px=getattr(cfg, "max_bridge_gap_px", 40.0),
            bridge_min_mean_prob=getattr(cfg, "bridge_min_mean_prob", 0.25),
            bridge_max_path_ratio=getattr(cfg, "bridge_max_path_ratio", 1.30),
            bridge_direction_min_alignment=getattr(cfg, "bridge_direction_min_alignment", 0.10),
            bridge_max_direction_opposition_deg=getattr(cfg, "bridge_max_direction_opposition_deg", 120.0),
            bridge_min_endpoint_prob=getattr(cfg, "bridge_min_endpoint_prob", 0.20),
            border_margin_px=getattr(cfg, "border_margin_px", 3),
            bridge_dilation_radius_px=getattr(cfg, "bridge_dilation_radius_px", 1),
        ),
    )
    if getattr(geometry, "probability_bridge_mask", None) is not None:
        repaired_mask = np.maximum(repaired_mask, geometry.probability_bridge_mask.astype(np.uint8))

    img_out = OUT_ROOT / name
    img_out.mkdir(parents=True, exist_ok=True)
    # Save read-only baseline references once.
    cv2.imwrite(str(img_out / "repaired_mask_baseline.png"), repaired_mask * 255)
    cv2.imwrite(str(img_out / "geometry_skeleton_baseline.png"), geometry.skeleton * 255)

    def run_topo(geom_obj, out_dir):
        topo = build_topology(
            geom_obj,
            repaired_mask=repaired_mask,
            probability_map=probability_map,
            config=TopologyConfig(
                probability_support_radius_px=getattr(cfg, "topology_probability_support_radius_px", 2),
                short_gap_px=getattr(cfg, "topology_short_gap_px", 15.0),
                short_gap_score=getattr(cfg, "topology_short_gap_score", 0.48),
                short_gap_support=getattr(cfg, "topology_short_gap_support", 0.35),
                use_adaptive_short_gap=getattr(cfg, "use_adaptive_topology_bridging", True),
                use_node_merge_cleanup=getattr(cfg, "use_node_merge_cleanup", True),
                node_merge_distance_px=getattr(cfg, "node_merge_distance_px", 4.0),
                use_edge_cleanup=getattr(cfg, "use_edge_cleanup", True),
                use_endpoint_snapping=getattr(cfg, "use_endpoint_snapping", False),
                endpoint_snap_distance_px=getattr(cfg, "endpoint_snap_distance_px", 3.0),
            ),
        )
        _prepare_graph_exports(topo, geom_obj)
        score_graph_edges(topo.graph, probability_map=probability_map, repaired_mask=repaired_mask, image=image, config=cfg)
        save_final_graph_overlay(image, topo.graph, out_dir / "road_graph.png")
        export_geojson(topo.graph, out_dir / "road_network.geojson", export_edge_scores=True)
        export_graphml(topo.graph, out_dir / "road_network.graphml", export_edge_scores=True)
        return topo

    base_dir = img_out / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_topo = run_topo(geometry, base_dir)
    entry = {
        "image": name,
        "baseline": {
            "skeleton_pixels": int(np.count_nonzero(geometry.skeleton)),
            "total_length_px": round(float(geometry.total_length()), 2),
            "endpoints": base_topo.metadata["endpoint_count"],
            "junctions": base_topo.metadata["intersection_count"],
            "connected_components": base_topo.metadata["component_count"],
            "graph_nodes": base_topo.node_count(),
            "graph_edges": base_topo.edge_count(),
        },
        "profiles": {},
    }

    for profile in PROFILES:
        p_dir = img_out / profile
        p_dir.mkdir(parents=True, exist_ok=True)
        p_cfg = ConnectivityRefinementConfig.from_profile(profile)
        ref = refine_connectivity(
            repaired_mask=repaired_mask,
            geometry=geometry,
            probability_map=probability_map,
            rgb_image=image,
            config=p_cfg,
        )
        save_refinement_artifacts(ref, image, p_dir)
        topo = run_topo(ref.refined_geometry, p_dir)
        entry["profiles"][profile] = {
            "accepted_connections": len(ref.accepted_connections),
            "rejected_candidates": len(ref.rejected_connections),
            "recovered_branches": len(ref.recovered_branches),
            "skeleton_pixels": ref.metrics_after["skeleton_pixels"],
            "total_length_px": ref.metrics_after["total_length_pixels"],
            "skeleton_endpoints": ref.metrics_after["endpoints"],
            "skeleton_junctions": ref.metrics_after["junctions"],
            "skeleton_components": ref.metrics_after["connected_components"],
            "graph_endpoints": topo.metadata["endpoint_count"],
            "graph_junctions": topo.metadata["intersection_count"],
            "graph_components": topo.metadata["component_count"],
            "graph_nodes": topo.node_count(),
            "graph_edges": topo.edge_count(),
            "self_loops": nx.number_of_selfloops(topo.graph),
            "rejection_reasons": ref.to_summary()["rejection_reasons"],
            "accepted_details": [
                {
                    "kind": c.kind,
                    "start": list(c.start),
                    "end": list(c.end),
                    "dist": round(c.distance_px, 1),
                    "mean_prob": round(c.path_mean_prob, 3),
                    "p25_prob": round(c.path_p25_prob, 3),
                    "mask_sup": round(c.mask_support, 3),
                    "angle_a": round(c.angle_a_deg, 1),
                    "angle_b": round(c.angle_b_deg, 1),
                    "score": round(c.score, 3),
                }
                for c in ref.accepted_connections
            ],
            "overlay_path": str(p_dir / "refined_connectivity_overlay.png"),
        }

    report.append(entry)

out_json = OUT_ROOT / "profile_comparison_report.json"
out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
