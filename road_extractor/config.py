from pathlib import Path
from dataclasses import dataclass, field


def get_default_weights_path() -> Path:
    """Return occlusion-resilient model if available, otherwise baseline model."""
    p_occ = Path("models/road_unet_occlusion.keras")
    if p_occ.exists():
        return p_occ
    return Path("models/road_unet.keras")


@dataclass
class ExtractionConfig:
    postprocess_preset: str = "conservative"  # conservative | balanced | high_recall
    image_size: int = 256
    tile_size: int = 256
    tile_stride: int = 128          # 50% overlapping stride (49 tiles for 1024x1024) for high continuity
    use_tiling: bool = False        # Disabled: current depth-2 U-Net was trained on downscaled whole images (1024->256), not native-res tiles
    use_multiscale: bool = False    # Disabled until a model is trained on native-res crops (avoids 0.75*collapsed tiled map capping roads at ~0.25)
    global_weight: float = 0.25     # Weight for global macroscopic semantic context (used if use_multiscale=True)
    local_weight: float = 0.75      # Weight for local high-resolution tiled detail (used if use_multiscale=True)
    threshold: float = 0.38         # Single-threshold fallback when use_hysteresis=False
    use_hysteresis: bool = True     # Use connected low/high probability evidence by default
    hysteresis_low_threshold: float = 0.30   # Aligned with conservative preset (0.30, 0.50)
    hysteresis_high_threshold: float = 0.50  # Aligned with conservative preset (0.30, 0.50)
    hysteresis_low_ratio: float = 0.60 # Backward-compatible fallback when low threshold is unset
    use_tta: bool = False           # Aligned with tta_mode="none" (enable with tta_mode="flips" or "full" if desired)
    tta_mode: str = "none"          # "none" | "flips" | "full"
    hysteresis_preset: str = "conservative"  # "conservative" | "balanced" | "high_recall"
    max_grow_distance_px: int = 20
    min_seed_size_px: int = 20
    min_seed_skeleton_length_px: float = 12.0
    low_component_min_skeleton_length_px: float = 15.0
    low_component_min_elongation: float = 3.0
    low_component_max_width_px: float = 8.0
    low_component_isolation_distance_px: int = 12
    min_object_size: int = 50       # Lowered: short road fragments (40–150 px) were deleted before repair could run
    closing_radius: int = 6         # Raised: 3px disk (7px) was too small to fill gaps inside 8–20px wide rural roads
    bridge_kernel_size: int = 25    # Raised: 15px kernel could not span 20–40px tree-canopy occlusion gaps
    collinear_max_gap: float = 120.0 # Conservative maximum for inferred occlusion bridges
    collinear_max_angle: float = 20.0# Maximum angle deviation for collinear bridge candidates
    graph_simplify_pixels: int = 12 # Road graph simplification tolerance
    use_classical_ensemble: bool = False # Fusion of deep learning + classical multi-spectral candidate extraction (disabled by default to avoid urban rooftop false positives)
    use_score_based_component_filter: bool = True
    component_confidence_threshold: float = 0.50
    component_neighbor_distance_px: int = 25
    min_component_skeleton_length_px: float = 18.0
    thin_component_max_length_px: float = 25.0
    topology_short_gap_px: float = 15.0
    topology_short_gap_score: float = 0.48
    topology_short_gap_support: float = 0.35
    topology_probability_support_radius_px: int = 2
    use_probability_topology_support: bool = True
    use_adaptive_topology_bridging: bool = True
    use_connection_aware_pruning: bool = True
    bridge_before_pruning: bool = True
    use_prob_bridging: bool = True
    max_bridge_gap_px: float = 40.0
    bridge_min_mean_prob: float = 0.25
    bridge_max_path_ratio: float = 1.30
    bridge_direction_min_alignment: float = 0.10
    bridge_max_direction_opposition_deg: float = 120.0
    bridge_min_endpoint_prob: float = 0.20
    border_margin_px: int = 3
    bridge_dilation_radius_px: int = 1
    # Optional spatial metadata. None preserves legacy pixel-space behavior.
    georef_bounds: tuple[float, float, float, float] | None = None  # west, south, east, north
    georef_crs: str | None = None
    gsd_m_per_px: float | None = None
    export_edge_scores: bool = False
    edge_classifier_path: str | None = None
    edge_classifier_threshold: float = 0.50
    # Experimental classical recovery; disabled to preserve legacy outputs.
    use_ridge_fusion: bool = False
    ridge_sigmas: tuple[float, ...] = (2.0, 3.0, 4.0)
    ridge_min_response: float = 0.08
    ridge_bright_on_dark: bool = True
    ridge_dark_on_bright: bool = True
    ridge_min_prob: float = 0.15
    ridge_min_prob_fraction: float = 0.70
    ridge_min_length_px: float = 30.0
    ridge_min_continuity: float = 0.70
    # Phase 5 edge diagnostics/filtering. "off" preserves legacy behavior.
    use_cross_section_test: bool = True
    cross_section_half_window_px: int = 20
    cross_section_sample_offset_px: float = 5.0
    edge_filter_mode: str = "off"  # "off" | "flag" | "remove"
    min_edge_confidence: float = 0.30
    edge_confidence_prob_weight: float = 0.45
    edge_confidence_ridge_weight: float = 0.30
    edge_confidence_building_penalty: float = 0.15
    edge_confidence_railway_penalty: float = 0.10
    railway_min_length_px: float = 100.0
    railway_min_straightness: float = 0.95
    railway_max_width_std: float = 2.5
    building_gradient_percentile: float = 90.0
    use_node_merge_cleanup: bool = True
    node_merge_distance_px: float = 4.0
    use_edge_cleanup: bool = True
    use_endpoint_snapping: bool = False
    endpoint_snap_distance_px: float = 3.0

    def __post_init__(self) -> None:
        """Apply named presets while keeping explicit legacy controls available."""
        preset = str(self.postprocess_preset).lower()
        if preset == "balanced":
            self.use_hysteresis = True
            self.hysteresis_preset = "balanced"
            self.use_prob_bridging = True
            self.edge_filter_mode = "flag"
            self.use_ridge_fusion = False
        elif preset == "high_recall":
            self.use_hysteresis = True
            self.hysteresis_preset = "high_recall"
            self.use_prob_bridging = True
            self.edge_filter_mode = "off"
            self.use_ridge_fusion = True

    @classmethod
    def legacy(cls, **kwargs):
        """Return the pre-presets behavior with all optional phases disabled."""
        values = {
            "use_hysteresis": False,
            "use_prob_bridging": False,
            "use_ridge_fusion": False,
            "edge_filter_mode": "off",
        }
        values.update(kwargs)
        return cls(**values)

    def hysteresis_thresholds(self) -> tuple[float, float]:
        presets = {
            "conservative": (0.30, 0.50),
            "balanced": (0.26, 0.48),
            "high_recall": (0.22, 0.45),
        }
        low, high = presets.get(
            str(self.hysteresis_preset).lower(),
            (self.hysteresis_low_threshold, self.hysteresis_high_threshold),
        )
        return float(low), float(high)


@dataclass
class TrainingConfig:
    image_size: int = 256
    batch_size: int = 4
    epochs: int = 20
    learning_rate: float = 1e-3
    base_filters: int = 16
    loss_name: str = "combined"   # 'combined' | 'dice' | 'bce'
    val_fraction: float = 0.2
