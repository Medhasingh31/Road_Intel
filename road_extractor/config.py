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
    image_size: int = 256
    tile_size: int = 256
    tile_stride: int = 128          # 50% overlapping stride (49 tiles for 1024x1024) for high continuity
    use_tiling: bool = True         # Run tiled sliding-window inference
    use_multiscale: bool = True     # Multi-scale contextual pyramid (Global context + Local detail)
    global_weight: float = 0.25     # Weight for global macroscopic semantic context
    local_weight: float = 0.75      # Weight for local high-resolution tiled detail
    threshold: float = 0.38         # Lowered for rural/dirt roads: tree-shadow pixels score 0.35–0.48 and were lost at 0.50
    use_hysteresis: bool = False    # Disabled: was expanding weak detections into entire city blocks
    hysteresis_low_ratio: float = 0.60 # Ratio of lower threshold (only used when use_hysteresis=True)
    min_object_size: int = 50       # Lowered: short road fragments (40–150 px) were deleted before repair could run
    closing_radius: int = 6         # Raised: 3px disk (7px) was too small to fill gaps inside 8–20px wide rural roads
    bridge_kernel_size: int = 25    # Raised: 15px kernel could not span 20–40px tree-canopy occlusion gaps
    collinear_max_gap: float = 400.0# Maximum distance for collinear dead-end bridging
    collinear_max_angle: float = 20.0# Maximum angle deviation for collinear bridge candidates
    graph_simplify_pixels: int = 12 # Road graph simplification tolerance
    use_classical_ensemble: bool = False # Fusion of deep learning + classical multi-spectral candidate extraction (disabled by default to avoid urban rooftop false positives)


@dataclass
class TrainingConfig:
    image_size: int = 256
    batch_size: int = 4
    epochs: int = 20
    learning_rate: float = 1e-3
    base_filters: int = 16
    loss_name: str = "combined"   # 'combined' | 'dice' | 'bce'
    val_fraction: float = 0.2
