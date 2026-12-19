import cv2
import numpy as np

try:
    from skimage import morphology
except ImportError:
    morphology = None


def _remove_small_components(binary: np.ndarray, min_size: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    cleaned = np.zeros(binary.shape, dtype=np.uint8)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == label] = 1
    return cleaned.astype(bool)


def _remove_small_components_preserving_roads(
    binary: np.ndarray,
    min_size: int,
    min_span: int = 12,
    min_aspect: float = 3.0,
    probability_map: np.ndarray | None = None,
    confidence_threshold: float = 0.50,
    neighbor_distance_px: int = 25,
    min_skeleton_length_px: float = 18.0,
    use_score_based_filter: bool = False,
) -> np.ndarray:
    """Remove compact specks but retain small elongated road fragments."""
    binary_u8 = binary.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_u8,
        connectivity=8,
    )
    cleaned = np.zeros(binary.shape, dtype=np.uint8)
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        major = max(width, height)
        minor = max(min(width, height), 1)
        aspect = major / minor

        component = labels == label
        mean_probability = (
            float(np.mean(probability_map[component]))
            if probability_map is not None and np.any(component)
            else 0.0
        )
        skeleton_length = 0.0
        if use_score_based_filter:
            component_skeleton = skeletonize_mask(component.astype(np.uint8))
            skeleton_length = float(np.count_nonzero(component_skeleton))
        neighbor_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * int(neighbor_distance_px) + 1, 2 * int(neighbor_distance_px) + 1),
        )
        nearby = cv2.dilate(component.astype(np.uint8), neighbor_kernel) > 0
        nearby_larger = any(
            other != label
            and other > 0
            and int(stats[other, cv2.CC_STAT_AREA]) >= min_size
            for other in np.unique(labels[nearby])
        )

        # A small but long component is commonly a genuine narrow road tip or
        # connector. In score mode, retain it when any independent road signal
        # supports it; otherwise retain the historical elongated-road fallback.
        road_like = (
            major >= min_span
            and aspect >= min_aspect
            and area <= int(major * 3.0)
        )
        score_supported = (
            skeleton_length >= min_skeleton_length_px
            or mean_probability >= confidence_threshold
            or nearby_larger
        )
        if area >= min_size or (score_supported if use_score_based_filter else road_like):
            cleaned[component] = 1
    return cleaned.astype(bool)


def _remove_isolated_thin_artifacts(
    binary: np.ndarray,
    min_size: int,
    neighborhood_radius: int = 5,
    probability_map: np.ndarray | None = None,
    confidence_threshold: float = 0.50,
    thin_component_max_length_px: float = 25.0,
    use_score_based_filter: bool = False,
) -> np.ndarray:
    """Remove short hairline artifacts while preserving supported road tips.

    Urban roof edges and agricultural row lines often survive the normal
    component-size filter because they are long and thin. A real road fragment
    is usually either wider, attached to another road component, or close to a
    stronger road fragment. Only very thin, short, isolated components are
    removed here; long roads and supported occlusion fragments are retained.
    """
    binary_u8 = binary.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_u8,
        connectivity=8,
    )
    if count <= 1:
        return binary.astype(bool)

    distance = cv2.distanceTransform(binary_u8, cv2.DIST_L2, 5)
    keep = np.ones(count, dtype=bool)
    keep[0] = False
    for label in range(1, count):
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        major = max(
            int(stats[label, cv2.CC_STAT_WIDTH]),
            int(stats[label, cv2.CC_STAT_HEIGHT]),
        )
        if area >= max(int(min_size) * 6, 120) or major >= 220:
            continue
        # Estimate physical width from the component interior rather than its
        # bounding box, which is distorted by diagonal roads.
        radii = distance[component]
        median_width = float(2.0 * np.median(radii)) if radii.size else 0.0
        thin = median_width <= 3.0 and area <= max(major * 2.5, 20)
        if not thin:
            continue

        expanded = cv2.dilate(
            component.astype(np.uint8),
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * neighborhood_radius + 1, 2 * neighborhood_radius + 1),
            ),
        )
        nearby_labels = np.unique(labels[expanded > 0])
        supported_by_stronger_component = any(
            other != label
            and other > 0
            and int(stats[other, cv2.CC_STAT_AREA]) >= max(area * 2, min_size)
            for other in nearby_labels
        )
        mean_probability = (
            float(np.mean(probability_map[component]))
            if probability_map is not None and np.any(component)
            else 0.0
        )
        short_component = major < thin_component_max_length_px
        low_confidence = mean_probability < confidence_threshold
        should_remove = (
            (short_component or low_confidence)
            if use_score_based_filter
            else True
        )
        if should_remove and not supported_by_stronger_component:
            keep[label] = False

    cleaned = np.zeros(binary.shape, dtype=np.uint8)
    for label in range(1, count):
        if keep[label]:
            cleaned[labels == label] = 1
    return cleaned.astype(bool)


def _remove_small_holes(binary: np.ndarray, min_size: int) -> np.ndarray:
    inverted = np.logical_not(binary)
    cleaned_background = _remove_small_components(inverted, min_size)
    return np.logical_not(cleaned_background)


def _opencv_skeletonize(binary: np.ndarray) -> np.ndarray:
    image = binary.astype(np.uint8) * 255
    skeleton = np.zeros(image.shape, dtype=np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    while cv2.countNonZero(image) > 0:
        opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, element)
        temporary = cv2.subtract(image, opened)
        eroded = cv2.erode(image, element)
        skeleton = cv2.bitwise_or(skeleton, temporary)
        image = eroded

    return (skeleton > 0).astype(np.uint8)


def classical_road_candidate_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Robust terrain, rural, dirt, asphalt, and forest road candidate detector.
    - Suppresses vegetation using visible-band spectral indices (VARI / Green Excess).
    - Enhances linear road contrast with adaptive CLAHE and multi-directional top-hat morphology.
    - Uses directional line opening to eliminate tree speckles while preserving thin roads.
    - Suppresses wide 2D cleared patches using distance transform to avoid field false positives.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # HSV surface properties
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Multi-scale directional top-hat for linear road structure
    k_size = 11
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, 2))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (2, k_size))
    kernel_d1 = np.eye(k_size, dtype=np.uint8)
    kernel_d2 = np.fliplr(kernel_d1).astype(np.uint8)

    top_h = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel_h)
    top_v = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel_v)
    top_d1 = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel_d1)
    top_d2 = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel_d2)

    top_max = np.maximum.reduce([top_h, top_v, top_d1, top_d2])

    # Road candidate signal (high contrast linear structure OR bright low-saturation dirt track)
    road_signal = (top_max > 14) | ((value > 110) & (saturation < 50) & (top_max > 5))

    # Directional line opening: candidate MUST be continuous across at least 11px to survive
    # (destroys round tree texture speckles while preserving thin linear roads)
    line_h = cv2.morphologyEx(road_signal.astype(np.uint8), cv2.MORPH_OPEN, kernel_h)
    line_v = cv2.morphologyEx(road_signal.astype(np.uint8), cv2.MORPH_OPEN, kernel_v)
    line_d1 = cv2.morphologyEx(road_signal.astype(np.uint8), cv2.MORPH_OPEN, kernel_d1)
    line_d2 = cv2.morphologyEx(road_signal.astype(np.uint8), cv2.MORPH_OPEN, kernel_d2)

    linear_roads = np.maximum.reduce([line_h, line_v, line_d1, line_d2])

    # Vegetation suppression: Green excess index
    r = rgb[:, :, 2].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 0].astype(np.float32)
    green_excess = 2.0 * g - r - b
    is_dense_tree = (green_excess > 20.0) & (value < 130)

    cleaned_linear = (linear_roads > 0) & (~is_dense_tree)

    # Suppress wide 2D cleared patches (cleared fields) vs thin 1D road corridors
    dist = cv2.distanceTransform(cleaned_linear.astype(np.uint8), cv2.DIST_L2, 5)
    wide_fields = dist > 10.0
    dist_suppressed = cleaned_linear & (~wide_fields)

    # Clean small isolated noise specks (< 35px)
    if morphology:
        try:
            cleaned = morphology.remove_small_objects(dist_suppressed, max_size=35)
            cleaned = morphology.remove_small_holes(cleaned, max_size=35)
        except Exception:
            cleaned = _remove_small_components(dist_suppressed, min_size=35)
            cleaned = _remove_small_holes(cleaned, min_size=35)
    else:
        cleaned = _remove_small_components(dist_suppressed, min_size=35)
        cleaned = _remove_small_holes(cleaned, min_size=35)

    return cleaned.astype(np.uint8)


def repair_road_mask(
    mask: np.ndarray,
    min_object_size: int = 64,
    closing_radius: int = 3,
    bridge_kernel_size: int = 9,
    probability_map: np.ndarray | None = None,
    use_score_based_filter: bool = False,
    confidence_threshold: float = 0.50,
    neighbor_distance_px: int = 25,
    min_skeleton_length_px: float = 18.0,
    thin_component_max_length_px: float = 25.0,
) -> np.ndarray:
    """
    MAIN PROJECT NOVELTY: Post-processing to improve road continuity.
    This function takes the raw neural network mask and repairs it using:
    1. Noise Removal: Removes small isolated pixel clusters (false positives).
    2. Morphological Closing: Fills small holes inside road segments.
    3. Gap Filling: Uses elongated horizontal and vertical kernels to bridge 
       larger gaps caused by occlusions (like trees, vehicles, or shadows).
    """
    # In score mode, morphology and endpoint bridging happen first. Fragment
    # filtering is then made once on the bridged candidate, avoiding the old
    # filter -> restore raw pixels -> filter-again cycle.
    original = mask > 0
    binary = original.copy()
    if not use_score_based_filter:
        binary = _remove_small_components_preserving_roads(binary, min_size=min_object_size)
        binary = _remove_isolated_thin_artifacts(binary, min_size=min_object_size)
    if morphology:
        binary = morphology.remove_small_holes(binary, max_size=min_object_size)
        kernel_size = closing_radius * 2 + 1
        selem = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        closed = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, selem) > 0
    else:
        binary = _remove_small_holes(binary, min_size=min_object_size)
        kernel_size = closing_radius * 2 + 1
        selem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, selem) > 0

    # Keep morphology enabled, but do not let a large closing radius create
    # new road pixels far from the original prediction. This is important in
    # dense urban scenes where roof edges sit close to real roads.
    support_radius = max(2, min(int(closing_radius), 3))
    support_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * support_radius + 1, 2 * support_radius + 1),
    )
    supported = cv2.dilate(binary.astype(np.uint8), support_kernel) > 0
    closed = binary | (closed & supported)

    # Multi-angle directional line structuring elements (0, 90, 45, 135 degrees)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_kernel_size, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, bridge_kernel_size))
    
    diag_size = max(3, bridge_kernel_size)
    d1_kernel = np.eye(diag_size, dtype=np.uint8)
    d2_kernel = np.fliplr(d1_kernel).astype(np.uint8)

    # Keep the existing directional closing, but constrain newly created pixels
    # to a small neighborhood of the original mask.  This prevents a long
    # closing kernel from joining unrelated building edges or field boundaries.
    closed_u8 = closed.astype(np.uint8)
    horizontal = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, h_kernel)
    vertical = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, v_kernel)
    diag1 = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, d1_kernel)
    diag2 = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, d2_kernel)
    repaired = closed | (
        (horizontal > 0) | (vertical > 0) | (diag1 > 0) | (diag2 > 0)
    ) & supported

    # Connect only nearby, facing skeleton endpoints. This is deliberately
    # separate from morphology: a short occlusion gap can be inferred from two
    # road fragments even when the gap has no mask support, while arbitrary
    # parallel roof edges will not pass the endpoint-angle gate.
    try:
        from road_extractor.geometry import bridge_small_gaps

        raw_skeleton = skeletonize_mask(original.astype(np.uint8))
        bridged_skeleton, _ = bridge_small_gaps(
            raw_skeleton,
            original.astype(np.uint8),
            max_gap=min(40.0, max(8.0, float(bridge_kernel_size) * 2.0)),
            angle_tolerance_deg=32.0,
            mask_support_ratio=0.0,
            crossing_clearance=1,
        )
        inferred_bridge = (bridged_skeleton > 0) & (raw_skeleton == 0)
        bridge_width = max(1, min(2, int(closing_radius) // 3))
        bridge_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * bridge_width + 1, 2 * bridge_width + 1),
        )
        repaired |= cv2.dilate(inferred_bridge.astype(np.uint8), bridge_kernel) > 0
    except Exception:
        # The main repair path remains available if skeleton helpers are not
        # importable in a minimal installation.
        pass

    if use_score_based_filter:
        repaired = _remove_small_components_preserving_roads(
            repaired,
            min_size=min_object_size,
            probability_map=probability_map,
            confidence_threshold=confidence_threshold,
            neighbor_distance_px=neighbor_distance_px,
            min_skeleton_length_px=min_skeleton_length_px,
            use_score_based_filter=True,
        )
        repaired = _remove_isolated_thin_artifacts(
            repaired,
            min_size=min_object_size,
            probability_map=probability_map,
            confidence_threshold=confidence_threshold,
            thin_component_max_length_px=thin_component_max_length_px,
            use_score_based_filter=True,
        )
    else:
        # Backward-compatible legacy mode: retain every raw pixel after repair.
        repaired |= original

    return repaired.astype(np.uint8)


def skeletonize_mask(mask: np.ndarray) -> np.ndarray:
    """
    MAIN PROJECT NOVELTY: Skeletonization.
    Reduces the repaired road mask to a 1-pixel wide centerline.
    This is the crucial transition step required before generating the graph/network representation.
    """
    if morphology:
        skeleton = morphology.skeletonize(mask > 0)
        return skeleton.astype(np.uint8)
    return _opencv_skeletonize(mask > 0)
