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
) -> np.ndarray:
    """
    MAIN PROJECT NOVELTY: Post-processing to improve road continuity.
    This function takes the raw neural network mask and repairs it using:
    1. Noise Removal: Removes small isolated pixel clusters (false positives).
    2. Morphological Closing: Fills small holes inside road segments.
    3. Gap Filling: Uses elongated horizontal and vertical kernels to bridge 
       larger gaps caused by occlusions (like trees, vehicles, or shadows).
    """
    binary = mask > 0
    if morphology:
        binary = morphology.remove_small_objects(binary, max_size=min_object_size)
        binary = morphology.remove_small_holes(binary, max_size=min_object_size)
        selem = morphology.disk(closing_radius)
        closed = morphology.closing(binary, selem)
    else:
        binary = _remove_small_components(binary, min_size=min_object_size)
        binary = _remove_small_holes(binary, min_size=min_object_size)
        kernel_size = closing_radius * 2 + 1
        selem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, selem) > 0

    # Multi-angle directional line structuring elements (0, 90, 45, 135 degrees)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_kernel_size, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, bridge_kernel_size))
    
    diag_size = max(3, bridge_kernel_size)
    d1_kernel = np.eye(diag_size, dtype=np.uint8)
    d2_kernel = np.fliplr(d1_kernel).astype(np.uint8)

    closed_u8 = closed.astype(np.uint8)
    horizontal = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, h_kernel)
    vertical = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, v_kernel)
    diag1 = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, d1_kernel)
    diag2 = cv2.morphologyEx(closed_u8, cv2.MORPH_CLOSE, d2_kernel)

    repaired = np.logical_or.reduce([
        closed,
        horizontal > 0,
        vertical > 0,
        diag1 > 0,
        diag2 > 0
    ])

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
