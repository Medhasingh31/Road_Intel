"""Opt-in classical ridge recovery for weak, narrow road-like tracks."""

from __future__ import annotations

import cv2
import numpy as np


def detect_ridge_fusion(
    image: np.ndarray,
    probability_map: np.ndarray,
    config,
) -> tuple[np.ndarray, dict]:
    """Return accepted 1-pixel ridge curves and diagnostics.

    A curve is accepted only when it has sufficient U-Net probability support
    and a continuous ridge response. This deliberately never adds regions.
    """
    empty = np.zeros(image.shape[:2], dtype=np.uint8)
    diagnostics = {"enabled": bool(getattr(config, "use_ridge_fusion", False)), "candidates": 0, "accepted": 0, "rejected": 0, "accepted_length_px": 0, "rejections": {}}
    if not diagnostics["enabled"]:
        return empty, diagnostics
    try:
        from skimage.filters import sato
        from skimage.morphology import skeletonize
    except ImportError:
        diagnostics["rejections"]["skimage_unavailable"] = 1
        return empty, diagnostics

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0 if image.ndim == 3 else image.astype(np.float32) / 255.0
    sigmas = tuple(float(value) for value in getattr(config, "ridge_sigmas", (2, 3, 4)))
    responses = []
    if getattr(config, "ridge_bright_on_dark", True):
        responses.append(sato(gray, sigmas=sigmas, black_ridges=False))
    if getattr(config, "ridge_dark_on_bright", True):
        responses.append(sato(gray, sigmas=sigmas, black_ridges=True))
    if not responses:
        diagnostics["rejections"]["no_polarity_enabled"] = 1
        return empty, diagnostics
    response = np.maximum.reduce(responses).astype(np.float32)
    response_threshold = float(getattr(config, "ridge_min_response", 0.08))
    candidate = response >= response_threshold
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    min_length = float(getattr(config, "ridge_min_length_px", 30.0))
    min_probability = float(getattr(config, "ridge_min_prob", 0.15))
    min_continuity = float(getattr(config, "ridge_min_continuity", 0.70))
    probability = np.asarray(probability_map, dtype=np.float32)

    for label in range(1, labels_count):
        component = labels == label
        skeleton = skeletonize(component)
        points = np.argwhere(skeleton)
        diagnostics["candidates"] += 1
        length = float(len(points))
        if length < min_length:
            reason = "short"
        else:
            ys, xs = points[:, 0], points[:, 1]
            prob_support = float(np.mean(probability[ys, xs] >= min_probability)) if len(points) else 0.0
            continuity = float(np.mean(response[ys, xs] >= response_threshold)) if len(points) else 0.0
            if prob_support < float(getattr(config, "ridge_min_prob_fraction", 0.70)):
                reason = "weak_unet_support"
            elif continuity < min_continuity:
                reason = "discontinuous_ridge"
            else:
                empty[ys, xs] = 1
                diagnostics["accepted"] += 1
                diagnostics["accepted_length_px"] += int(len(points))
                continue
        diagnostics["rejected"] += 1
        diagnostics["rejections"][reason] = diagnostics["rejections"].get(reason, 0) + 1
    diagnostics["accepted_length_px"] = int(diagnostics["accepted_length_px"])
    return empty, diagnostics


def mark_ridge_edges(graph, ridge_mask: np.ndarray | None) -> int:
    """Mark graph edges whose pixel path is predominantly recovered ridge."""
    if graph is None or ridge_mask is None:
        return 0
    marked = 0
    for _, _, data in graph.edges(data=True):
        try:
            import json
            points = json.loads(data.get("pixels", "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            points = []
        valid = [(int(round(point[1])), int(round(point[0]))) for point in points if isinstance(point, (list, tuple)) and len(point) >= 2]
        overlap = sum(0 <= y < ridge_mask.shape[0] and 0 <= x < ridge_mask.shape[1] and ridge_mask[y, x] > 0 for y, x in valid)
        is_ridge = bool(valid and overlap / len(valid) >= 0.50)
        data["source"] = "ridge" if is_ridge else data.get("source", "unet")
        data["ridge_recovered"] = is_ridge
        marked += int(is_ridge)
    return marked


def save_ridge_overlay(image: np.ndarray, ridge_mask: np.ndarray, path) -> None:
    canvas = image.copy()
    canvas[ridge_mask > 0] = np.array([255, 0, 255], dtype=np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
