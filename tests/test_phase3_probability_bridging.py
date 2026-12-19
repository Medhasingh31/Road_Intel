import numpy as np

from road_extractor.geometry import probability_guided_bridges


def _two_horizontal_components(left=10, right=15, y=20, width=60):
    skeleton = np.zeros((width, width), dtype=np.uint8)
    skeleton[y, 5:left + 1] = 1
    skeleton[y, right:45] = 1
    return skeleton


def test_weak_probabilistic_gap_is_bridged_as_a_line():
    skeleton = _two_horizontal_components(left=20, right=24)
    probability = np.zeros_like(skeleton, dtype=np.float32)
    probability[20, 5:45] = 0.8
    bridged, diagnostics = probability_guided_bridges(skeleton, probability, max_gap_px=10, border_margin_px=3)
    assert np.count_nonzero(bridged) > np.count_nonzero(skeleton)
    assert any(item.get("reason") == "accepted" for item in diagnostics)
    assert np.count_nonzero(bridged[18:23, 18:27]) < 25


def test_zero_probability_gap_is_rejected():
    skeleton = _two_horizontal_components(left=20, right=24)
    probability = np.zeros_like(skeleton, dtype=np.float32)
    probability[20, 5:21] = 0.8
    probability[20, 24:45] = 0.8
    bridged, diagnostics = probability_guided_bridges(skeleton, probability, max_gap_px=10, border_margin_px=3)
    assert np.array_equal(bridged, skeleton)
    assert any(item.get("reason") == "low_prob" for item in diagnostics)


def test_150_pixel_gap_is_not_bridged():
    skeleton = np.zeros((40, 220), dtype=np.uint8)
    skeleton[20, 10:21] = 1
    skeleton[20, 170:181] = 1
    probability = np.ones_like(skeleton, dtype=np.float32)
    bridged, diagnostics = probability_guided_bridges(skeleton, probability, max_gap_px=40, border_margin_px=3)
    assert np.array_equal(bridged, skeleton)
    assert any(item.get("reason") == "too_long" for item in diagnostics)


def test_border_endpoint_is_marked_truncated():
    skeleton = _two_horizontal_components(left=20, right=24)
    skeleton[20, 0] = 1
    probability = np.ones_like(skeleton, dtype=np.float32)
    _, diagnostics = probability_guided_bridges(skeleton, probability, max_gap_px=40, border_margin_px=3)
    assert any(item.get("reason") == "border_truncated" for item in diagnostics)

