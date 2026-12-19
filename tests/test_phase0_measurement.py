import numpy as np

from scratch.phase4_audit import _centerline_tolerance_metrics


def test_centerline_tolerance_metrics_synthetic():
    predicted = np.zeros((20, 20), dtype=np.uint8)
    truth = np.zeros((20, 20), dtype=np.uint8)
    predicted[10, 5:11] = 1
    truth[10, 6:12] = 1

    metrics = _centerline_tolerance_metrics(predicted, truth)

    assert metrics["predicted_skeleton_length_px"] == 6
    assert metrics["gt_length_px"] == 6
    assert metrics["3"]["precision"] == 1.0
    assert metrics["3"]["recall"] == 1.0
    assert metrics["3"]["f1"] == 1.0
    assert metrics["5"]["precision"] == 1.0
    assert metrics["5"]["recall"] == 1.0
    assert metrics["5"]["f1"] == 1.0
