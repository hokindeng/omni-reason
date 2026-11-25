import numpy as np
from src.pipeline.cvbs import simulate_composite_artifacts
from src.pipeline.config import CompositeProfile


def test_ntsc_and_pal_are_deterministic_and_change_input():
    frame = np.zeros((32, 64, 3), dtype=np.uint8)
    frame[:, 16:48] = [240, 32, 220]
    for standard in ("NTSC", "PAL"):
        profile = CompositeProfile.for_standard(standard)
        first = simulate_composite_artifacts(frame, profile, 3)
        second = simulate_composite_artifacts(frame, profile, 3)
        assert np.array_equal(first, second)
        assert np.mean(np.abs(first.astype(np.int16) - frame.astype(np.int16))) > 1


def test_standard_validation():
    try:
        CompositeProfile.for_standard("SECAM")
    except ValueError:
        pass
    else:
        raise AssertionError("unsupported standard accepted")
