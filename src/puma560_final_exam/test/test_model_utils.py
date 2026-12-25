import numpy as np

from puma560_final_exam.model_utils import quintic_blend


def test_quintic_endpoints():
    assert quintic_blend(0.0, 10.0) == (0.0, 0.0, 0.0)
    assert quintic_blend(10.0, 10.0) == (1.0, 0.0, 0.0)


def test_quintic_midpoint_is_finite():
    values = np.asarray(quintic_blend(5.0, 10.0))
    assert np.all(np.isfinite(values))
