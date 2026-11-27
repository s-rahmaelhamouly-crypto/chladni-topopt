from __future__ import annotations

import numpy as np

from chladni_topopt.selection import side_conflict
from examples.shapes import letter_d, liang_t_stroke, liang_u_stroke


def _grid():
    x, y = np.meshgrid(np.linspace(0, 2.4, 121), np.linspace(0, 2.0, 101))
    return np.column_stack([x.ravel(), y.ravel()])


def test_reach_zero_flags_nothing():
    assert not side_conflict(_grid(), open_curves=liang_t_stroke(), reach=0.0).any()


def test_t_has_conflicts_near_the_junction_only():
    pts = _grid()
    flag = side_conflict(pts, open_curves=liang_t_stroke(), reach=0.2)
    assert flag.any()
    junction = np.array([1.1, 1.45])
    assert np.linalg.norm(pts[flag] - junction, axis=1).max() <= 0.4 + 1e-9


def test_single_curve_and_single_loop_never_conflict():
    pts = _grid()
    assert not side_conflict(pts, open_curves=liang_u_stroke(), reach=0.5).any()
    assert not side_conflict(pts, loops=letter_d(cx=1.0, cy=1.2, width=1.0, height=1.2), reach=0.5).any()
