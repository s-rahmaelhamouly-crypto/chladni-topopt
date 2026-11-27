from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from chladni_topopt.levelset import build_levelset_problem
from examples.levelset_letters import build_config


def _problem(iterations: int, state_path: Path | None):
    args = argparse.Namespace(
        shape="d", quick=True, mode=None, iterations=iterations, holes=None,
        perimeter_weight=0.2, live_edge=False, no_protect=False, domain_margin=0.3,
        loss="signed", vstar=None, solver="auto", outdir=None, checkpoint=0,
        update="hj", set=[], side_reach=0.0, band_elements=None, resume=False,
        side_mode="nearest", complete_surround=False,
    )
    config, levelset = build_config(args)
    config = config.coarsen(2)
    problem = build_levelset_problem(config, levelset, verbose=False)
    problem.driver.max_iterations = iterations
    problem.driver.state_path = state_path
    problem.driver.save_every = 1
    return problem


def test_resume_matches_uninterrupted(tmp_path):
    straight = _problem(8, None).run()

    state = tmp_path / "state.pkl"
    _problem(4, state).run()
    assert state.exists()
    resumed = _problem(8, state).run()

    a = np.array([r.objective for r in straight.history.records])
    b = np.array([r.objective for r in resumed.history.records])
    assert len(a) == len(b) == 8
    np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(resumed.x, straight.x, rtol=1e-6, atol=1e-8)


def test_finished_state_is_discarded_not_restored(tmp_path):
    state = tmp_path / "state.pkl"
    first = _problem(6, state).run()
    assert state.exists()
    again = _problem(6, state).run()
    a = np.array([r.objective for r in first.history.records])
    b = np.array([r.objective for r in again.history.records])
    assert len(b) == 6
    np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-10)
