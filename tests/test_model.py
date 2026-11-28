"""Unit tests for the DAED model core (no data files needed)."""

import math

import numpy as np
import pytest

from daed import cea, model, network, params


def test_h_table_matches_monte_carlo():
    lam, mu, sig = 0.11, 1.5, 0.85
    H = model.h_table(lam, model.lognormal_nodes(mu, sig, 400))
    X = np.random.default_rng(0).lognormal(mu, sig, 1_000_000)
    for u in (-6.0, -1.0, 0.0, 2.0, 5.0, 12.0):
        mc = ((np.exp(-lam * u) - np.exp(-lam * X)) * (X > u)).mean()
        assert H(np.array([u]))[0] == pytest.approx(mc, abs=2e-3)


def test_h_is_nonnegative_and_decreasing():
    H = model.h_table(0.11, model.lognormal_nodes(1.5, 0.85))
    u = np.linspace(-20, 60, 400)
    h = H(u)
    assert (h >= -1e-12).all()
    assert (np.diff(h) <= 1e-9).all()


def test_ambulance_calibration_hits_targets():
    rng = np.random.default_rng(1)
    tau = rng.uniform(0, 4, 3000)
    w = rng.uniform(0.5, 2, 3000)
    f = model.calibrate_ambulance(tau, w, 8.65, 16.26)
    assert f.mean_check == pytest.approx(8.65, abs=1e-6)
    assert f.p90_check == pytest.approx(16.26, abs=0.01)
    assert f.sigma <= 1.2816


def test_ambulance_calibration_rejects_unreachable_target():
    tau = np.full(100, 6.0)
    with pytest.raises(ValueError):
        model.calibrate_ambulance(tau, np.ones(100), 8.65, 16.26)


def test_s0_calibration_reproduces_target():
    rng = np.random.default_rng(2)
    tau = rng.uniform(0, 5, 500)
    w = np.ones(500)
    x = model.lognormal_nodes(1.4, 0.8)
    s0 = model.calibrate_s0(tau, w, 0.11, x, 0.095)
    assert (s0 * np.exp(-0.11 * tau).mean() * np.exp(-0.11 * x).mean()) == pytest.approx(0.095)


def test_tailwind_sign():
    # wind FROM the south (180) blows north: tailwind for a northbound track (0)
    assert model.along_track_ms(np.array([10.0]), np.array([180.0]), np.array([0.0]))[0] == pytest.approx(10.0)
    assert model.along_track_ms(np.array([10.0]), np.array([0.0]), np.array([0.0]))[0] == pytest.approx(-10.0)


def test_frontier_removes_dominated_points():
    O = cea.Outcome
    outs = [O(1, 1, 10, 100, 0, {}), O(2, 1, 8, 150, 0, {}),       # strongly dominated
            O(3, 1, 20, 400, 0, {}), O(4, 1, 30, 450, 0, {})]       # 3 extendedly dominated
    f = cea.frontier(outs)
    assert [o.hubs for o, _ in f] == [1, 4]
    assert f[1][1] == pytest.approx((450 - 100) / (30 - 10))


def test_greedy_not_better_than_exact():
    rng = np.random.default_rng(3)
    n_i, n_j = 200, 25
    i = np.repeat(np.arange(n_i), 6)
    j = rng.integers(0, n_j, len(i))
    g = rng.uniform(0, 0.02, len(i))
    inst = network.Instance(i, j, g, rng.uniform(0.1, 2, n_i), n_j)
    order, curve = network.greedy(inst, 5)
    opened, obj, status = network.exact(inst, 5)
    assert status == "Optimal"
    assert obj >= curve[-1] - 1e-9


def test_qalys_per_survivor_base():
    v = params.base()
    u = v["favourable_fraction"] * v["utility_favourable"] + (1 - v["favourable_fraction"]) * v["utility_unfavourable"]
    af = (1 - (1 + v["discount_rate"]) ** -v["life_years"]) / v["discount_rate"]
    assert params.qalys_per_survivor(v) == pytest.approx(u * af)


def test_param_sampling_respects_bounds():
    s = params.sample(5000, seed=1)
    assert (s["p_aed_used"] > 0).all() and (s["p_aed_used"] < 1).all()
    assert (s["airframe_gbp"] > 0).all()
    assert s["amb_spatial_share"].min() >= 0 and s["amb_spatial_share"].max() <= 0.6
