"""Pytest suite for KFCG: every prediction of tests A, B, C asserted."""

import numpy as np
import pytest

from kfcg import test_a, test_b, test_c
from kfcg.spectra import (
    white,
    ou_spectrum,
    add_spectra,
    ghat_approx_identity,
    smoothing_error,
    smoothing_error_trapz,
)


# ------------------------------- fixtures ----------------------------------

@pytest.fixture(scope="module")
def res_a():
    return test_a.run_test_a(mc=True)


@pytest.fixture(scope="module")
def res_b():
    return test_b.run_test_b()


@pytest.fixture(scope="module")
def res_c():
    return test_c.run_test_c(mc=True)


# ------------------------------- spectra -----------------------------------

def test_quadrature_cross_check():
    """quad vs dense trapezoid agree where the integrand decays fast."""
    gh = ghat_approx_identity(32, 1.0)
    q = smoothing_error(gh, white(0.5), points=[1.0])
    t = smoothing_error_trapz(gh, white(0.5), wmax=80.0, n=400001)
    assert abs(q - t) / q < 1e-6


# ------------------------------- Test A ------------------------------------

def test_a_exact_inequalities(res_a):
    base = res_a["base"]
    for row in res_a["rows"]:
        for name, e1 in row["errors"].items():
            assert e1 > base[name], (row["garbling"], name, e1, base[name])


def test_a_near_trivial_gap_small_but_positive(res_a):
    base = res_a["base"]
    nt = res_a["rows"][-1]
    assert nt["garbling"] == "white rho=0.01"
    ratio = nt["errors"]["s(0)"] / base["s(0)"]
    assert 1.0 < ratio < 1.02


def test_a_mc_ordering_and_agreement(res_a):
    mc = res_a["mc"]
    for gname, d in mc["garblings"].items():
        assert d["mc1"] > d["mc2"], gname
        for mean, se, exact in (
            (d["mc1"], d["se1"], d["exact1"]),
            (d["mc2"], d["se2"], mc["exact2"]),
        ):
            assert abs(mean - exact) <= max(4.0 * se, 0.06 * exact), gname


# ------------------------------- Test B ------------------------------------

def test_b_crossing_location(res_b):
    for row in res_b["crossing"]:
        assert abs(row["omega_star"] - 1.0 / np.sqrt(row["tau1"] * row["tau2"])) < 1e-15
        assert abs(row["D_at_star"]) < 1e-10


def test_b_sign_pattern(res_b):
    for row in res_b["crossing"]:
        assert row["min_below"] > 0.0   # S_tau2 > S_tau1 below omega*
        assert row["max_above"] < 0.0   # reversed above omega*


def test_b_flip(res_b):
    for row in res_b["flip"]:
        assert row["low"]["diff"] < 0.0    # low-frequency g: tau2 worse
        assert row["high"]["diff"] > 0.0   # high-frequency g: tau1 worse


def test_b_certification(res_b):
    cert = res_b["certification"]
    for p in cert["pairs"]:
        assert p["band_lo_ok"]
        assert p["band_hi_ok"]
        assert p["bracket_straddles"]
        assert p["bracket_width_rel"] <= 0.05 + 1e-12
        lo, hi = p["bracket"]
        assert lo < p["omega_star"] < hi
    assert cert["positive_control"]["ok"]


# ------------------------------- Test C ------------------------------------

def test_c_p2_closed_form(res_c):
    assert abs(res_c["P2_closed"] - (-0.5 + np.sqrt(1.25))) < 1e-15
    assert abs(res_c["P2_closed"] - 0.6180339887498949) < 1e-12


def test_c_care_ordering(res_c):
    assert res_c["P1_care"] > res_c["P2_closed"]


def test_c_mc(res_c):
    mc = res_c["mc"]
    assert mc["mse_theta1"] > mc["mse_theta2"]
    assert abs(mc["mse_theta2"] - res_c["P2_closed"]) <= 0.12 * res_c["P2_closed"]
    assert abs(mc["mse_theta1"] - res_c["P1_care"]) <= 0.12 * res_c["P1_care"]


def test_c_part2_witness(res_c):
    rows = {r["tau"]: r for r in res_c["part2"]}
    p1 = rows[1.0]["P_dt5e-4"]
    assert abs(p1 - 1.0 / 120.0) <= 3e-4


def test_c_part2_nonmonotone_and_max(res_c):
    rows = {r["tau"]: r for r in res_c["part2"]}
    p1 = rows[1.0]["P_dt5e-4"]
    for tau, r in rows.items():
        assert p1 >= r["P_dt5e-4"] - 1e-9
    assert rows[0.25]["P_dt5e-4"] < p1
    assert rows[4.0]["P_dt5e-4"] < p1


def test_c_part2_dt_agreement(res_c):
    for r in res_c["part2"]:
        assert r["dt_abs_diff"] < 1e-6
