"""Pytest suite for KFCG: every prediction of Tests A-G asserted here.

run_all.py only computes, prints, and regenerates RESULTS.md; all
assertions live in this file.
"""

import numpy as np
import pytest

from kfcg import exp_a, exp_b, exp_c, exp_d, exp_e, exp_f, exp_g
from kfcg.spectra import (
    Ss,
    white,
    ghat_approx_identity,
    smoothing_error,
    smoothing_error_trapz,
)


# ------------------------------- fixtures ----------------------------------

@pytest.fixture(scope="module")
def res_a():
    return exp_a.run_test_a(mc=True)


@pytest.fixture(scope="module")
def res_b():
    return exp_b.run_test_b()


@pytest.fixture(scope="module")
def res_c():
    return exp_c.run_test_c(mc=True)


@pytest.fixture(scope="module")
def res_d():
    return exp_d.run_test_d(mc=True)


@pytest.fixture(scope="module")
def res_e():
    return exp_e.run_test_e()


@pytest.fixture(scope="module")
def res_f():
    try:
        return exp_f.run_test_f()
    except FileNotFoundError:
        pytest.skip("Monado data not fetched "
                    "(python3 -m kfcg.fetch_monado)")


@pytest.fixture(scope="module")
def res_g():
    try:
        return exp_g.run_test_g()
    except FileNotFoundError:
        pytest.skip("Monado axis data not fetched "
                    "(python3 -m kfcg.fetch_monado + "
                    "python3 -m kfcg.fetch_monado_axes)")


# ------------------------------- spectra -----------------------------------

def test_quadrature_cross_check():
    """quad vs dense trapezoid agree where the integrand decays fast."""
    gh = ghat_approx_identity(32, 1.0)
    q = smoothing_error(gh, white(0.5), points=[1.0])
    t = smoothing_error_trapz(gh, white(0.5), wmax=80.0, n=400001)
    assert abs(q - t) / q < 1e-6


# ------------------------------- Test A ------------------------------------

def test_a_exact_inequalities(res_a):
    """Construction/integrator sanity checks: forced by the monotonicity
    lemma once S_theta1 >= S_theta2 (see README), asserted so a broken
    integrator or construction would be caught."""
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


def test_a_worst_case_certified(res_a):
    """Certified ess inf (h1-h2) > 0 and ess sup (h1/h2) > 1 on [0, 40],
    with the float values at the extremal frequencies inside the
    enclosures, and the analytic tail ratio bound below the band sup."""
    for wc in res_a["worst_case"]:
        assert wc["gap_lo"] > 0.0, wc
        assert wc["ratio_lo"] > 1.0, wc
        assert wc["tail_ratio_bound"] < wc["ratio_lo"], wc
    # float spot checks against the enclosures
    wcs = {wc["garbling"]: wc for wc in res_a["worst_case"]}
    ss0, ss40 = float(Ss(0.0)), float(Ss(40.0))
    # white rho=0.25: ratio at omega=0 is S1 (Ss+S2) / (S2 (Ss+S1))
    r0 = 0.75 * (ss0 + 0.5) / (0.5 * (ss0 + 0.75))
    wc = wcs["white rho=0.25"]
    assert wc["ratio_lo"] <= r0 <= wc["ratio_hi"]
    # gap density at omega=40 (where the decreasing gap attains its band
    # minimum) lies inside the certified ess-inf enclosure
    g40 = ss40 * ss40 * 0.25 / ((ss40 + 0.5) * (ss40 + 0.75))
    assert wc["gap_lo"] <= g40 <= wc["gap_hi"]


def test_a_mc_agreement_and_pairing(res_a):
    """MC vs the periodic-grid exact value at 4 SE (no floor), and the
    paired ordering at 3 SE, for the true filter and the estimated one."""
    mc = res_a["mc"]
    for gname, d in mc["garblings"].items():
        assert abs(d["mc1"] - d["discrete1"]) < 4.0 * d["se1"], gname
        assert abs(d["mc2"] - mc["discrete2"]) < 4.0 * d["se2"], gname
        assert d["diff_mean"] > 0.0 and d["diff_z"] > 3.0, gname
        assert d["est_diff_mean"] > 0.0 and d["est_diff_z"] > 3.0, gname
        # discrete grid value agrees with the continuum quadrature
        assert abs(d["discrete1"] - d["exact1"]) < 1e-6, gname
    assert abs(mc["discrete2"] - mc["exact2"]) < 1e-6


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


def test_b_sign_identity():
    """sign_D_exact agrees with the defining expression's sign on a grid,
    and flips exactly at omega*."""
    for tau1, tau2 in exp_b.PAIRS:
        ws = exp_b.omega_star(tau1, tau2)
        assert exp_b.sign_D_exact(tau1, tau2, 0.999 * ws) == 1
        assert exp_b.sign_D_exact(tau1, tau2, 1.001 * ws) == -1
        assert exp_b.sign_D_exact(tau1, tau2, ws) == 0


def test_b_certification(res_b):
    cert = res_b["certification"]
    for p in cert["pairs"]:
        assert p["band_lo_ok"]
        assert p["band_hi_ok"]
        # interval enclosures agree with the closed-form sign everywhere
        assert p["sign_agree_lo"] and p["sign_agree_hi"]
        assert p["sign_checked"] > 0
        # root certified by endpoint signs (IVT), matching the exact sign
        root = p["root"]
        assert root["ok"]
        assert root["sign_lo"] == 1 and root["sign_hi"] == -1
        assert root["exact_sign_lo"] == 1 and root["exact_sign_hi"] == -1
        assert root["lo"] < p["omega_star"] < root["hi"]
    assert cert["positive_control"]["ok"]


# ------------------------------- Test C ------------------------------------

def test_c_p2_closed_forms(res_c):
    assert abs(res_c["P2_closed"] - (-0.5 + np.sqrt(1.25))) < 1e-15
    assert abs(res_c["P2_closed"] - (np.sqrt(5.0) - 1.0) / 2.0) < 1e-12
    # Yovits-Jackson: an independent route to the same number
    assert abs(res_c["yovits_jackson"] - (np.sqrt(5.0) - 1.0) / 2.0) < 1e-9
    assert abs(res_c["yovits_jackson"] - res_c["P2_closed"]) < 1e-9


def test_c_care_ordering(res_c):
    assert res_c["P1_care"] > res_c["P2_closed"]


def test_c_discrete_targets_converge(res_c):
    rows = res_c["discrete_convergence"]
    for key in ("gap_theta2", "gap_theta1"):
        gaps = [r[key] for r in rows]
        assert all(g2 < g1 for g1, g2 in zip(gaps, gaps[1:])), (key, gaps)
        assert gaps[-1] < 2.5e-4, (key, gaps)


def test_c_mc_vs_discrete_target(res_c):
    mc = res_c["mc"]
    assert mc["runs"] >= 20
    assert abs(mc["mse_theta2"] - mc["target_theta2"]) < 4.0 * mc["se_theta2"]
    assert abs(mc["mse_theta1"] - mc["target_theta1"]) < 4.0 * mc["se_theta1"]
    assert mc["mse_theta1"] > mc["mse_theta2"]


def test_c_part2_closed_form(res_c):
    for r in res_c["part2"]:
        assert r["riccati_converged"]
        assert r["riccati_minus_closed"] <= 5e-9, r
        # exact symmetry P(tau) = P(1/tau) of the closed form
        assert abs(exp_c.P_closed(r["tau"]) - exp_c.P_closed(1.0 / r["tau"])) <= 1e-14
    assert abs(exp_c.P_closed(1.0) - 1.0 / 120.0) <= 1e-12


def test_c_part2_witness_and_shape(res_c):
    rows = {r["tau"]: r for r in res_c["part2"]}
    # witness at the tightened tolerance, from the Riccati code check
    assert abs(rows[1.0]["P_dt5e-4"] - 1.0 / 120.0) <= 1e-9
    # unique maximum at tau = 1 and non-monotonicity, from the closed form
    p1 = exp_c.P_closed(1.0)
    for tau in exp_c.TAUS:
        if tau != 1.0:
            assert exp_c.P_closed(tau) < p1
    assert exp_c.P_closed(0.25) < p1 and exp_c.P_closed(4.0) < p1
    assert exp_c.P_closed(0.1) < exp_c.P_closed(0.25) < p1  # increasing on (0,1)


# ------------------------------- Test D ------------------------------------

def test_d_exact_nonlinear_ordering(res_d):
    rows = {r["channel"]: r for r in res_d["exact"]}
    base = rows["theta2 (white 0.5)"]
    for name, r in rows.items():
        if name == "theta2 (white 0.5)":
            continue
        assert r["P"] > base["P"], name
        assert r["err_square"] > base["err_square"], name
        assert r["err_indicator"] > base["err_indicator"], name


def test_d_closed_form_values(res_d):
    rows = {r["channel"]: r for r in res_d["exact"]}
    base = rows["theta2 (white 0.5)"]
    # P(theta2) = 1/sqrt(5); err_square = 4P - 2P^2 = 4/sqrt(5) - 2/5
    assert abs(base["P"] - 1.0 / np.sqrt(5.0)) < 1e-9
    assert abs(base["err_square"] - (4.0 / np.sqrt(5.0) - 0.4)) < 1e-9
    # indicator error is a probability variance: in (0, 1/4]
    assert 0.0 < base["err_indicator"] <= 0.25


def test_d_mc_max_path(res_d):
    """Path-maximum functional: paired ordering.  (Measured margins are
    large -- z > 10 for every garbling in the reference run -- so the
    3-SE assertion is honest; see RESULTS.md.)"""
    for gname, d in res_d["mc_max"]["garblings"].items():
        assert d["diff_mean"] > 0.0, gname
        assert d["diff_z"] > 3.0, gname


# ------------------------------- Test E ------------------------------------

def test_e_errors_still_ordered(res_e):
    for row in res_e["battery"]:
        assert row["diff"] >= -1e-9, row


def test_e_band_functional_near_equality(res_e):
    bg = res_e["band_g"]
    assert bg["abs_diff"] <= 1e-12
    assert bg["err1"] < 1e-40 and bg["err2"] < 1e-40


def test_e_condition_ii_fails(res_e):
    # S1 < S2 on the whole band: condition (ii) of Theorem 7.6 is false,
    # by direct evaluation, while every error above stays ordered.
    assert res_e["min_S1_minus_S2_on_band"] == pytest.approx(-0.25)
    assert res_e["min_S1_minus_S2_on_band"] < 0.0


# ------------------------------- Test F ------------------------------------

def test_f_noise_is_coloured(res_f):
    """The recorded noise is reported honestly and is not white: its
    lag-1 autocorrelation is far from 0 (measured: about -0.72) and its
    power is concentrated in the 300-450 Hz tone band."""
    d = res_f["data"]
    assert d["lag1"] != 0.0
    assert d["lag1"] < -0.1
    assert abs(d["lag1"]) > 0.1
    assert d["band_fractions"]["300-450 Hz"] > 0.9
    assert d["n_samples"] >= 200_000


def test_f_delay_ordering(res_f):
    """Proposition 7.11's mechanism on measured noise: the held-out MSE
    is strictly increasing across d = 0, 1, 5, 20 samples, and every
    paired difference is decisive against 10 s block variability
    (measured margins exceed 100 SE; asserted at 5 SE)."""
    vals = res_f["mse_list"]
    assert res_f["strictly_increasing"]
    assert all(v2 > v1 for v1, v2 in zip(vals, vals[1:]))
    for p in res_f["paired"]:
        assert p["diff"] > 5.0 * p["se"], p


def test_f_reproducibility():
    """Same seed, same data -> the same MSEs, to 1e-12."""
    try:
        r1 = exp_f.run_test_f()
        r2 = exp_f.run_test_f()
    except FileNotFoundError:
        pytest.skip("Monado data not fetched "
                    "(python3 -m kfcg.fetch_monado)")
    for v1, v2 in zip(r1["mse_list"], r2["mse_list"]):
        assert abs(v1 - v2) <= 1e-12


def test_f_sanity_anchor(res_f):
    flt = res_f["filter"]
    assert 0.0 < flt["nominal_P"] < 1.0
    assert 0.0 < flt["gain_K"] < 1.0
    # alpha really does scale the recorded noise to unit variance
    assert abs(res_f["alpha"] ** 2 * res_f["data"]["variance"] - 1.0) < 1e-12
    # measured d = 0 error: finite, positive, below the signal variance.
    # It is NOT asserted against the nominal anchor: the recorded noise
    # is coloured, so a gap (in either direction) is expected.
    assert 0.0 < res_f["mse_list"][0] < 1.0


# ------------------------------- Test G ------------------------------------

def test_g_noise_character_by_axis(res_g):
    """The three axes are reported separately and are genuinely
    different noises: y is Test F's tone-dominated channel (lag-1
    about -0.72, >90% of power in 300-450 Hz), while x and z are
    ~50x quieter, weakly coloured, and broadband (measured lag-1
    -0.21 / -0.05; 300-450 Hz shares 0.37 / 0.25)."""
    axes = res_g["axes"]
    for ax in ("x", "y", "z"):
        d = axes[ax]["data"]
        assert d["n_samples"] == 1_500_000
        assert d["variance"] > 0.0
        # alpha really does scale this axis's noise to unit variance
        assert abs(axes[ax]["alpha"] ** 2 * d["variance"] - 1.0) < 1e-12
    y, x, z = axes["y"]["data"], axes["x"]["data"], axes["z"]["data"]
    assert y["lag1"] < -0.1
    assert y["band_fractions"]["300-450 Hz"] > 0.9
    for d in (x, z):
        assert abs(d["lag1"]) < 0.3
        assert d["band_fractions"]["300-450 Hz"] < 0.5
        assert d["variance"] < y["variance"] / 10.0


def test_g_delay_ordering_all_axes(res_g):
    """The finer ladder on every axis: held-out MSE strictly
    increasing across d = 0, 1, 2, 3, 5, 8, 13, 21, every paired
    difference decisive against 10 s block variability (measured
    margins exceed 80 SE; asserted at 5 SE, as in Test F)."""
    assert res_g["all_axes_strictly_increasing"]
    for ax in ("x", "y", "z"):
        entry = res_g["axes"][ax]
        vals = entry["mse_list"]
        assert entry["strictly_increasing"], ax
        assert all(v2 > v1 for v1, v2 in zip(vals, vals[1:])), ax
        for p in entry["paired"]:
            assert p["diff"] > 5.0 * p["se"], (ax, p)
        assert 0.0 < vals[0] < 1.0, ax


def test_g_y_reproduces_test_f(res_g, res_f):
    """Same signal construction, same seed, same filter: Test G's
    y-axis MSEs at the delays shared with Test F (0, 1, 5) reproduce
    Test F's exactly.  (d = 20 is Test F's alone; Test G's ladder
    ends at 21.)"""
    for d in (0, 1, 5):
        assert abs(res_g["axes"]["y"]["mse"][str(d)]
                   - res_f["mse"][str(d)]) <= 1e-12, d


def test_g_split_half_y(res_g):
    """Split-half consistency check (same recording, not an
    independent replication): the strict delay ordering also holds
    on the first half of the span, paired differences decisive
    (measured margins exceed 100 SE; asserted at 5 SE)."""
    fh = res_g["axes"]["y"]["first_half"]
    assert res_g["y_first_half_strictly_increasing"]
    assert fh["strictly_increasing"]
    vals = fh["mse_list"]
    assert all(v2 > v1 for v1, v2 in zip(vals, vals[1:]))
    for p in fh["paired"]:
        assert p["diff"] > 5.0 * p["se"], p


def test_g_shape_vs_prop_711(res_g):
    """Qualitative shape comparison only -- nothing is fitted.  On
    every axis the empirical curve is monotone, its per-step
    increments are all positive, and they decline gently overall
    (measured last/first ratios 0.98-0.99), in the same direction
    as, but gentler than, the white-noise law's own decline over
    this ladder (0.968): at 0-21 ms both are near-linear, the law's
    saturation timescale being 500 samples."""
    for ax in ("x", "y", "z"):
        sh = res_g["axes"][ax]["shape"]
        assert sh["monotone"], ax
        assert all(v > 0.0 for v in sh["emp_increments_per_step"]), ax
        assert 0.9 < sh["emp_last_over_first"] < 1.0, ax
        assert 0.9 < sh["law_last_over_first"] < 1.0, ax
        assert sh["emp_last_over_first"] > sh["law_last_over_first"], ax


def test_g_reproducibility():
    """Same seed, same data -> the same MSEs on every axis, to 1e-12."""
    try:
        r1 = exp_g.run_test_g()
        r2 = exp_g.run_test_g()
    except FileNotFoundError:
        pytest.skip("Monado axis data not fetched "
                    "(python3 -m kfcg.fetch_monado + "
                    "python3 -m kfcg.fetch_monado_axes)")
    for ax in ("x", "y", "z"):
        for v1, v2 in zip(r1["axes"][ax]["mse_list"],
                          r2["axes"][ax]["mse_list"]):
            assert abs(v1 - v2) <= 1e-12, ax
