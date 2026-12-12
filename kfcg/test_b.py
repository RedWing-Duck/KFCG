"""Test B -- spectral crossing, the exhibited flip, and certified signs.

Theorem 7.6: for additive Gaussian noise channels with Ss > 0 a.e., the
conditions (i) causal garbling, (ii) S_theta1 >= S_theta2 a.e., (iii) garbling
by adding independent stationary Gaussian noise, (iv) whole-path garbling are
equivalent.  The proof's key formula makes the two-sided error of
Z = int g s equal to (1/2pi) int |g-hat|^2 h_theta, h_theta = Ss S_theta/(Ss+S_theta),
and the approximate-identity family concentrated at +/- omega0 turns the
spectral ordering into the error ordering.

The matched-variance family (thesis Proposition 7.7(c))
    S_tau(omega) = 2 v tau / (1 + tau^2 omega^2),   v = 0.05,
has every pair crossing: S_tau1 = S_tau2 exactly at omega* = 1/sqrt(tau1 tau2).
By Theorem 7.6 no two values are ordered by any garbling.  Test B verifies
the crossing, exhibits the flip of the error ordering between a
low-frequency and a high-frequency test functional, and CERTIFIES the sign
chart of D(omega) = h_tau2 - h_tau1 with interval arithmetic.
"""

import numpy as np

from .spectra import Ss, white, ou_spectrum, add_spectra, ghat_approx_identity, smoothing_error
from .certify import Interval, matched_variance_iv, h_iv, ou_iv, white_iv, certify_band

V = 0.05
PAIRS = [(0.25, 1.0), (1.0, 4.0), (0.25, 4.0)]
L_FLIP = 32.0


def S_tau(tau):
    def S(omega):
        w = np.asarray(omega, dtype=float)
        return 2.0 * V * tau / (1.0 + (tau * w) ** 2)

    return S


def omega_star(tau1, tau2):
    return 1.0 / np.sqrt(tau1 * tau2)


def crossing_and_signs():
    """Verify the crossing location and the sign pattern of S_tau2 - S_tau1."""
    out = []
    grid = np.concatenate(
        [np.linspace(0.01, 30.0, 4001), np.logspace(-2, 1.5, 2000)]
    )
    for tau1, tau2 in PAIRS:
        ws = omega_star(tau1, tau2)
        d_at_star = float(S_tau(tau2)(ws) - S_tau(tau1)(ws))
        # Sign checks on dense grids below and above omega*.
        below = grid[grid < ws * 0.999]
        above = grid[grid > ws * 1.001]
        d_below = S_tau(tau2)(below) - S_tau(tau1)(below)
        d_above = S_tau(tau2)(above) - S_tau(tau1)(above)
        out.append(
            {
                "tau1": tau1,
                "tau2": tau2,
                "omega_star": ws,
                "D_at_star": d_at_star,
                "min_below": float(d_below.min()),  # tau2 > tau1 expected: > 0
                "max_above": float(d_above.max()),  # above: < 0 expected
            }
        )
    return out


def flip():
    """Exhibit the flip: sign of err(tau1) - err(tau2) reverses with omega0."""
    out = []
    for tau1, tau2 in PAIRS:
        ws = omega_star(tau1, tau2)
        row = {"tau1": tau1, "tau2": tau2, "omega_star": ws}
        for label, w0 in (("low", ws / 3.0), ("high", 3.0 * ws)):
            gh = ghat_approx_identity(L_FLIP, w0)
            e1 = smoothing_error(gh, S_tau(tau1), points=[w0])
            e2 = smoothing_error(gh, S_tau(tau2), points=[w0])
            row[label] = {"omega0": w0, "err_tau1": e1, "err_tau2": e2, "diff": e1 - e2}
        out.append(row)
    return out


def _h_diff_iv(Sa_iv, Sb_iv):
    """Enclosure of h_b - h_a in the factored, cancellation-free form

        h_b - h_a = Ss^2 (S_b - S_a) / ((Ss + S_a)(Ss + S_b)),

    which follows from h = Ss S/(Ss + S).  Evaluating h_b - h_a naively
    suffers the interval dependency problem (the shared Ss interval is
    treated as independent in the two terms); the factored form does not.
    """
    from .certify import Ss_iv

    def D(w):
        ss = Ss_iv(w)
        sa = Sa_iv(w)
        sb = Sb_iv(w)
        return ss * ss * (sb - sa) / ((ss + sa) * (ss + sb))

    return D


def _D_iv(tau1, tau2):
    return _h_diff_iv(matched_variance_iv(V, tau1), matched_variance_iv(V, tau2))


def certification():
    """Certified sign chart of D = h_tau2 - h_tau1 for each pair, plus the
    positive control (Test A's OU-garbled pair, h_theta1 - h_theta2 > 0)."""
    out = {"pairs": [], "positive_control": None}
    for tau1, tau2 in PAIRS:
        ws = omega_star(tau1, tau2)
        D = _D_iv(tau1, tau2)
        ok_lo, n_lo = certify_band(D, 0.05, ws / 2.0, +1)
        ok_hi, n_hi = certify_band(D, 2.0 * ws, 20.0, -1)
        # Bracket on omega*: width 0.05 * omega*, enclosure must straddle 0.
        half = 0.025 * ws
        blo, bhi = ws - half, ws + half
        enc = D(Interval(blo, bhi))
        straddles = enc.lo < 0.0 < enc.hi
        out["pairs"].append(
            {
                "tau1": tau1,
                "tau2": tau2,
                "omega_star": ws,
                "band_lo_ok": ok_lo,
                "band_lo_n": n_lo,
                "band_hi_ok": ok_hi,
                "band_hi_n": n_hi,
                "bracket": (blo, bhi),
                "bracket_width_rel": (bhi - blo) / ws,
                "bracket_enclosure": (enc.lo, enc.hi),
                "bracket_straddles": straddles,
            }
        )

    # Positive control: theta2 white 0.5; theta1 = white 0.5 + OU(0.5, 2).
    def S1_iv(w):
        return white_iv(0.5) + ou_iv(0.5, 2.0)(w)

    def S2_iv(w):
        return white_iv(0.5)

    Dpos = _h_diff_iv(S2_iv, S1_iv)

    ok, n = certify_band(Dpos, 0.05, 30.0, +1)
    out["positive_control"] = {"ok": ok, "n": n, "band": (0.05, 30.0)}
    return out


def run_test_b():
    return {
        "crossing": crossing_and_signs(),
        "flip": flip(),
        "certification": certification(),
    }


def check(res):
    for row in res["crossing"]:
        assert abs(row["D_at_star"]) < 1e-10, row
        assert row["min_below"] > 0.0, row
        assert row["max_above"] < 0.0, row
    for row in res["flip"]:
        # low-frequency g: tau2 worse (err_tau2 > err_tau1) -> diff < 0
        assert row["low"]["diff"] < 0.0, row
        # high-frequency g: tau1 worse -> diff > 0
        assert row["high"]["diff"] > 0.0, row
    cert = res["certification"]
    for p in cert["pairs"]:
        assert p["band_lo_ok"] and p["band_hi_ok"], p
        assert p["bracket_straddles"], p
        assert p["bracket_width_rel"] <= 0.05 + 1e-12, p
    assert cert["positive_control"]["ok"]
    return True
