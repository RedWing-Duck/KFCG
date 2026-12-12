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

Fix package (Dec 2026): the sign chart is in fact exact in closed form.
Since D = Ss^2 (S_tau2 - S_tau1) / ((Ss + S_tau1)(Ss + S_tau2)) with a
positive outer factor,
    sign D(omega) = sign( (tau2 - tau1) (1 - tau1 tau2 omega^2) ),
because S_tau2 - S_tau1 = 2v (tau2 - tau1)(1 - tau1 tau2 omega^2) /
((1 + tau1^2 omega^2)(1 + tau2^2 omega^2)).  The interval certification
is kept as an independent check that the code matches the algebra, now
including every certified subinterval (agreement with sign_D_exact), and
the root at omega* is certified by endpoint signs on point intervals
(intermediate value theorem) instead of the old straddle check, which
certified nothing.  Uniqueness of the root follows from the factor
1 - tau1 tau2 omega^2 being strictly decreasing in omega for omega > 0.
"""

import numpy as np

from .spectra import ghat_approx_identity, smoothing_error
from . import certify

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


def sign_D_exact(tau1, tau2, w):
    """Exact sign of D(omega) = h_tau2 - h_tau1, from the identity

        sign D = sign( (tau2 - tau1) (1 - tau1 tau2 omega^2) ).

    Returns an int for scalar w, an integer array for array w.
    """
    val = (tau2 - tau1) * (1.0 - tau1 * tau2 * np.asarray(w, dtype=float) ** 2)
    s = np.sign(val)
    return int(s) if np.ndim(s) == 0 else s.astype(int)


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


def _D_iv(tau1, tau2):
    return certify.h_diff_iv(
        certify.matched_variance_iv(V, tau1), certify.matched_variance_iv(V, tau2)
    )


def _sign_agreement(tau1, tau2, subs):
    """Check every certified subinterval's enclosure sign against the
    closed-form sign at the subinterval midpoint."""
    n_checked = 0
    for a, b, enc_lo, enc_hi in subs:
        mid = 0.5 * (a + b)
        s_exact = sign_D_exact(tau1, tau2, mid)
        if enc_lo > 0.0:
            s_enc = 1
        elif enc_hi < 0.0:
            s_enc = -1
        else:
            s_enc = 0
        if s_enc == 0 or s_enc != s_exact:
            return False, n_checked
        n_checked += 1
    return True, n_checked


def certification():
    """Certified sign chart of D = h_tau2 - h_tau1 for each pair, the
    certified root at omega*, and the positive control (Test A's
    OU-garbled pair, h_theta1 - h_theta2 > 0)."""
    out = {"pairs": [], "positive_control": None}
    for tau1, tau2 in PAIRS:
        ws = omega_star(tau1, tau2)
        D = _D_iv(tau1, tau2)
        ok_lo, n_lo, subs_lo = certify.certify_band(D, 0.05, ws / 2.0, +1, collect=True)
        ok_hi, n_hi, subs_hi = certify.certify_band(D, 2.0 * ws, 20.0, -1, collect=True)
        agree_lo, nchk_lo = _sign_agreement(tau1, tau2, subs_lo)
        agree_hi, nchk_hi = _sign_agreement(tau1, tau2, subs_hi)
        # Root at omega*: endpoint signs on point intervals (IVT), on the
        # bracket [omega*/1.25, 1.25*omega*].  Uniqueness: the factor
        # 1 - tau1 tau2 omega^2 is strictly decreasing in omega > 0.
        root = certify.certify_root(D, ws / 1.25, ws * 1.25)
        root["exact_sign_lo"] = sign_D_exact(tau1, tau2, ws / 1.25)
        root["exact_sign_hi"] = sign_D_exact(tau1, tau2, ws * 1.25)
        out["pairs"].append(
            {
                "tau1": tau1,
                "tau2": tau2,
                "omega_star": ws,
                "band_lo_ok": ok_lo,
                "band_lo_n": n_lo,
                "band_hi_ok": ok_hi,
                "band_hi_n": n_hi,
                "sign_agree_lo": agree_lo,
                "sign_agree_hi": agree_hi,
                "sign_checked": nchk_lo + nchk_hi,
                "root": root,
            }
        )

    # Positive control: theta2 white 0.5; theta1 = white 0.5 + OU(0.5, 2).
    def S1_iv(w):
        return certify.white_iv(0.5)(w) + certify.ou_iv(0.5, 2.0)(w)

    Dpos = certify.h_diff_iv(certify.white_iv(0.5), S1_iv)
    ok, n = certify.certify_band(Dpos, 0.05, 30.0, +1)
    out["positive_control"] = {"ok": ok, "n": n, "band": [0.05, 30.0]}
    return out


def run_test_b():
    return {
        "crossing": crossing_and_signs(),
        "flip": flip(),
        "certification": certification(),
    }
