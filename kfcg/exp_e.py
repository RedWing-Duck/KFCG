"""Test E -- band-gap negative control (new in the Dec 2026 fix package).

Theorem 7.6 assumes Ss > 0 a.e.  Test E drops exactly that hypothesis
and shows the spectral characterisation breaking exactly there.

Construction: the signal spectrum is
    Ss0(omega) = 2/(1 + omega^2)  off the band B = [2, 3] (and [-3, -2]),
    Ss0(omega) = 0                on B.
Noise spectra: S2 = 0.5 (white); S1 = 0.6 off B, S1 = 0.25 on B.  So
S1 >= S2 at every frequency where the signal has energy, but S1 < S2 on
the whole band B, a set of positive measure: condition (ii) of
Theorem 7.6 is FALSE for the pair (theta1, theta2).

Predictions, all asserted in the pytest suite:
  (a) The smoothing errors are still ordered, err(theta1) >= err(theta2),
      for the whole standard battery of Test A: h = Ss0 S/(Ss0 + S)
      vanishes on B whatever S does there, and off B the usual
      monotonicity in S applies.
  (b) For a test functional g concentrated on B (approx-identity,
      L = 32, omega0 = 2.5), the two errors agree to quadrature
      tolerance (both are ~1e-57: the functional has essentially no
      variance, since the signal has no energy where g looks).
  (c) Condition (ii) fails by direct evaluation: min over B of
      (S1 - S2) = -0.25 < 0.

Conclusion (the only one claimed): the smoothing-error characterisation
of (ii) fails without the Ss > 0 hypothesis -- error ordering for all Z
cannot detect the noise ordering at frequencies where the signal has
no energy.  Nothing is claimed here about garbling (iv) in this
construction.
"""

import numpy as np
from scipy.integrate import quad

from .spectra import Ss
from .exp_a import BATTERY

BAND = (2.0, 3.0)


def _on_band(w):
    aw = np.abs(np.asarray(w, dtype=float))
    return (aw >= BAND[0]) & (aw <= BAND[1])


def Ss0(w):
    """Signal spectrum with a zero band on [2, 3] and [-3, -2]."""
    return np.where(_on_band(w), 0.0, Ss(w))


def S1_e(w):
    """Noise spectrum 1: 0.6 off the band, 0.25 on it."""
    return np.where(_on_band(w), 0.25, 0.6)


def S2_e(w):
    """Noise spectrum 2: white 0.5."""
    return 0.5 + 0.0 * np.asarray(w, dtype=float)


def _err_Ss0(ghat, S_theta, points=None):
    """(1/2pi) int |g-hat|^2 h d omega with h built from Ss0.

    Break points at the band edges 2 and 3 (plus any battery points) so
    quad respects the discontinuities."""
    pts = sorted(set([BAND[0], BAND[1]] + [p for p in (points or []) if 0 < p < 5.0]))

    def integrand(w):
        ss = float(Ss0(w))
        if ss <= 0.0:
            return 0.0
        st = float(S_theta(w))
        gv = ghat(w)
        return float(np.real(gv * np.conj(gv))) * (ss * st / (ss + st))

    kw = dict(epsabs=1e-13, epsrel=1e-12, limit=400)
    v1, _ = quad(integrand, 0.0, 5.0, points=pts, **kw)
    v2, _ = quad(integrand, 5.0, np.inf, **kw)
    return 2.0 * (v1 + v2) / (2.0 * np.pi)


def run_test_e():
    battery = []
    for name, gh, pts in BATTERY:
        e1 = _err_Ss0(gh, S1_e, points=pts)
        e2 = _err_Ss0(gh, S2_e, points=pts)
        battery.append({"name": name, "err1": e1, "err2": e2, "diff": e1 - e2})

    from .spectra import ghat_approx_identity

    gh_band = ghat_approx_identity(32, 2.5)
    b1 = _err_Ss0(gh_band, S1_e)
    b2 = _err_Ss0(gh_band, S2_e)

    grid = np.linspace(BAND[0], BAND[1], 1001)
    min_on_band = float(np.min(S1_e(grid) - S2_e(grid)))
    return {
        "battery": battery,
        "band_g": {"omega0": 2.5, "err1": b1, "err2": b2, "abs_diff": abs(b1 - b2)},
        "min_S1_minus_S2_on_band": min_on_band,
        "band": [BAND[0], BAND[1]],
    }
