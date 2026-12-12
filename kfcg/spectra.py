"""Spectra and smoothing-error machinery for KFCG.

Conventions (Holder 2026, Final-1.1, Chapter 7):
  * Signal s: stationary Ornstein-Uhlenbeck, lambda = 1, Var(s) = 1, so
        Ss(omega) = 2 / (1 + omega^2).
  * Channel theta: y_theta = s + eta_theta, eta_theta stationary Gaussian,
    independent of s, with spectral density S_theta.
  * For Z = integral g(u) s(u) du the two-sided (smoothing) error is
        E[(Z - E[Z|Y_theta])^2]
            = (1/2 pi) * integral |g-hat(omega)|^2 h_theta(omega) d omega,
    with h_theta = Ss * S_theta / (Ss + S_theta) and the Fourier convention
        g-hat(omega) = integral g(u) e^{-i omega u} du.
"""

import numpy as np
from scipy.integrate import quad, trapezoid

LAM = 1.0
VAR_S = 1.0


def Ss(omega):
    """Signal spectral density: 2 / (1 + omega^2)."""
    w = np.asarray(omega, dtype=float)
    return 2.0 / (1.0 + w * w)


def white(r):
    """Constant (white noise) spectral density S(omega) = r."""

    def S(omega):
        return r + 0.0 * np.asarray(omega, dtype=float)

    return S


def ou_spectrum(var, rate):
    """OU noise spectrum: 2 * rate * var / (rate^2 + omega^2)."""

    def S(omega):
        w = np.asarray(omega, dtype=float)
        return 2.0 * rate * var / (rate * rate + w * w)

    return S


def add_spectra(Sa, Sb):
    def S(omega):
        return Sa(omega) + Sb(omega)

    return S


def h_of(S_theta):
    """h_theta(omega) = Ss * S_theta / (Ss + S_theta)."""

    def h(omega):
        s = Ss(omega)
        st = S_theta(omega)
        return s * st / (s + st)

    return h


# ---------------------------------------------------------------------------
# Test-function families g, via their analytic Fourier transforms g-hat.
# ---------------------------------------------------------------------------

def ghat_s0(omega):
    """Z = s(0): g = delta, so g-hat is identically 1."""
    return 1.0 + 0.0 * np.asarray(omega, dtype=float)


def ghat_time_gauss(tg):
    """g(u) = exp(-u^2 / (2 tg^2));  g-hat = tg sqrt(2 pi) exp(-omega^2 tg^2 / 2)."""

    def ghat(omega):
        w = np.asarray(omega, dtype=float)
        return tg * np.sqrt(2.0 * np.pi) * np.exp(-0.5 * (w * tg) ** 2)

    return ghat


def ghat_approx_identity(L, omega0):
    """g(u) = exp(-(u/L)^2) cos(omega0 u);

    g-hat(omega) = (L sqrt(pi) / 2) [exp(-(omega-omega0)^2 L^2 / 4)
                                     + exp(-(omega+omega0)^2 L^2 / 4)].
    As L -> infinity, |g-hat|^2 / L concentrates at +/- omega0.
    """

    def ghat(omega):
        w = np.asarray(omega, dtype=float)
        a = 0.25 * L * L
        return 0.5 * L * np.sqrt(np.pi) * (
            np.exp(-a * (w - omega0) ** 2) + np.exp(-a * (w + omega0) ** 2)
        )

    return ghat


# ---------------------------------------------------------------------------
# Smoothing error by quadrature.
# ---------------------------------------------------------------------------

def smoothing_error(ghat, S_theta, points=None):
    """(1/2 pi) integral |g-hat|^2 h_theta d omega over the whole line.

    The integrand is even in omega for every family used here, so we
    integrate over [0, inf) and double.
    """
    h = h_of(S_theta)

    def integrand(w):
        gv = ghat(w)
        return float(np.real(gv * np.conj(gv))) * float(h(w))

    kwargs = dict(epsabs=1e-13, epsrel=1e-12, limit=400)
    if points:
        # quad does not accept break points with an infinite bound: split.
        pts = sorted(p for p in points if p > 0)
        hi = pts[-1] + 2.0
        v1, _ = quad(integrand, 0.0, hi, points=pts, **kwargs)
        v2, _ = quad(integrand, hi, np.inf, **kwargs)
        val = v1 + v2
    else:
        val, _err = quad(integrand, 0.0, np.inf, **kwargs)
    return 2.0 * val / (2.0 * np.pi)


def smoothing_error_trapz(ghat, S_theta, wmax=60.0, n=240001):
    """Dense-trapezoid cross-check of smoothing_error on a finite grid."""
    w = np.linspace(0.0, wmax, n)
    gv = ghat(w)
    integrand = np.real(gv * np.conj(gv)) * h_of(S_theta)(w)
    return 2.0 * trapezoid(integrand, w) / (2.0 * np.pi)
