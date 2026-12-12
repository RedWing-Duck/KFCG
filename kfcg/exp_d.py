"""Test D -- nonlinear functionals Z (new in the Dec 2026 fix package).

Lemma 7.6a covers EVERY square-integrable Z measurable with respect to
s, but Tests A-C only exercise linear functionals Z = int g s.  Test D
tests genuinely nonlinear Z, where the ordering is not a restatement of
the linear battery.

(a) Z = s(0)^2 -- closed form.  The posterior is s(0)|Y ~ N(m, P) with
    P the channel's s(0) smoothing error and Var(m) = 1 - P.  Since
    E[Z|Y] = m^2 + P and Var(Z) = 2,
        err = 2 - Var(m^2 + P) = 2 - 2(1 - P)^2 = 4P - 2P^2.
    Exact, from the exact P values of Test A.

(b) Z = 1{s(0) > 0} -- closed form by one-dimensional quadrature:
        err = E[ Phi(m/sqrt(P)) (1 - Phi(m/sqrt(P))) ],
    the expected posterior variance of the indicator, with
    m ~ N(0, 1 - P).  Exact up to quadrature.

(c) Z = max_{t in [0,1]} s(t) -- no closed form; Monte Carlo only.
    Given a realised observation path, posterior samples of s are
    (Wiener posterior mean) + (independent error path with spectrum
    h_theta), drawn on the same periodic grid as Test A.  E[Z|Y] and
    Var(Z|Y) are estimated from K = 24 posterior samples per trial; the
    lemma's error for this Z is E[Var(Z|Y)].  Channels are compared by
    paired per-trial differences, with the two channels' posterior error
    paths coupled through common base normals (scaled by sqrt(h_theta))
    to reduce the variance of the difference.  Whether the pytest suite
    asserts the ordering for (c) is decided by the measured margin
    (assert only if the paired difference clears 3 SE); the numbers are
    reported either way in RESULTS.md.
"""

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from .spectra import Ss
from .exp_a import GARBLINGS, exact_table, _spectral_path, T_MC, N_MC


# ---------------------------------------------------------------------------
# (a) and (b): closed forms in the s(0) smoothing error P.
# ---------------------------------------------------------------------------

def err_square(P):
    """err for Z = s(0)^2 given s(0) smoothing error P: 4P - 2P^2."""
    return 4.0 * P - 2.0 * P * P


def err_indicator(P):
    """err for Z = 1{s(0) > 0}: E[Phi(m/sqrt(P))(1 - Phi(m/sqrt(P)))],
    m ~ N(0, 1 - P), by quadrature."""
    sd_m = np.sqrt(1.0 - P)
    sd = np.sqrt(P)

    def f(m):
        c = norm.cdf(m / sd)
        return norm.pdf(m / sd_m) / sd_m * c * (1.0 - c)

    val, _ = quad(f, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=200)
    return float(val)


def exact_nonlinear():
    """Rows: one per channel (theta2 and each garbling), with P and the
    two closed-form nonlinear errors."""
    base, rows = exact_table()
    chans = [("theta2 (white 0.5)", base["s(0)"])]
    for row in rows:
        chans.append((row["garbling"], row["errors"]["s(0)"]))
    out = []
    for name, P in chans:
        out.append(
            {"channel": name, "P": P,
             "err_square": err_square(P), "err_indicator": err_indicator(P)}
        )
    return out


# ---------------------------------------------------------------------------
# (c): path maximum by posterior sampling.
# ---------------------------------------------------------------------------

M_MAX = 80
K_POST = 24
SEED_MAX = 20261212


def _posterior_max_samples(y, ratio, h_w, dt, win, zbase):
    """K posterior samples of max_{t in [0,1]} s(t) given the path y.

    Posterior sample = Wiener smoother mean path + error path with
    spectrum h_w, the error path built from the shared base normals
    zbase (coupling across channels)."""
    N = len(y)
    shat = np.fft.irfft(ratio * np.fft.rfft(y), N)
    A = np.sqrt(N * h_w / dt) * zbase
    e = np.fft.irfft(A, N, axis=1)
    samp = shat[None, :] + e
    return samp[:, :win].max(axis=1)


def mc_max_path(m=M_MAX, k=K_POST, seed=SEED_MAX):
    rng = np.random.default_rng(seed)
    N = N_MC
    T = T_MC
    dt = T / N
    kk = np.arange(N // 2 + 1)
    w = 2.0 * np.pi * kk / T
    Ss_w = Ss(w)
    S2_w = np.full_like(w, 0.5)
    h2_w = Ss_w * S2_w / (Ss_w + S2_w)
    ratio2 = Ss_w / (Ss_w + S2_w)
    win = int(round(1.0 / dt)) + 1  # grid indices with t in [0, 1]
    nfreq = len(w)

    garb = []
    for gname, S_xi, _kind in GARBLINGS:
        S1_w = 0.5 + S_xi(w)
        h1_w = Ss_w * S1_w / (Ss_w + S1_w)
        ratio1 = Ss_w / (Ss_w + S1_w)
        garb.append({"name": gname, "xi_spec": S_xi(w), "h1_w": h1_w,
                     "ratio1": ratio1, "v1": [], "v2": [], "d": []})

    for _ in range(m):
        s = _spectral_path(rng, Ss_w, dt)
        eta2 = _spectral_path(rng, S2_w, dt)
        y2 = s + eta2
        # Shared base normals for the posterior error paths (coupling).
        zbase = np.empty((k, nfreq), dtype=complex)
        zbase[:, 0] = rng.standard_normal(k)
        zbase[:, -1] = rng.standard_normal(k)
        zbase[:, 1:-1] = (
            rng.standard_normal((k, nfreq - 2))
            + 1j * rng.standard_normal((k, nfreq - 2))
        ) / np.sqrt(2.0)
        z2 = _posterior_max_samples(y2, ratio2, h2_w, dt, win, zbase)
        v2 = float(z2.var(ddof=1))
        for gd in garb:
            xi = _spectral_path(rng, gd["xi_spec"], dt)
            y1 = y2 + xi
            z1 = _posterior_max_samples(y1, gd["ratio1"], gd["h1_w"], dt, win, zbase)
            v1 = float(z1.var(ddof=1))
            gd["v1"].append(v1)
            gd["v2"].append(v2)
            gd["d"].append(v1 - v2)

    out = {"m": m, "k": k, "garblings": {}}
    for gd in garb:
        d = np.asarray(gd["d"])
        dse = float(d.std(ddof=1) / np.sqrt(m))
        out["garblings"][gd["name"]] = {
            "mean_var_theta2": float(np.mean(gd["v2"])),
            "mean_var_theta1": float(np.mean(gd["v1"])),
            "diff_mean": float(d.mean()),
            "diff_se": dse,
            "diff_z": float(d.mean() / dse) if dse > 0 else float("inf"),
        }
    return out


def run_test_d(mc=True):
    return {"exact": exact_nonlinear(), "mc_max": mc_max_path() if mc else None}
