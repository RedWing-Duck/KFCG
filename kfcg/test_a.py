"""Test A -- Lemma 7.6a by construction, plus a Monte Carlo realisation.

Lemma 7.6a (two-sided ordering): if Y' is measurable with respect to
sigma(Y_theta2) join sigma(U), with U independent of (s, Y_theta2), and
(s, Y') has the law of (s, Y_theta1), then for every square-integrable Z
measurable with respect to s,
    E[(Z - E[Z|Y'])^2] >= E[(Z - E[Z|Y_theta2])^2].

Here theta2 is white noise r2 = 0.5 and Y' is built by ADDING independent
noise xi to y2 (a garbling by construction).  The added noise has spectrum
S_xi, so S_theta1 = S_theta2 + S_xi >= S_theta2 pointwise, and the exact
smoothing errors are computed from the Chapter 7 formula.  The Monte Carlo
half simulates the actual estimation problem on a periodic grid and applies
the noncausal Wiener filter in the frequency domain.
"""

import numpy as np

from .spectra import (
    Ss,
    white,
    ou_spectrum,
    add_spectra,
    ghat_s0,
    ghat_time_gauss,
    ghat_approx_identity,
    smoothing_error,
)

R2 = 0.5

# Battery of test functionals Z = int g s.
BATTERY = [
    ("s(0)", ghat_s0, None),
    ("time-gauss tg=0.5", ghat_time_gauss(0.5), None),
    ("time-gauss tg=2", ghat_time_gauss(2.0), None),
    ("approx-id L=8 w0=0.5", ghat_approx_identity(8, 0.5), [0.5]),
    ("approx-id L=8 w0=1", ghat_approx_identity(8, 1.0), [1.0]),
    ("approx-id L=8 w0=3", ghat_approx_identity(8, 3.0), [3.0]),
    ("approx-id L=32 w0=0.5", ghat_approx_identity(32, 0.5), [0.5]),
    ("approx-id L=32 w0=1", ghat_approx_identity(32, 1.0), [1.0]),
    ("approx-id L=32 w0=3", ghat_approx_identity(32, 3.0), [3.0]),
]

# Garblings: (name, S_xi, kind) where kind drives the Monte Carlo.
GARBLINGS = [
    ("white rho=0.25", white(0.25), ("white", 0.25)),
    ("white rho=1.0", white(1.0), ("white", 1.0)),
    ("OU var=0.5 rate=2", ou_spectrum(0.5, 2.0), ("ou", 0.5, 2.0)),
]
NEAR_TRIVIAL = ("white rho=0.01", white(0.01), ("white", 0.01))


def exact_table():
    """Exact smoothing errors: rows = garblings, cols = battery members."""
    S2 = white(R2)
    base = {}
    for name, gh, pts in BATTERY:
        base[name] = smoothing_error(gh, S2, points=pts)
    rows = []
    for gname, S_xi, _kind in GARBLINGS + [NEAR_TRIVIAL]:
        S1 = add_spectra(S2, S_xi)
        errs = {}
        for name, gh, pts in BATTERY:
            errs[name] = smoothing_error(gh, S1, points=pts)
        rows.append({"garbling": gname, "errors": errs})
    return base, rows


# ---------------------------------------------------------------------------
# Monte Carlo: periodic FFT simulation on [0, T), N samples.
# ---------------------------------------------------------------------------

T_MC = 512.0
N_MC = 2 ** 15
M_MC = 300
SEED_MC = 20261211
MC_L = 32.0
MC_W0 = 1.0


def _spectral_path(rng, spec_values, dt):
    """Real stationary Gaussian path with the given spectrum at rfft freqs.

    A_k = sqrt(N S(w_k)/dt) z_k, z_0 and z_Nyquist real standard normal,
    other z_k complex with independent N(0, 1/2) parts; x = irfft(A).
    Then Var(x_j) = (1/T) sum_k S(w_k) ~ (1/2pi) int S(w) dw.
    """
    n = len(spec_values)  # N//2 + 1
    z = np.empty(n, dtype=complex)
    z[0] = rng.standard_normal()
    z[-1] = rng.standard_normal()
    if n > 2:
        z[1:-1] = (rng.standard_normal(n - 2) + 1j * rng.standard_normal(n - 2)) / np.sqrt(2.0)
    N = 2 * (n - 1)
    A = np.sqrt(N * spec_values / dt) * z
    return np.fft.irfft(A, N)


def _wiener_smooth(y, ratio):
    Y = np.fft.rfft(y)
    return np.fft.irfft(ratio * Y, len(y))


def monte_carlo(m=M_MC, seed=SEED_MC):
    rng = np.random.default_rng(seed)
    N = N_MC
    T = T_MC
    dt = T / N
    t = np.arange(N) * dt
    k = np.arange(N // 2 + 1)
    w = 2.0 * np.pi * k / T
    Ss_w = Ss(w)
    S2_w = np.full_like(w, R2)
    ratio2 = Ss_w / (Ss_w + S2_w)

    # g centred at T/2 (approx-identity member L=32, w0=1).
    u = t - T / 2.0
    g = np.exp(-((u / MC_L) ** 2)) * np.cos(MC_W0 * u)

    gh = ghat_approx_identity(MC_L, MC_W0)
    exact2 = smoothing_error(gh, white(R2), points=[MC_W0])

    results = {}
    # Pre-generate per-garbling spectra and ratios.
    garb_data = []
    for gname, S_xi, kind in GARBLINGS:
        S1_w = R2 + S_xi(w)
        ratio1 = Ss_w / (Ss_w + S1_w)
        if kind[0] == "white":
            xi_spec = np.full_like(w, kind[1])
        else:
            xi_spec = ou_spectrum(kind[1], kind[2])(w)
        exact1 = smoothing_error(gh, add_spectra(white(R2), S_xi), points=[MC_W0])
        garb_data.append((gname, xi_spec, ratio1, exact1))
        results[gname] = {"exact1": exact1, "sq1": [], "sq2": []}

    for _ in range(m):
        s = _spectral_path(rng, Ss_w, dt)
        eta2 = _spectral_path(rng, S2_w, dt)
        y2 = s + eta2
        Z = dt * np.dot(g, s)
        shat2 = _wiener_smooth(y2, ratio2)
        Zhat2 = dt * np.dot(g, shat2)
        e2 = (Z - Zhat2) ** 2
        for gname, xi_spec, ratio1, _exact1 in garb_data:
            xi = _spectral_path(rng, xi_spec, dt)
            yp = y2 + xi
            shat1 = _wiener_smooth(yp, ratio1)
            Zhat1 = dt * np.dot(g, shat1)
            results[gname]["sq1"].append((Z - Zhat1) ** 2)
            results[gname]["sq2"].append(e2)

    out = {"exact2": exact2, "m": m, "garblings": {}}
    for gname, _xi, _r, _e in garb_data:
        d = results[gname]
        sq1 = np.array(d["sq1"])
        sq2 = np.array(d["sq2"])
        out["garblings"][gname] = {
            "exact1": d["exact1"],
            "mc1": float(sq1.mean()),
            "se1": float(sq1.std(ddof=1) / np.sqrt(m)),
            "mc2": float(sq2.mean()),
            "se2": float(sq2.std(ddof=1) / np.sqrt(m)),
        }
    return out


def run_test_a(mc=True):
    base, rows = exact_table()
    res = {"base": base, "rows": rows, "mc": monte_carlo() if mc else None}
    return res


def check_exact(res):
    """Assert the lemma's inequality for every garbling and battery member."""
    base = res["base"]
    for row in res["rows"]:
        for name, e1 in row["errors"].items():
            assert e1 > base[name], (
                f"Test A violation: garbling {row['garbling']}, Z={name}: "
                f"err(theta1)={e1} <= err(theta2)={base[name]}"
            )
    return True


def check_mc(res):
    mc = res["mc"]
    exact2 = mc["exact2"]
    for gname, d in mc["garblings"].items():
        assert d["mc1"] > d["mc2"], f"MC ordering violated for {gname}"
        for mc_mean, se, exact in (
            (d["mc1"], d["se1"], d["exact1"]),
            (d["mc2"], d["se2"], exact2),
        ):
            tol = max(4.0 * se, 0.06 * exact)
            assert abs(mc_mean - exact) <= tol, (
                f"MC/exact mismatch for {gname}: mc={mc_mean}, exact={exact}, "
                f"se={se}, tol={tol}"
            )
    return True
