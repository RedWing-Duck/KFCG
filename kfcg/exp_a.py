"""Test A -- Lemma 7.6a by construction, plus a Monte Carlo realisation.

Lemma 7.6a (two-sided ordering): if Y' is measurable with respect to
sigma(Y_theta2) join sigma(U), with U independent of (s, Y_theta2), and
(s, Y') has the law of (s, Y_theta1), then for every square-integrable Z
measurable with respect to s,
    E[(Z - E[Z|Y'])^2] >= E[(Z - E[Z|Y_theta2])^2].

Here theta2 is white noise r2 = 0.5 and Y' is built by ADDING independent
noise xi to y2 (a garbling by construction).  The added noise has spectrum
S_xi, so S_theta1 = S_theta2 + S_xi >= S_theta2 pointwise, and the exact
smoothing errors are computed from the Chapter 7 formula.

Honest labelling (fix package, Dec 2026): because h is strictly
increasing in the noise spectrum (see the monotonicity lemma in
README.md), these exact comparisons are FORCED once S_theta1 >= S_theta2;
they are construction/integrator sanity checks, not evidence for the
lemma's probabilistic content.  The probative weight sits in the Monte
Carlo below (which realises the estimation problem), in Test B's flip,
and in Tests D and E.  The certified worst-case gap and ratio from
certify.worst_case_gap are reported alongside the battery.

Monte Carlo design (fix package): each simulated path yields SIXTEEN
translates of the test functional g around the periodic circle (spacing
32 time units, one circular correlation via FFT), so each path gives
~16 near-independent squared errors per channel.  Channels are compared
by PAIRED per-path differences (same s, same eta2, same translates),
reported as mean +/- SE of the difference.  The agreement target is the
exact error of the periodic grid problem, discrete_exact(), which
agrees with the continuum quadrature to ~1e-9; there is no tolerance
floor.  A second variant estimates the smoothing filter itself from
separate training paths (per-bin cross-spectrum over power spectrum)
and applies it to the test paths, so that variant does not use the
Chapter 7 formula anywhere.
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
from . import certify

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
# Certified worst case (certify.worst_case_gap) for the Test A garblings.
# ---------------------------------------------------------------------------

def _garbling_iv(kind):
    """Interval spectrum function of theta1 = theta2 + xi for a garbling."""
    if kind[0] == "white":
        return certify.white_iv(R2 + kind[1])
    # OU garbling: white R2 + OU(var, rate)
    ou = certify.ou_iv(kind[1], kind[2])
    base = certify.white_iv(R2)

    def S1(w):
        return base(w) + ou(w)

    return S1


def worst_case():
    """Certified ess inf (h1 - h2) and ess sup (h1 / h2) on omega in [0, 40],
    plus analytic tail bounds, per garbling.

    Tail (omega > 40), analytic: with S2 = 0.5 constant,
        h1 - h2 = Ss^2 (S1 - S2) / ((Ss + S1)(Ss + S2))
                <= Ss(omega)^2 * sup_{w>40}(S1 - S2) / (S1_min * S2)
    and Ss is decreasing, so the bound is evaluated at omega = 40; the gap
    density on the tail is below the band minimum's scale and tends to 0
    (h <= Ss -> 0).  For the ratio,
        h1/h2 - 1 = Ss (S1 - S2) / (S2 (Ss + S1)) <= Ss(omega) / S2,
    so on the tail the ratio is at most 1 + Ss(40)/0.5 = 1.0025, far below
    the band sup: the band sup IS the global sup for these garblings.
    """
    S2_iv = certify.white_iv(R2)
    out = []
    ss40 = float(Ss(40.0))
    for gname, _S_xi, kind in GARBLINGS + [NEAR_TRIVIAL]:
        wc = certify.worst_case_gap(_garbling_iv(kind), S2_iv, band=(0.0, 40.0))
        if kind[0] == "white":
            sup_diff = kind[1]
            s1_min = R2 + kind[1]
        else:
            # S_xi decreasing in omega: sup on the tail is S_xi(40).
            sup_diff = float(ou_spectrum(kind[1], kind[2])(40.0))
            s1_min = R2  # S1 >= R2 everywhere
        wc["garbling"] = gname
        wc["tail_gap_bound"] = ss40 * ss40 * sup_diff / (s1_min * R2)
        wc["tail_ratio_bound"] = 1.0 + ss40 / R2
        out.append(wc)
    return out


# ---------------------------------------------------------------------------
# Monte Carlo: periodic FFT simulation on [0, T), N samples.
# ---------------------------------------------------------------------------

T_MC = 512.0
N_MC = 2 ** 15
M_MC = 300
SEED_MC = 20261211
MC_L = 32.0
MC_W0 = 1.0
N_SHIFTS = 16
SHIFT_SPACING = 32.0  # time units between translates of g
N_TRAIN = 48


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


def _grid():
    """Frequencies, sampled g (centred at index 0), and translate indices."""
    N = N_MC
    T = T_MC
    dt = T / N
    t = np.arange(N) * dt
    k = np.arange(N // 2 + 1)
    w = 2.0 * np.pi * k / T
    u = ((t + T / 2.0) % T) - T / 2.0  # centred coordinate: g centred at 0
    g0 = np.exp(-((u / MC_L) ** 2)) * np.cos(MC_W0 * u)
    step = int(round(SHIFT_SPACING / dt))
    shifts = np.arange(N_SHIFTS) * step
    return w, dt, g0, shifts


def discrete_exact(g0, h_values, dt):
    """Exact smoothing error of the periodic-grid problem for sampled g0:
    (dt/N) * sum over the full DFT grid of |G_k|^2 h(w_k), computed from
    the rfft of g0 with the usual endpoint weights."""
    N = len(g0)
    G = np.fft.rfft(g0)
    weights = np.full(len(G), 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0
    return float((dt / N) * np.sum(weights * np.abs(G) ** 2 * h_values))


def _z_values(g0, path, dt, shifts):
    """Z at the translates of g: dt * circular correlation of g0 with path."""
    G = np.fft.rfft(g0)
    corr = np.fft.irfft(np.conj(G) * np.fft.rfft(path), len(g0))
    return dt * corr[shifts]


def _smooth_values(g0, y, filt, dt, shifts):
    shat = np.fft.irfft(filt * np.fft.rfft(y), len(y))
    return _z_values(g0, shat, dt, shifts)


def _train_filter(rng, S_w, Ss_w, dt, n_train=N_TRAIN):
    """Estimate the smoothing filter from training paths: per frequency
    bin, W_k = sum conj(Y_k) S_k / sum |Y_k|^2 over independent paths.
    Uses no closed-form spectrum ratio."""
    cross = np.zeros(len(Ss_w), dtype=complex)
    power = np.zeros(len(Ss_w))
    for _ in range(n_train):
        s = _spectral_path(rng, Ss_w, dt)
        eta = _spectral_path(rng, S_w, dt)
        Sf = np.fft.rfft(s)
        Yf = np.fft.rfft(s + eta)
        cross += np.conj(Yf) * Sf
        power += np.abs(Yf) ** 2
    return cross / power


def monte_carlo(m=M_MC, seed=SEED_MC):
    rng = np.random.default_rng(seed)
    w, dt, g0, shifts = _grid()
    Ss_w = Ss(w)
    S2_w = np.full_like(w, R2)
    h2_w = Ss_w * S2_w / (Ss_w + S2_w)
    ratio2 = Ss_w / (Ss_w + S2_w)

    gh = ghat_approx_identity(MC_L, MC_W0)
    exact2 = smoothing_error(gh, white(R2), points=[MC_W0])
    disc2 = discrete_exact(g0, h2_w, dt)

    # Estimated filters from a separate training stream.
    rng_train = np.random.default_rng(seed + 1)
    W2 = _train_filter(rng_train, S2_w, Ss_w, dt)

    garb_data = []
    for gname, S_xi, kind in GARBLINGS:
        S1_w = R2 + S_xi(w)
        h1_w = Ss_w * S1_w / (Ss_w + S1_w)
        ratio1 = Ss_w / (Ss_w + S1_w)
        if kind[0] == "white":
            xi_spec = np.full_like(w, kind[1])
        else:
            xi_spec = ou_spectrum(kind[1], kind[2])(w)
        exact1 = smoothing_error(gh, add_spectra(white(R2), S_xi), points=[MC_W0])
        disc1 = discrete_exact(g0, h1_w, dt)
        W1 = _train_filter(rng_train, S1_w, Ss_w, dt)
        garb_data.append(
            {
                "name": gname,
                "xi_spec": xi_spec,
                "ratio1": ratio1,
                "W1": W1,
                "exact1": exact1,
                "disc1": disc1,
                "e1": [], "e2": [], "d": [],
                "ee1": [], "ee2": [], "de": [],
            }
        )

    for _ in range(m):
        s = _spectral_path(rng, Ss_w, dt)
        eta2 = _spectral_path(rng, S2_w, dt)
        y2 = s + eta2
        Z = _z_values(g0, s, dt, shifts)
        e2 = (Z - _smooth_values(g0, y2, ratio2, dt, shifts)) ** 2
        ee2 = (Z - _smooth_values(g0, y2, W2, dt, shifts)) ** 2
        for gd in garb_data:
            xi = _spectral_path(rng, gd["xi_spec"], dt)
            y1 = y2 + xi
            e1 = (Z - _smooth_values(g0, y1, gd["ratio1"], dt, shifts)) ** 2
            ee1 = (Z - _smooth_values(g0, y1, gd["W1"], dt, shifts)) ** 2
            gd["e1"].append(float(e1.mean()))
            gd["e2"].append(float(e2.mean()))
            gd["d"].append(float(e1.mean() - e2.mean()))
            gd["ee1"].append(float(ee1.mean()))
            gd["ee2"].append(float(ee2.mean()))
            gd["de"].append(float(ee1.mean() - ee2.mean()))

    def stats(a):
        a = np.asarray(a)
        return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))

    out = {"m": m, "n_shifts": N_SHIFTS, "exact2": exact2, "discrete2": disc2,
           "garblings": {}}
    for gd in garb_data:
        mc1, se1 = stats(gd["e1"])
        mc2, se2 = stats(gd["e2"])
        dm, dse = stats(gd["d"])
        em1, ese1 = stats(gd["ee1"])
        em2, ese2 = stats(gd["ee2"])
        edm, edse = stats(gd["de"])
        out["garblings"][gd["name"]] = {
            "exact1": gd["exact1"],
            "discrete1": gd["disc1"],
            "mc1": mc1, "se1": se1,
            "mc2": mc2, "se2": se2,
            "diff_mean": dm, "diff_se": dse,
            "diff_z": dm / dse if dse > 0 else float("inf"),
            "est1": em1, "est1_se": ese1,
            "est2": em2, "est2_se": ese2,
            "est_diff_mean": edm, "est_diff_se": edse,
            "est_diff_z": edm / edse if edse > 0 else float("inf"),
        }
    return out


def run_test_a(mc=True):
    base, rows = exact_table()
    res = {"base": base, "rows": rows, "worst_case": worst_case(),
           "mc": monte_carlo() if mc else None}
    return res
