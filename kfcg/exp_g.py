"""Test G -- measured-noise delay stress test, extended: three axes,
a finer delay ladder, a split-half check, and a shape comparison.

**This is a measured-noise stress test, not a proof of the theorem.**

Test G extends Test F along the axes its own fence named.  Test F ran
one gyroscope axis (y) of the stationary Monado recording
``MOC13_imustatic`` at delays {0, 1, 5, 20}; Test G runs

- **all three gyro axes** (x, y, z) of the same recording, over the
  same segment (samples 1,200,000-2,699,999; x and z fetched by
  ``kfcg/fetch_monado_axes.py``, which re-extracts y as well and
  verifies it bit-for-bit against Test F's trace before writing
  anything),
- **a finer delay ladder**, d in {0, 1, 2, 3, 5, 8, 13, 21} samples,
- **a split-half consistency check** on the y axis: the same runs
  scored on the first half of the span as well as the held-out second
  half (same recording, so this is a consistency check, not an
  independent replication),
- **a shape comparison**: the empirical MSE(d) curve's shape against
  the shape of thesis Proposition 7.11's white-noise delay law
  ``P(d) = F - exp(-2 lambda d) (F - sigma_*^2)``, evaluated at the
  known parameters (lambda = 1, F = 1, sigma_*^2 = the nominal
  filter's steady-state error variance).  The white-noise formula is
  NOT fitted to the coloured-noise data -- no parameter is estimated
  from the empirical curve, and no fitted lambda is reported.  Only
  shapes are compared: monotonicity, and whether the per-step
  increments shrink with d (concavity / saturation) as the law's do.

Protocol per axis, identical to Test F: the axis's recorded segment is
mean-subtracted and scaled to unit variance (alpha = 1/std), added to
the same simulated OU signal (lambda = 1, Var 1, exact discretisation
at dt = 1 ms, seed 20261211 -- the same construction as Test F, so the
y-axis numbers at d in {0, 1, 5, 20} reproduce Test F's exactly), and
replayed through the SAME fixed steady-state scalar Kalman filter
(nominal white-noise design, gain from ``exp_f.nominal_filter()``),
never re-tuned per axis or per delay.  The nominal model is identical
for every axis precisely because each axis's noise is scaled to unit
variance.  Delays are causal: stream_d(k) = y_{k-d}, zeros before the
start.  Scores are MSE against the true s over the held-out second
half (samples 750,000-1,499,999), with paired differences against
d = 0 and standard errors over 10 s blocks, as in Test F.  The
first-half score includes the filter's brief start-up transient (the
estimate starts at 0 while s starts in stationarity); the transient
is a few dozen samples of 750,000 and is identical in construction
for every delay.

The three axes have different noise character (measured, before any
filtering; see RESULTS.md): y is the tone-dominated outlier of Test F
(lag-1 about -0.72, ~97% of power in 300-450 Hz), while x and z carry
~50x less variance, are only weakly coloured (lag-1 about -0.21 and
-0.05), and spread their power broadly across 50-500 Hz.  Whether
Proposition 7.11's mechanism -- an observation delayed is information
made stale -- survives on all three is the question; the axes are
reported separately and a failure on any axis is reported as one.
"""

from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .exp_f import BLOCK, DT, LAM, SEED, VAR_S, nominal_filter, simulate_signal

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AXIS_PATHS = {
    "x": DATA_DIR / "monado_gyro_axis_x.npy",
    "y": DATA_DIR / "monado_gyro_axis.npy",
    "z": DATA_DIR / "monado_gyro_axis_z.npy",
}
DELAYS = (0, 1, 2, 3, 5, 8, 13, 21)


def load_noise(path):
    """One recorded gyro segment, mean-subtracted, with its statistics
    (the same statistics, computed the same way, as exp_f.load_noise)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found -- run `python3 -m kfcg.fetch_monado` "
            "(y axis) and `python3 -m kfcg.fetch_monado_axes` (x, z); "
            "see data/DATA-CARD.md.")
    raw = np.load(path).astype(np.float64)
    eta = raw - raw.mean()
    var = float(eta.var())
    lag1 = float(np.corrcoef(eta[:-1], eta[1:])[0, 1])
    x = eta * np.hanning(len(eta))
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(eta), d=DT)
    bands = {}
    edges = [(0.0, 1.0), (1.0, 50.0), (50.0, 300.0), (300.0, 450.0),
             (450.0, 500.0)]
    for lo, hi in edges:
        m = (f >= lo) & (f < hi)
        bands[f"{lo:g}-{hi:g} Hz"] = float(P[m].sum() / P.sum())
    peak = float(f[1 + np.argmax(P[1:])])
    return eta, {
        "n_samples": int(len(raw)),
        "raw_mean": float(raw.mean()),
        "variance": var,
        "std": float(eta.std()),
        "lag1": lag1,
        "band_fractions": bands,
        "peak_freq_hz": peak,
    }


def _paired(errs, span_lo, span_hi):
    """Paired differences vs d = 0 over one scored span, SE over blocks."""
    nb = (span_hi - span_lo) // BLOCK
    out = []
    for d in DELAYS[1:]:
        diff = (errs[d] ** 2 - errs[0] ** 2)[span_lo: span_lo + nb * BLOCK]
        bm = diff.reshape(nb, BLOCK).mean(axis=1)
        out.append({
            "d": int(d),
            "diff": float(bm.mean()),
            "se": float(bm.std(ddof=1) / np.sqrt(nb)),
            "n_blocks": int(nb),
        })
    return out


def _shape(mse_list, filt):
    """Shape of the empirical MSE(d) curve vs Proposition 7.11's law.

    The law is evaluated at the KNOWN parameters only (lambda = LAM,
    F = VAR_S, sigma_*^2 = the nominal filter's steady-state error
    variance, delay time = d * DT); nothing is fitted.  Per-step
    increments are compared interval by interval."""
    ds = list(DELAYS)
    emp_inc = [(mse_list[i + 1] - mse_list[i]) / (ds[i + 1] - ds[i])
               for i in range(len(ds) - 1)]
    p_star = filt["nominal_P"]

    def law(d):
        return VAR_S - np.exp(-2.0 * LAM * (d * DT)) * (VAR_S - p_star)

    law_vals = [float(law(d)) for d in ds]
    law_inc = [(law_vals[i + 1] - law_vals[i]) / (ds[i + 1] - ds[i])
               for i in range(len(ds) - 1)]
    return {
        "monotone": bool(all(v2 > v1 for v1, v2
                             in zip(mse_list, mse_list[1:]))),
        "emp_increments_per_step": [float(v) for v in emp_inc],
        "law_increments_per_step": [float(v) for v in law_inc],
        "emp_last_over_first": float(emp_inc[-1] / emp_inc[0]),
        "law_last_over_first": float(law_inc[-1] / law_inc[0]),
        "emp_increments_shrinking": bool(
            all(b < a for a, b in zip(emp_inc, emp_inc[1:]))),
        "law_P_at_delays": law_vals,
    }


def run_test_g():
    filt = nominal_filter()
    a, K = filt["a"], filt["gain_K"]

    axes = {}
    s = None
    for axis, path in AXIS_PATHS.items():
        eta, stats = load_noise(path)
        n = len(eta)
        half = n // 2
        if s is None:
            # the same signal construction (and seed) as Test F
            rng = np.random.default_rng(SEED)
            s = simulate_signal(n, a, filt["q"], rng)
        alpha = 1.0 / stats["std"]
        y = s + alpha * eta

        errs = {}
        mse = {}
        for d in DELAYS:
            yd = np.concatenate([np.zeros(d), y])[:n] if d else y
            shat = lfilter([K], [1.0, -a * (1.0 - K)], yd)
            e = shat - s
            errs[d] = e
            mse[d] = float(np.mean(e[half:] ** 2))
        vals = [mse[d] for d in DELAYS]

        entry = {
            "data": stats,
            "alpha": float(alpha),
            "mse": {str(d): mse[d] for d in DELAYS},
            "mse_list": vals,
            "paired": _paired(errs, half, n),
            "strictly_increasing": bool(
                all(v2 > v1 for v1, v2 in zip(vals, vals[1:]))),
            "shape": _shape(vals, filt),
        }
        if axis == "y":
            first = [float(np.mean(errs[d][:half] ** 2)) for d in DELAYS]
            entry["first_half"] = {
                "mse_list": first,
                "paired": _paired(errs, 0, half),
                "strictly_increasing": bool(
                    all(v2 > v1 for v1, v2 in zip(first, first[1:]))),
            }
        axes[axis] = entry

    return {
        "available": True,
        "seed": SEED,
        "delays": [int(d) for d in DELAYS],
        "filter": filt,
        "axes": axes,
        "all_axes_strictly_increasing": bool(
            all(ax["strictly_increasing"] for ax in axes.values())),
        "y_first_half_strictly_increasing": bool(
            axes["y"]["first_half"]["strictly_increasing"]),
    }


def check(res):
    """Console summary lines for run_all.py (assertions live in tests/)."""
    if not res.get("available"):
        return ["Test G -- SKIPPED (Monado axis data not present)"]
    lines = []
    for axis, ax in res["axes"].items():
        d = ax["data"]
        lines.append(
            f"axis {axis}: var={d['variance']:.4e}, lag1={d['lag1']:+.3f}, "
            f"alpha={ax['alpha']:.2f}, strictly increasing: "
            f"{ax['strictly_increasing']}")
        for dd, m in zip(res["delays"], ax["mse_list"]):
            lines.append(f"  d={dd:>2} samples: held-out MSE = {m:.6f}")
    fh = res["axes"]["y"]["first_half"]
    lines.append(
        f"y first half: strictly increasing: {fh['strictly_increasing']} "
        f"({fh['mse_list'][0]:.6f} -> {fh['mse_list'][-1]:.6f})")
    return lines
