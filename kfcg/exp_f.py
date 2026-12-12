"""Test F -- measured-noise delay stress test.

**This is a measured-noise stress test, not a proof of the theorem.**

Design (John Holder's directive, drafted with ChatGPT at his direction,
Dec 11, 2026): take real recorded sensor noise, add it to a simulated
scalar OU signal with known truth, and replay the same noisy
observations at zero, one, and several samples of added delay.  Each
longer-delay stream is manufactured from the shorter one without
looking ahead -- a causal garbling by construction -- and every stream
is scored against the same current truth over the same held-out time
span.  It is the empirical cousin of Proposition 7.11 / Counterexample
7.12 of the thesis: delay degrades filtering, and the garbling must be
causal.  The noise is the recorded gyroscope y axis of a stationary
Samsung Odyssey+ headset (Monado SLAM Datasets, sequence
MOC13_imustatic, CC BY 4.0; see data/DATA-CARD.md and
kfcg/fetch_monado.py).  It is strongly coloured -- a narrowband tone
near 400 Hz and lag-1 autocorrelation about -0.72 -- which is the
point: real sensor noise, not the Gaussian white noise of the theory.

Setup (all choices fixed before scoring):

- Noise eta_k: the recorded segment (1,500,000 samples, nominal
  1,000 Hz), mean-subtracted.  Observations y_k = s_k + alpha * eta_k
  with alpha chosen so Var(alpha * eta) = 1.0, matching the signal
  variance (SNR 0 dB).
- Signal s: scalar OU, lambda = 1, Var(s) = 1, exact discretisation at
  dt = 1 ms (a = exp(-lambda dt), innovation variance 1 - a^2).  Its
  correlation time is 1 s = 1000 samples, so at this rate it is smooth
  from sample to sample; the delays below are 0-20 ms of staleness.
- Delays d in {0, 1, 5, 20} samples: stream_d(k) = y_{k-d} (zeros for
  k < d; the warmup lies in the unscored first half anyway).
- Filter: ONE fixed steady-state scalar Kalman filter, designed for
  the nominal model (OU lambda = 1, Var 1, white observation noise
  variance 1): steady-state gain from the discrete Riccati equation at
  dt = 0.001.  The same filter is applied to every delayed stream --
  this tests what delay does to a real deployed filter, so the gain is
  NOT redesigned per delay.
- Score: MSE of the causal estimate against the true s_k on the
  held-out second half of the span (samples 750,000-1,499,999), the
  same span for every delay; the first half doubles as filter warm-up.

Prediction (Proposition 7.11's mechanism): the held-out MSE is
strictly increasing in d.  The d = 0 MSE is also reported next to the
nominal model's steady-state error variance as a sanity anchor; a gap
is expected, because the recorded noise is coloured, not white.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import lfilter

DATA_PATH = (Path(__file__).resolve().parent.parent
             / "data" / "monado_gyro_axis.npy")

DT = 0.001
LAM = 1.0
VAR_S = 1.0
R_NOMINAL = 1.0
DELAYS = (0, 1, 5, 20)
SEED = 20261211
BLOCK = 10_000          # 10 s blocks for paired-difference SEs


def load_noise():
    """The recorded gyro segment, mean-subtracted, with its statistics."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found -- run `python3 -m kfcg.fetch_monado` "
            "to download the Monado segment (see data/DATA-CARD.md).")
    raw = np.load(DATA_PATH).astype(np.float64)
    eta = raw - raw.mean()
    var = float(eta.var())
    lag1 = float(np.corrcoef(eta[:-1], eta[1:])[0, 1])
    # where the power sits: Hann-windowed spectrum of the segment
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


def nominal_filter():
    """Steady-state Kalman gain for the nominal model, and its error
    variance (the sanity anchor)."""
    a = float(np.exp(-LAM * DT))
    q = VAR_S * (1.0 - a * a)
    Pp = float(solve_discrete_are(np.array([[a]]), np.array([[1.0]]),
                                  np.array([[q]]),
                                  np.array([[R_NOMINAL]]))[0, 0])
    K = Pp / (Pp + R_NOMINAL)
    return {"a": a, "q": q, "gain_K": float(K), "P_prior": Pp,
            "nominal_P": float((1.0 - K) * Pp)}


def simulate_signal(n, a, q, rng):
    """Exact-discretisation OU path with Var(s) = VAR_S, via lfilter:
    s_k = a s_{k-1} + w_k with w_0 ~ N(0, VAR_S), w_k ~ N(0, q)."""
    w = rng.normal(0.0, np.sqrt(q), n)
    w[0] = rng.normal(0.0, np.sqrt(VAR_S))
    return lfilter([1.0], [1.0, -a], w)


def run_test_f():
    eta, stats = load_noise()
    alpha = 1.0 / stats["std"]
    noise = alpha * eta
    n = len(eta)
    half = n // 2
    filt = nominal_filter()
    a, K = filt["a"], filt["gain_K"]

    rng = np.random.default_rng(SEED)
    s = simulate_signal(n, a, filt["q"], rng)
    y = s + noise

    mse = {}
    errs = {}
    for d in DELAYS:
        yd = np.concatenate([np.zeros(d), y])[:n] if d else y
        shat = lfilter([K], [1.0, -a * (1.0 - K)], yd)
        e = (shat - s)[half:]
        errs[d] = e
        mse[d] = float(np.mean(e ** 2))

    # paired differences vs d = 0, SE over 10 s blocks of the held-out span
    nb = (n - half) // BLOCK
    paired = []
    for d in DELAYS[1:]:
        diff = (errs[d] ** 2 - errs[0] ** 2)[: nb * BLOCK]
        bm = diff.reshape(nb, BLOCK).mean(axis=1)
        paired.append({
            "d": int(d),
            "diff": float(bm.mean()),
            "se": float(bm.std(ddof=1) / np.sqrt(nb)),
            "n_blocks": int(nb),
        })

    vals = [mse[d] for d in DELAYS]
    return {
        "available": True,
        "seed": SEED,
        "delays": [int(d) for d in DELAYS],
        "held_out_start": int(half),
        "data": stats,
        "alpha": float(alpha),
        "snr_db": 0.0,
        "filter": filt,
        "mse": {str(d): mse[d] for d in DELAYS},
        "mse_list": vals,
        "paired": paired,
        "strictly_increasing": bool(
            all(v2 > v1 for v1, v2 in zip(vals, vals[1:]))),
    }


def check(res):
    """Console summary lines for run_all.py (assertions live in tests/)."""
    if not res.get("available"):
        return ["Test F -- SKIPPED (Monado data not present)"]
    d = res["data"]
    lines = [
        f"noise: n={d['n_samples']}, var={d['variance']:.4e}, "
        f"lag1={d['lag1']:+.3f}, alpha={res['alpha']:.2f}",
    ]
    for dd, m in zip(res["delays"], res["mse_list"]):
        lines.append(f"  d={dd:>2} samples: held-out MSE = {m:.6f}")
    lines.append(
        f"nominal-model anchor P = {res['filter']['nominal_P']:.6f}; "
        f"strictly increasing: {res['strictly_increasing']}")
    return lines
