"""Test C -- the causal (filtering) version.

Theorem 7.2: a causal garbling of theta1 from theta2 implies the filtering
(Kalman-Bucy) error ordering P(theta2) <= P(theta1).  Theorem 7.6's proof
applies Lemma 7.6a at each t with the causal sigma-fields.  Test C checks
the filtering consequence numerically.

Part 1: theta2 white r2 = 0.5 (closed form P2 = -0.5 + sqrt(1.25), also
recovered by the Yovits-Jackson formula); the garbled channel
y' = y2 + xi with xi OU(var 0.5, rate 2) is handled by state augmentation
and the continuous algebraic Riccati equation (CARE).  The Monte Carlo
simulates the EXACTLY discretised model and is judged against that
model's own discrete Riccati steady state (solve_discrete_are), at a
4*SE tolerance over 24 runs -- not against the continuous CARE at a
fixed percentage.  The discrete target is separately shown to converge
to the CARE value as dt -> 0 (first order in dt).

Part 2 (thesis section 6.2 scale: lambda = 1, Sigma = 0.01, Var(s) =
0.01, v = 0.05): the matched-variance filtering error P(tau) has the
closed form (fix package, Dec 2026; from the review by Claude, verified
by reproduction before adoption)

    P(tau) = 2ab / (a + b + sqrt(a^2 + b^2 + ab (tau + 1/tau))),
    a = Var(s) = 0.01, b = v = 0.05,

which PROVES the printed witness P(1) = ab/(a+b) = 1/120, the unique
maximum at tau = 1 (since tau + 1/tau >= 2 with equality only at
tau = 1), the non-monotonicity, and the exact symmetry
P(tau) = P(1/tau).  Intuition: at tau = 1 the signal and noise have the
same spectral shape, so past data cannot separate them.  The Riccati
iteration on the exactly discretised augmented system is kept only as a
code check against the closed form.  It uses plain fixed-point iteration
with a documented cap: the standard doubling (repeated-squaring) solver
for the discrete Riccati equation assumes a nonsingular measurement
noise covariance, while Part 2's observation is noiseless (R = 0), so
the doubling form does not apply directly; with the closed form as the
authority, the iteration only needs to be a trustworthy check.
"""

import numpy as np
from scipy.linalg import solve_continuous_are, solve_discrete_are, expm
from scipy.integrate import quad

from .spectra import Ss

# ------------------------------- Part 1 ------------------------------------

R2 = 0.5
P2_CLOSED = -0.5 + np.sqrt(1.25)  # 0.6180339887498949 = (sqrt(5)-1)/2

_A1 = np.diag([-1.0, -2.0])       # state (s, xi): rates 1 and 2
_Q1 = np.diag([2.0, 2.0])         # s: OU var 1 rate 1; xi: OU var 0.5 rate 2
_C1 = np.array([1.0, 1.0])        # garbled channel observes s + xi
_C2 = np.array([1.0, 0.0])        # clean channel observes s


def care_part1():
    """P1 = filtering error variance of s for the garbled channel, via CARE."""
    C = _C1.reshape(1, 2)
    X = solve_continuous_are(_A1, C.T.copy(), _Q1, np.array([[R2]]))
    return float(X[0, 0])


def yovits_jackson():
    """P(theta2) by the Yovits-Jackson formula,
    P = (r/2pi) int log(1 + Ss(w)/r) dw,  r = 0.5,
    an independent route to (sqrt(5) - 1)/2."""
    val, _ = quad(
        lambda w: np.log(1.0 + float(Ss(w)) / R2),
        -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=400,
    )
    return float(R2 / (2.0 * np.pi) * val)


def _exact_discretisation(A, Q, dt):
    n = A.shape[0]
    M = np.zeros((2 * n, 2 * n))
    M[:n, :n] = -A
    M[:n, n:] = Q
    M[n:, n:] = A.T
    E = expm(M * dt)
    Phi = E[n:, n:].T
    Qd = Phi @ E[:n, n:]
    return Phi, 0.5 * (Qd + Qd.T)


def discrete_target(C, dt):
    """Steady-state FILTERED error variance of s for the exactly
    discretised model (state (s, xi), observation y = C x + v with
    v of variance R2/dt, the sampled white noise), via
    solve_discrete_are for the predicted covariance plus one update."""
    Phi, Qd = _exact_discretisation(_A1, _Q1, dt)
    Rd = R2 / dt
    X = solve_discrete_are(Phi.T, C.reshape(2, 1), Qd, np.array([[Rd]]))
    S = float(C @ X @ C) + Rd
    Pf = X - np.outer(X @ C, C @ X) / S
    return float(Pf[0, 0])


def _steady_gain(C, dt):
    """Steady-state Kalman gain of the exactly discretised model."""
    Phi, Qd = _exact_discretisation(_A1, _Q1, dt)
    Rd = R2 / dt
    X = solve_discrete_are(Phi.T, C.reshape(2, 1), Qd, np.array([[Rd]]))
    S = float(C @ X @ C) + Rd
    return Phi, Qd, (X @ C) / S


def mc_part1(runs=24, seed=20261211, dt=0.002, burn=25.0, horizon=150.0):
    """Monte Carlo of the exactly discretised model, vectorised across
    runs.  One state path per run drives both channels (common random
    numbers); the observation noises are independent across channels.
    Filters run at their steady-state gains; burn-in discards the
    transient.  Per-run MSEs give an honest mean +/- SE across runs."""
    rng = np.random.default_rng(seed)
    Phi, Qd, K1 = _steady_gain(_C1, dt)
    _, _, K2 = _steady_gain(_C2, dt)
    L = np.linalg.cholesky(Qd)
    Rd = R2 / dt
    sq_Rd = np.sqrt(Rd)
    n_burn = int(round(burn / dt))
    n_steps = int(round(horizon / dt))
    total = n_burn + n_steps

    x = np.zeros((runs, 2))
    x[:, 0] = rng.standard_normal(runs)          # s(0) ~ N(0, 1)
    x[:, 1] = np.sqrt(0.5) * rng.standard_normal(runs)  # xi(0) ~ N(0, 0.5)
    m1 = np.zeros((runs, 2))
    m2 = np.zeros((runs, 2))
    acc1 = np.zeros(runs)
    acc2 = np.zeros(runs)
    IKC1 = np.eye(2) - np.outer(K1, _C1)
    IKC2 = np.eye(2) - np.outer(K2, _C2)
    for k in range(total):
        x = x @ Phi.T + rng.standard_normal((runs, 2)) @ L.T
        y1 = x @ _C1 + sq_Rd * rng.standard_normal(runs)
        y2 = x @ _C2 + sq_Rd * rng.standard_normal(runs)
        m1 = (m1 @ Phi.T) @ IKC1.T + np.outer(y1, K1)
        m2 = (m2 @ Phi.T) @ IKC2.T + np.outer(y2, K2)
        if k >= n_burn:
            acc1 += (m1[:, 0] - x[:, 0]) ** 2
            acc2 += (m2[:, 0] - x[:, 0]) ** 2
    a = acc2 / n_steps
    b = acc1 / n_steps

    def ms(v):
        return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))

    m2m, m2se = ms(a)
    m1m, m1se = ms(b)
    return {
        "runs": runs,
        "dt": dt,
        "mse_theta2_per_run": a.tolist(),
        "mse_theta1_per_run": b.tolist(),
        "mse_theta2": m2m, "se_theta2": m2se,
        "mse_theta1": m1m, "se_theta1": m1se,
        "target_theta2": discrete_target(_C2, dt),
        "target_theta1": discrete_target(_C1, dt),
    }


def discrete_convergence():
    """The discrete Riccati targets tend to the continuous values as
    dt -> 0 (first order: the gap roughly halves when dt halves)."""
    rows = []
    for dt in (4e-3, 2e-3, 1e-3, 5e-4):
        t2 = discrete_target(_C2, dt)
        t1 = discrete_target(_C1, dt)
        rows.append(
            {"dt": dt, "target_theta2": t2, "target_theta1": t1,
             "gap_theta2": abs(t2 - P2_CLOSED), "gap_theta1": abs(t1 - care_part1())}
        )
    return rows


# ------------------------------- Part 2 ------------------------------------

TAUS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0]
V2 = 0.05
VAR_S2 = 0.01
P_TAU1_WITNESS = 1.0 / 120.0  # 0.0083333...
RICCATI_CAP = 200_000


def P_closed(tau, a=VAR_S2, b=V2):
    """Exact matched-variance filtering error (closed form, proved):

        P(tau) = 2ab / (a + b + sqrt(a^2 + b^2 + ab (tau + 1/tau))).

    Cancellation-free form (the raw Riccati root divides by (tau-1)^2
    and loses digits near tau = 1)."""
    tau = float(tau)
    return 2.0 * a * b / (a + b + np.sqrt(a * a + b * b + a * b * (tau + 1.0 / tau)))


def matched_variance_P(tau, dt):
    """Filtering error P(tau) by fixed-point Riccati iteration on the
    exactly discretised augmented system (state (s, eta_tau),
    y = s + eta_tau, noiseless observation).  Returns (value, iters,
    converged).  Kept as a code check on P_closed; see the module
    docstring for why the doubling solver is not used (R = 0)."""
    rate = 1.0 / tau
    A = np.diag([-1.0, -rate])
    Q = np.diag([2.0 * VAR_S2, 2.0 * rate * V2])
    Phi, Qd = _exact_discretisation(A, Q, dt)
    C = np.array([1.0, 1.0])
    P = np.diag([VAR_S2, V2])
    prev = np.inf
    iters = 0
    converged = False
    for iters in range(1, RICCATI_CAP + 1):
        Pp = Phi @ P @ Phi.T + Qd
        S = float(C @ Pp @ C)
        K = (Pp @ C) / S
        P = Pp - np.outer(K, C @ Pp)
        P = 0.5 * (P + P.T)
        if abs(P[0, 0] - prev) < 1e-15:
            converged = True
            break
        prev = P[0, 0]
    return float(P[0, 0]), iters, converged


def part2_table():
    rows = []
    for tau in TAUS:
        p_fine, iters, conv = matched_variance_P(tau, 5e-4)
        p_coarse, _, _ = matched_variance_P(tau, 1e-3)
        pc = P_closed(tau)
        rows.append(
            {"tau": tau, "P_dt5e-4": p_fine, "P_dt1e-3": p_coarse,
             "dt_abs_diff": abs(p_fine - p_coarse),
             "P_closed": pc, "riccati_minus_closed": abs(p_fine - pc),
             "riccati_iters": iters, "riccati_converged": conv}
        )
    return rows


def run_test_c(mc=True):
    res = {"P2_closed": float(P2_CLOSED), "P1_care": care_part1(),
           "yovits_jackson": yovits_jackson(),
           "discrete_convergence": discrete_convergence(),
           "mc": mc_part1() if mc else None,
           "part2": part2_table()}
    return res
