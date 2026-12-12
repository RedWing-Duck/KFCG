"""Test C -- the causal (filtering) version.

Theorem 7.2: a causal garbling of theta1 from theta2 implies the filtering
(Kalman-Bucy) error ordering P(theta2) <= P(theta1).  Theorem 7.6's proof
applies Lemma 7.6a at each t with the causal sigma-fields.  Test C checks
the filtering consequence numerically.

Part 1: theta2 white r2 = 0.5 (closed form P2 = -0.5 + sqrt(1.25)); the
garbled channel y' = y2 + xi with xi OU(var 0.5, rate 2) is handled by state
augmentation and the continuous algebraic Riccati equation (CARE), then
cross-checked by Monte Carlo with common random numbers.

Part 2 (thesis section 6.2 scale: lambda = 1, Sigma = 0.01, Var(s) = 0.01,
v = 0.05): the matched-variance filtering error P(tau) is computed by
Riccati iteration on the exactly-discretised augmented system.  Printed
witness: P(tau = 1) = 1/120 = 0.0083333..., and P is non-monotone in tau
(Proposition 7.7(c): no garbling order exists on this family, and the
filtering error humps at tau = 1).  Values are sampled-system values
converging to the continuous ones as dt -> 0.
"""

import numpy as np
from scipy.linalg import solve_continuous_are, expm

# ------------------------------- Part 1 ------------------------------------

R2 = 0.5
P2_CLOSED = -0.5 + np.sqrt(1.25)  # 0.6180339887498949


def care_part1():
    """P1 = filtering error variance of s for the garbled channel, via CARE.

    Augmented state (s, xi): A = diag(-1, -2), process covariance
    Q = diag(2, 2) (s: OU var 1 rate 1; xi: OU var 0.5 rate 2), observation
    y' = s + xi + white noise of intensity R = 0.5.
    """
    A = np.diag([-1.0, -2.0])
    C = np.array([[1.0, 1.0]])
    Q = np.diag([2.0, 2.0])
    R = np.array([[R2]])
    X = solve_continuous_are(A, C.T.copy(), Q, R)
    return float(X[0, 0])


def _mc_part1_run(rng, dt=0.001, burn=50.0, horizon=400.0):
    """One EM run: same s path for both channels, independent obs noises."""
    n_burn = int(burn / dt)
    n_steps = int(horizon / dt)
    total = n_burn + n_steps
    sq_dt_s = np.sqrt(2.0 * dt)   # s diffusion sqrt(Q_s) = sqrt(2)
    sq_dt_x = np.sqrt(2.0 * dt)   # xi diffusion sqrt(Q_xi) = sqrt(2)
    Rd = R2 / dt                  # sampled white-noise variance
    sq_Rd = np.sqrt(Rd)
    n1 = rng.standard_normal(total)
    n2 = rng.standard_normal(total)
    na = rng.standard_normal(total)
    nb = rng.standard_normal(total)

    phi1 = 1.0 - dt        # s EM transition
    phi2 = 1.0 - 2.0 * dt  # xi EM transition
    q1 = 2.0 * dt
    q2 = 2.0 * dt

    s = 0.0
    xi = 0.0
    # Scalar filter for channel 2 (observes y2 = s + white).
    m_a = 0.0
    p_a = 1.0
    # Augmented filter for channel 1 (observes y' = s + xi + white).
    m1 = 0.0
    m2 = 0.0
    p11, p12, p22 = 1.0, 0.0, 0.5

    acc_a = 0.0
    acc_b = 0.0
    cnt = 0
    for k in range(total):
        s = phi1 * s + sq_dt_s * n1[k]
        xi = phi2 * xi + sq_dt_x * n2[k]
        y2 = s + sq_Rd * na[k]
        yp = s + xi + sq_Rd * nb[k]

        # scalar KF step (predict then update)
        m_a = phi1 * m_a
        p_a = phi1 * phi1 * p_a + q1
        K = p_a / (p_a + Rd)
        m_a += K * (y2 - m_a)
        p_a = (1.0 - K) * p_a

        # augmented KF step
        m1 = phi1 * m1
        m2 = phi2 * m2
        q11 = phi1 * phi1 * p11 + q1
        q12 = phi1 * phi2 * p12
        q22 = phi2 * phi2 * p22 + q2
        S = q11 + 2.0 * q12 + q22 + Rd
        K1 = (q11 + q12) / S
        K2 = (q12 + q22) / S
        innov = yp - (m1 + m2)
        m1 += K1 * innov
        m2 += K2 * innov
        p11 = q11 - K1 * (q11 + q12)
        p12 = 0.5 * ((q12 - K1 * (q12 + q22)) + (q12 - K2 * (q11 + q12)))
        p22 = q22 - K2 * (q12 + q22)

        if k >= n_burn:
            acc_a += (m_a - s) ** 2
            acc_b += (m1 - s) ** 2
            cnt += 1
    return acc_a / cnt, acc_b / cnt


def mc_part1(runs=3, seed=20261211):
    rng = np.random.default_rng(seed)
    vals = [_mc_part1_run(rng) for _ in range(runs)]
    a = np.array([v[0] for v in vals])
    b = np.array([v[1] for v in vals])
    return {
        "runs": runs,
        "mse_theta2_per_run": a.tolist(),
        "mse_theta1_per_run": b.tolist(),
        "mse_theta2": float(a.mean()),
        "mse_theta1": float(b.mean()),
    }


# ------------------------------- Part 2 ------------------------------------

TAUS = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0]
V2 = 0.05
VAR_S2 = 0.01
P_TAU1_WITNESS = 1.0 / 120.0  # 0.0083333...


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


def matched_variance_P(tau, dt):
    """Filtering error P(tau) by Riccati iteration on the exactly
    discretised augmented system (state (s, eta_tau), y = s + eta_tau)."""
    rate = 1.0 / tau
    A = np.diag([-1.0, -rate])
    Q = np.diag([2.0 * VAR_S2, 2.0 * rate * V2])
    Phi, Qd = _exact_discretisation(A, Q, dt)
    C = np.array([1.0, 1.0])
    P = np.diag([VAR_S2, V2])
    prev = np.inf
    for _ in range(2_000_000):
        Pp = Phi @ P @ Phi.T + Qd
        S = float(C @ Pp @ C)
        K = (Pp @ C) / S
        P = Pp - np.outer(K, C @ Pp)
        P = 0.5 * (P + P.T)
        if abs(P[0, 0] - prev) < 1e-15:
            break
        prev = P[0, 0]
    return float(P[0, 0])


def part2_table():
    rows = []
    for tau in TAUS:
        p_fine = matched_variance_P(tau, 5e-4)
        p_coarse = matched_variance_P(tau, 1e-3)
        rows.append(
            {"tau": tau, "P_dt5e-4": p_fine, "P_dt1e-3": p_coarse,
             "dt_abs_diff": abs(p_fine - p_coarse)}
        )
    return rows


def run_test_c(mc=True):
    p1 = care_part1()
    res = {"P2_closed": float(P2_CLOSED), "P1_care": p1,
           "mc": mc_part1() if mc else None, "part2": part2_table()}
    return res


def check(res):
    assert res["P1_care"] > res["P2_closed"], (res["P1_care"], res["P2_closed"])
    if res["mc"] is not None:
        mc = res["mc"]
        assert mc["mse_theta1"] > mc["mse_theta2"], mc
        for emp, ref in ((mc["mse_theta2"], res["P2_closed"]),
                         (mc["mse_theta1"], res["P1_care"])):
            assert abs(emp - ref) <= 0.12 * ref, (emp, ref)
    rows = {r["tau"]: r for r in res["part2"]}
    p1 = rows[1.0]["P_dt5e-4"]
    assert abs(p1 - P_TAU1_WITNESS) <= 3e-4, p1
    for tau, r in rows.items():
        assert p1 >= r["P_dt5e-4"] - 1e-9, (tau, r, p1)  # tau=1 is the max
    assert rows[0.25]["P_dt5e-4"] < p1
    assert rows[4.0]["P_dt5e-4"] < p1
    return True
