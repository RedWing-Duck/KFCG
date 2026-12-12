# KFCG — Results

Reference run: 2026-12-11, `python3 run_all.py` (all checks passed) and
`pytest tests/ -q` (14 passed in ~11 s). Every number below is labelled by
how it was obtained: **exact quadrature** (the Chapter 7 formula by
`scipy.integrate.quad`), **Monte Carlo**, **certified enclosure** (interval
arithmetic with outward rounding), or **CARE** (continuous algebraic
Riccati equation).

Conventions: λ = 1, Var(s) = 1, `S_s(ω) = 2/(1 + ω²)`, except Test C
Part 2, which uses the thesis §6.2 scale (λ = 1, Σ = 0.01, Var(s) = 0.01,
v = 0.05).

---

## Test A — Lemma 7.6a by construction + Monte Carlo

θ2: white noise r2 = 0.5. Garblings add independent noise ξ, so
`S_θ1 = S_θ2 + S_ξ` and the lemma's hypotheses hold by construction.

### Exact smoothing errors (exact quadrature)

| Z | err(θ2) | white ρ=0.25 | white ρ=1.0 | OU var 0.5, rate 2 | white ρ=0.01 |
|---|---|---|---|---|---|
| s(0) | 0.4472135955 | 0.5222329679 | 0.6546536707 | 0.5514444211 | 0.4507629654 |
| time-gauss tg=0.5 | 0.2791398818 | 0.3605322018 | 0.5161348819 | 0.4079344048 | 0.2828575142 |
| time-gauss tg=2 | 1.3848881622 | 1.8734730160 | 2.8966809133 | 2.2563924855 | 1.4064575692 |
| approx-id L=8, ω0=0.5 | 1.9059048967 | 2.5533061918 | 3.8682776393 | 3.0190489773 | 1.9347565176 |
| approx-id L=8, ω0=1 | 1.6696165018 | 2.1474516958 | 3.0105473473 | 2.3767157110 | 1.6917496048 |
| approx-id L=8, ω0=3 | 0.7174352641 | 0.7933674885 | 0.8873548433 | 0.7697604288 | 0.7214960611 |
| approx-id L=32, ω0=0.5 | 7.6380981175 | 10.2379424527 | 15.5213264347 | 12.1117485956 | 7.7539230976 |
| approx-id L=32, ω0=1 | 6.6839791223 | 8.5938962208 | 12.0325171169 | 9.4993459123 | 6.7725136269 |
| approx-id L=32, ω0=3 | 2.8650320375 | 3.1667170014 | 3.5394331146 | 3.0716740072 | 2.8811777710 |

The lemma's inequality `err(θ1) ≥ err(θ2)` holds for **all 36**
(garbling, Z) pairs, strictly. Smallest gap: 0.0035493699 (near-trivial
ρ = 0.01, Z = s(0)). For the near-trivial garbling the s(0) error ratio is
1.0079366324 — positive but small, as it should be: the gap closes as the
garbling vanishes, without ever changing sign.

Quadrature cross-check: for the approx-identity member (L=32, ω0=1) the
quad value agrees with a dense trapezoid rule to < 1e-6 relative; the
L→∞ scaling `err ≈ L·√(2π)/4 · h_θ(ω0)` reproduces the L=32 values to
4 significant figures.

### Monte Carlo (periodic FFT, T = 512, N = 2^15, M = 300, seed 20261211)

Z is the approx-identity member (L = 32, ω0 = 1) centred at T/2; estimates
come from the noncausal Wiener filter applied in the frequency domain.

| channel | exact | MC mean ± SE |
|---|---|---|
| θ2 (white 0.5) | 6.6839791223 | 6.7963 ± 0.5220 |
| θ1, white ρ=0.25 | 8.5938962208 | 8.5328 ± 0.6590 |
| θ1, white ρ=1.0 | 12.0325171169 | 11.5908 ± 0.9244 |
| θ1, OU var 0.5 rate 2 | 9.4993459123 | 9.7640 ± 0.8279 |

The MC ordering matches the exact ordering for every garbling, and every
MC mean lies within max(4·SE, 6%) of its exact value (actual deviations:
0.7%–3.7%).

---

## Test B — matched-variance crossing, flip, certification

Family `S_τ(ω) = 2vτ/(1 + τ²ω²)`, v = 0.05 (Proposition 7.7(c)).

### Crossings (exact quadrature / pointwise evaluation)

`S_τ1 = S_τ2` at `ω* = 1/√(τ1τ2)`, verified to machine precision
(|S_τ2(ω*) − S_τ1(ω*)| < 1e-10, in fact 0.0 at float precision):

| (τ1, τ2) | ω* | sign below ω* | sign above ω* |
|---|---|---|---|
| (0.25, 1) | 2.0 | S_τ2 > S_τ1 (min diff 3.80e-5 on grid) | S_τ2 < S_τ1 (max diff −5.19e-5) |
| (1, 4) | 0.5 | S_τ2 > S_τ1 (min diff 1.37e-4) | S_τ2 < S_τ1 (max diff −7.49e-5) |
| (0.25, 4) | 1.0 | S_τ2 > S_τ1 (min diff 4.79e-5) | S_τ2 < S_τ1 (max diff −1.19e-4) |

### The flip (exact quadrature; approx-identity g, L = 32)

diff = err(τ1) − err(τ2). Low-frequency g (ω0 = ω*/3): τ2 is worse
(diff < 0). High-frequency g (ω0 = 3ω*): τ1 is worse (diff > 0). The
error ordering **flips**, exactly as the crossing spectra predict — so no
garbling order exists on this family, by Theorem 7.6's own mechanism.

| (τ1, τ2) | ω0 low | err(τ1) | err(τ2) | diff | ω0 high | err(τ1) | err(τ2) | diff |
|---|---|---|---|---|---|---|---|---|
| (0.25, 1) | 0.6667 | 0.4793259219 | 1.3223817054 | −0.8430557835 | 6.0 | 0.1350422995 | 0.0516204813 | +0.0834218183 |
| (1, 4) | 0.1667 | 1.8566254738 | 4.8641880930 | −3.0075626192 | 1.5 | 0.5879469225 | 0.2133044045 | +0.3746425180 |
| (0.25, 4) | 0.3333 | 0.4910604417 | 2.6933690814 | −2.2023086397 | 3.0 | 0.2970896040 | 0.0545834925 | +0.2425061115 |

### Certification (certified enclosures)

`D(ω) = h_τ2(ω) − h_τ1(ω)` was enclosed by interval arithmetic in the
factored form `D = S_s² (S_τ2 − S_τ1) / ((S_s + S_τ1)(S_s + S_τ2))`. For
every pair: **D > 0 certified throughout [0.05, ω*/2]** and **D < 0
certified throughout [2ω*, 20]** (every subinterval enclosure strictly
signed; 8–32 subintervals sufficed), and a bracket of width exactly
0.05·ω* around ω* whose enclosure straddles 0:

| (τ1, τ2) | bracket | enclosure of D on bracket |
|---|---|---|
| (0.25, 1) | [1.9500, 2.0500] | (−0.0010394, +0.0010873) |
| (1, 4) | [0.4875, 0.5125] | (−0.0036980, +0.0038682) |
| (0.25, 4) | [0.9750, 1.0250] | (−0.0012012, +0.0012834) |

**Positive control:** for Test A's OU-garbled pair (θ2 white 0.5;
θ1 = white 0.5 + OU(0.5, 2)), `h_θ1 − h_θ2 > 0` is **certified on the
whole band [0.05, 30]** (8 subintervals, factored form). The tail ω > 30
is handled analytically, not numerically: there `S_θ1 − S_θ2 = S_ξ > 0`
pointwise by formula, and `x ↦ S_s x/(S_s + x)` is strictly increasing, so
`h_θ1 > h_θ2` for all ω.

*Implementation note (ours, not the thesis's):* evaluating `h_θ1 − h_θ2`
naively in interval arithmetic failed this positive control — the shared
`S_s` interval is treated as independent in the two terms (the interval
dependency problem) and the enclosures straddle 0 at large ω where the
true difference is ~1e-8. The factored form above removes the
cancellation and certifies immediately. This is a fact about interval
evaluation, recorded here so nobody re-diagnoses it.

---

## Test C — the causal filtering version

### Part 1 (CARE + closed form + Monte Carlo)

- P(θ2), white r2 = 0.5, closed form: **0.6180339887**
  (= −0.5 + √1.25). *(exact)*
- P(θ1), OU-garbled channel (augmented state (s, ξ), A = diag(−1, −2),
  Q = diag(2, 2), C = [1, 1], R = 0.5): **0.6840106169**. *(CARE)*
- Ordering: P(θ1) > P(θ2), as Theorem 7.2 requires. *(CARE vs exact)*
- Monte Carlo (Euler–Maruyama dt = 0.001, 50 time units burn-in + 400
  time units, 3 runs, common s path across channels, independent
  observation noises):
  - θ2 empirical MSE per run: 0.69034, 0.59962, 0.60679; mean
    **0.6322473467** (2.30% above the closed form).
  - θ1 empirical MSE per run: 0.73920, 0.64407, 0.70017; mean
    **0.6944791549** (1.53% above CARE).
  - The ordering holds in the means and in **each individual run**; both
    means are well inside the 12% tolerance.

### Part 2 — matched-variance P(τ), §6.2 scale (Riccati iteration)

Sampled-system values (exactly discretised augmented system, discrete KF
Riccati recursion to convergence) converging to the continuous ones:

| τ | P(τ), dt = 5e-4 | P(τ), dt = 1e-3 | |difference| |
|---|---|---|---|
| 0.1 | 0.0067813060 | 0.0067813141 | 8.1e-9 |
| 0.25 | 0.0077676762 | 0.0077676770 | 7.7e-10 |
| 0.5 | 0.0081934729 | 0.0081934730 | 7.6e-11 |
| 1 | **0.0083333333** | **0.0083333333** | ~0 |
| 2 | 0.0081934729 | 0.0081934729 | 1.8e-11 |
| 4 | 0.0077676760 | 0.0077676760 | 4.8e-11 |
| 10 | 0.0067813033 | 0.0067813034 | 8.0e-11 |

- **Witness reproduced:** P(1) = 0.0083333333 vs the printed 1/120 =
  0.0083333… — agreement to ~1e-9, far inside the 3e-4 tolerance.
- **P(1) is the maximum** on the grid, and P(0.25) < P(1), P(4) < P(1):
  P(τ) is **non-monotone**, the filtering shadow of Proposition 7.7(c)'s
  crossing.
- Observed (numerical, not asserted as a theorem): the table is nearly
  symmetric under τ ↔ 1/τ (P(0.1) ≈ P(10), P(0.25) ≈ P(4), P(0.5) ≈ P(2)
  to ~1e-8), and the two step sizes agree to ≤ 8.1e-9 everywhere.

---

## What this does not establish

- **Instance-level evidence only.** Lemma 7.6a is a universal statement —
  for *every* square-integrable Z, *every* garbling, *every* channel pair.
  Tests A–C exercise finitely many instances: three garblings against a
  nine-member battery (A), three crossing pairs with two exhibited test
  functionals each plus certified sign bands (B), and two filtering
  configurations plus a seven-point τ grid (C). Agreement across all of
  them is evidence, not a proof.
- **The asymmetry is the point.** Had any instance violated the predicted
  inequality beyond numerical tolerance, that would have been a genuine
  counterexample and a finding against the lemma or its use. None did.
  Passing instances cannot return the favour: they do not verify the
  statement.
- **The certified parts are stronger, and narrower.** Test B's interval
  enclosures are proofs — about the specific functions D(ω) on the
  specific bands stated, for the specific pairs tested. They certify the
  sign chart of those instances; they do not certify the theorem.
- **The proof-level check of 7.6a is separate, and already exists:**
  DarkSnail's independent referee pass (2026-12-09) verified Lemma 7.6a
  and Theorem 7.6 (iv)⇒(ii) line by line and found them mathematically
  sound. Nothing here replaces or repeats that check; this repository
  probes the *behaviour* of the statements in computable cases, including
  the causal filtering use (Test C) that a proof audit of the lemma alone
  does not exercise.
- **Context from the thesis itself:** its verification register records a
  Monte Carlo garbling check for Theorem 7.2 (Task 11), and states that
  Lemma 7.6a postdated the thesis's own referee pass. Test C Part 1 is in
  that sense a second, independent numerical look at the filtering
  consequence; Tests A and B are, to our knowledge, the first numerical
  exercises of the lemma and of the spectral step respectively.
- Test C Part 2's P(τ) values are sampled-system values at dt = 5e-4 and
  dt = 1e-3, labelled as such; their mutual agreement (≤ 8.1e-9) and the
  exact hit on the printed witness are the grounds for reading them as
  the continuous values.
