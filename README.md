# KFCG — Kalman Filter Causal Garbling

Numerical and certified tests that push on **Lemma 7.6a** and **Theorem 7.6**
of John Holder's thesis, *Shape Classification of Failure-Sets in Stationary
Linear Filters* (Final-1.1, Chapter 7):

- Thesis DOI: [10.5281/zenodo.23439075](https://doi.org/10.5281/zenodo.23439075)
- Concept DOI: [10.5281/zenodo.23439074](https://doi.org/10.5281/zenodo.23439074)

KFCG is a **companion to**
[KF-Classification-Application](https://github.com/RedWing-Duck/KF-Classification-Application),
not part of it. That repository classifies failure-set shapes for scalar
stationary filters; this one stress-tests the causal-garbling chapter that
the classification's optimality results rest on.

## The statements under test

Signal `s`: stationary Ornstein–Uhlenbeck, λ = 1, Var(s) = 1.
Channel θ: `y_θ = s + η_θ`, `η_θ` stationary Gaussian, independent of `s`,
spectral density `S_θ`.

**Lemma 7.6a (two-sided ordering).** If `Y'` is measurable with respect to
`σ(Y_θ2) ∨ σ(U)`, with `U` independent of `(s, Y_θ2)`, and `(s, Y')` has the
law of `(s, Y_θ1)`, then for every square-integrable `Z` measurable with
respect to `s`:

```
E[(Z − E[Z|Y'])²] ≥ E[(Z − E[Z|Y_θ2])²].
```

**Theorem 7.6.** For additive Gaussian noise with `S_s > 0` a.e., the
following are equivalent: (i) a causal garbling of θ1 from θ2 exists;
(ii) `S_θ1 ≥ S_θ2` a.e.; (iii) garbling by adding independent stationary
Gaussian noise; (iv) whole-path garbling. The proof's key formula: for
`Z = ∫ g(u) s(u) du`, the two-sided error is
`(1/2π) ∫ |ĝ(ω)|² h_θ(ω) dω` with `h_θ = S_s S_θ / (S_s + S_θ)`.

## The monotonicity lemma (read this first)

For additive channels, `h` is strictly increasing in the noise spectrum:

```
∂h/∂S = S_s² / (S_s + S)² > 0,
```

so whenever `S_θ1 ≥ S_θ2` pointwise, `err_θ1(g) ≥ err_θ2(g)` for **every**
linear `g`, automatically. Exact comparisons of that kind cannot fail
unless the code is broken, and this repository labels them honestly as
**construction/integrator sanity checks**. The tests that carry weight are
the ones that can fail: the Monte Carlo realisations, the exhibited flip,
the nonlinear functionals, and the negative control.

## The five tests

- **Test A — the lemma by construction + certified worst case + Monte
  Carlo** (`kfcg/exp_a.py`, `kfcg/certify.py`). θ2 is white noise
  `r2 = 0.5`; `Y'` is built by *adding* independent noise (white
  ρ ∈ {0.25, 1.0}, an OU noise, and a near-trivial ρ = 0.01), so the
  lemma's hypotheses hold by construction. Exact smoothing errors for a
  nine-member battery of linear `Z` are reported as sanity checks;
  alongside them, interval arithmetic certifies the **worst case** per
  garbling: `ess inf (h₁ − h₂)` and `ess sup (h₁/h₂)` on ω ∈ [0, 40]
  (with analytic tail bounds), the two numbers that bound the gap and
  the ratio for every unit-mass `Z`. The Monte Carlo simulates the
  actual estimation problem on a periodic grid: 16 translates of `g`
  per path, **paired** per-path differences between channels, agreement
  against the grid's own exact value at 4·SE with no tolerance floor,
  plus a variant whose smoothing filter is *estimated from training
  data* rather than taken from the formula.

- **Test B — spectral crossing, exhibited flip, certified sign chart**
  (`kfcg/exp_b.py`, `kfcg/certify.py`). The matched-variance family
  `S_τ(ω) = 2vτ/(1 + τ²ω²)`, `v = 0.05` (Proposition 7.7(c)) has every pair
  crossing at `ω* = 1/√(τ1τ2)`, so by Theorem 7.6 no two members are ordered
  by any garbling. Test B verifies the crossings, exhibits the error-ordering
  flip between a low-frequency and a high-frequency approximate-identity
  `g`, and certifies the sign chart of `D(ω) = h_τ2 − h_τ1` on whole
  frequency bands using interval arithmetic with outward rounding. The
  sign chart is also exact in closed form,
  `sign D(ω) = sign((τ₂−τ₁)(1 − τ₁τ₂ω²))`; the certification checks that
  the code matches the algebra on every subinterval, and the root at ω*
  is certified by endpoint signs on point intervals (IVT), not by a
  straddling enclosure.

- **Test C — the causal filtering version** (`kfcg/exp_c.py`).
  Theorem 7.2's consequence: garbling implies filtering-error ordering
  `P(θ2) ≤ P(θ1)`. Part 1 computes `P(θ2)` in closed form (independently
  recovered by the Yovits–Jackson formula) and `P(θ1)` for the
  OU-garbled channel by state augmentation and the continuous algebraic
  Riccati equation; the Monte Carlo simulates the *exactly discretised*
  model and is judged against that model's own discrete Riccati steady
  state at 4·SE over 24 runs. Part 2 is the matched-variance filtering
  error `P(τ)` on the thesis §6.2 scale, which has the **closed form**
  `P(τ) = 2ab / (a + b + √(a² + b² + ab(τ + 1/τ)))` (a = 0.01, b = 0.05):
  the witness `P(1) = ab/(a+b) = 1/120`, the unique maximum at τ = 1,
  the non-monotonicity and the exact symmetry `P(τ) = P(1/τ)` are
  *proved* by it; the Riccati iteration is kept only as a code check.

- **Test D — nonlinear functionals** (`kfcg/exp_d.py`). The lemma covers
  every square-integrable `Z`, not just linear ones. From the Gaussian
  posterior `s(0)|Y ~ N(m, P)`: `Z = s(0)²` has the exact error
  `4P − 2P²`, and `Z = 1{s(0) > 0}` has the exact error
  `E[Φ(m/√P)(1 − Φ(m/√P))]`, a one-dimensional integral. The path
  functional `Z = max_{[0,1]} s(t)` has no closed form and is tested by
  posterior sampling with paired per-trial differences.

- **Test E — band-gap negative control** (`kfcg/exp_e.py`). Drop the
  `S_s > 0` hypothesis of Theorem 7.6: let `S_s` vanish on the band
  [2, 3], with noise spectra ordered off the band but *reversed* on it.
  Condition (ii) is then false by direct evaluation, yet every smoothing
  error stays ordered and a band-concentrated functional cannot tell
  the channels apart — the characterisation fails exactly where the
  hypothesis is dropped. (Nothing is claimed about garbling (iv) here.)

## Running

```
python3 run_all.py            # computes everything, writes results.json,
                              # regenerates RESULTS.md, prints a summary
python -m pytest tests/ -q    # the assertions
```

Dependencies: numpy, scipy (pytest for the tests) — see `pyproject.toml`.
`RESULTS.md` is generated from `results.json` by `run_all.py`; its numbers
cannot drift from the code. See `RESULTS.md` for the numbers from the
reference run and an explicit statement of what these tests do *not*
establish.

## Credits

Fix package from a review by Claude (Dec 11, 2026); every checkable claim
in the review was verified by reproduction before adoption.

## License

AGPL-3.0 — see `LICENSE`.
