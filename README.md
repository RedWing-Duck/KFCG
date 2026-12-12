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

## The three tests

- **Test A — the lemma by construction + Monte Carlo** (`kfcg/test_a.py`).
  θ2 is white noise `r2 = 0.5`; `Y'` is built by *adding* independent noise
  (white ρ ∈ {0.25, 1.0}, an OU noise, and a near-trivial ρ = 0.01), so the
  lemma's hypotheses hold by construction. Exact smoothing errors from the
  Chapter 7 formula must satisfy the inequality for a nine-member battery
  of test functionals `Z`; a periodic-FFT Monte Carlo then simulates the
  actual estimation problem and compares against the exact values.

- **Test B — spectral crossing, exhibited flip, certified sign chart**
  (`kfcg/test_b.py`, `kfcg/certify.py`). The matched-variance family
  `S_τ(ω) = 2vτ/(1 + τ²ω²)`, `v = 0.05` (Proposition 7.7(c)) has every pair
  crossing at `ω* = 1/√(τ1τ2)`, so by Theorem 7.6 no two members are ordered
  by any garbling. Test B verifies the crossings, exhibits the error-ordering
  flip between a low-frequency and a high-frequency approximate-identity `g`,
  and *certifies* the sign chart of `D(ω) = h_τ2 − h_τ1` on whole frequency
  bands using interval arithmetic with outward rounding.

- **Test C — the causal filtering version** (`kfcg/test_c.py`).
  Theorem 7.2's consequence: garbling implies filtering-error ordering
  `P(θ2) ≤ P(θ1)`. Part 1 computes `P(θ2)` in closed form and `P(θ1)` for
  the OU-garbled channel by state augmentation and the continuous algebraic
  Riccati equation, cross-checked by Monte Carlo with common random numbers.
  Part 2 computes the matched-variance filtering error `P(τ)` on the thesis
  §6.2 scale by Riccati iteration on the exactly discretised augmented
  system, reproducing the printed witness `P(1) = 1/120` and the
  non-monotonicity of `P` in τ.

## Running

```
python3 run_all.py
PYTHONPATH=/home/hatch/workspace/.pylibs:. ~/workspace/.pylibs/bin/pytest tests/ -q
```

Dependencies: numpy, scipy only. See `RESULTS.md` for the numbers from the
reference run and an explicit statement of what these tests do *not*
establish.

## License

AGPL-3.0 — see `LICENSE`.
