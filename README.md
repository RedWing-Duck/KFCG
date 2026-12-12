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
the nonlinear functionals, the negative control, and a measured-noise
stress test.

## The seven tests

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

- **Test F — measured-noise delay stress test** (`kfcg/exp_f.py`).
  **A measured-noise stress test, not a proof of the theorem.** Real
  recorded sensor noise — one gyroscope axis of a stationary Samsung
  Odyssey+ headset (Monado SLAM Datasets, sequence `MOC13_imustatic`,
  CC BY 4.0) — is added to a simulated scalar OU signal with known
  truth, and the same noisy observations are replayed at 0, 1, 5 and
  20 samples of added delay. Each delayed stream is manufactured from
  the previous one without looking ahead, a causal garbling by
  construction; one fixed steady-state Kalman filter, designed for the
  nominal white-noise model and never re-tuned, is scored against the
  truth over the same held-out span for every delay. The recorded
  noise is strongly coloured (lag-1 autocorrelation ≈ −0.72, power
  concentrated near 400 Hz) — that is the point of the stress test.
  Proposition 7.11's mechanism predicts the filtering error grows
  strictly with the delay; see RESULTS.md for what the measured noise
  did. The data trace is not in the repository; fetch it with
  `python3 -m kfcg.fetch_monado` (see `data/DATA-CARD.md`).

- **Test G — measured-noise delay stress test, extended**
  (`kfcg/exp_g.py`). **A measured-noise stress test, not a proof of
  the theorem.** Test F's fence named its limits — one axis, four
  delays — and Test G widens exactly those: all three gyro axes of
  the same recording and segment (x and z fetched by
  `python3 -m kfcg.fetch_monado_axes`, which re-extracts the y column
  and verifies it bit-for-bit against Test F's trace before writing
  anything), a finer delay ladder d ∈ {0, 1, 2, 3, 5, 8, 13, 21}, and
  the same fixed nominal filter throughout, never re-tuned per axis
  or per delay. The three axes are three different noises: y is the
  tone-dominated outlier (lag-1 ≈ −0.72), x and z are ~50x quieter,
  weakly coloured (lag-1 ≈ −0.21, −0.05) and broadband. A split-half
  consistency check scores the y runs on the first half of the span
  as well (same recording — consistency, not replication), and the
  empirical MSE(d) curves' *shape* is compared qualitatively against
  Proposition 7.11's white-noise delay law evaluated at the known
  parameters — nothing is fitted to the measured-noise data. See
  RESULTS.md for the outcome on each axis.

## Running

```
python3 run_all.py            # computes everything, writes results.json,
                              # regenerates RESULTS.md, prints a summary
python -m pytest tests/ -q    # the assertions
```

Test F needs its measured-noise trace, which is not committed:
`python3 -m kfcg.fetch_monado` downloads it (~50 MB, by range-request
prefix extraction; see `data/DATA-CARD.md`). Test G additionally needs
the x and z traces: `python3 -m kfcg.fetch_monado_axes` downloads the
same prefix again (~50 MB) and verifies the re-extracted y axis
bit-for-bit before writing. Without the traces, Tests F and G are
skipped and Tests A–E are unaffected.

Dependencies: numpy, scipy (pytest for the tests) — see `pyproject.toml`.
`RESULTS.md` is generated from `results.json` by `run_all.py`; its numbers
cannot drift from the code. See `RESULTS.md` for the numbers from the
reference run and an explicit statement of what these tests do *not*
establish.

## Credits

Fix package from a review by Claude (Dec 11, 2026); every checkable claim
in the review was verified by reproduction before adoption.

Test F design from John Holder's directives (drafted with ChatGPT at
his direction, Dec 11, 2026).

## License

AGPL-3.0 — see `LICENSE`.
