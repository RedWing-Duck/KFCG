"""KFCG -- Kalman Filter Causal Garbling.

Numerical and certified tests of Lemma 7.6a and Theorem 7.6 of
Holder 2026, "Shape Classification of Failure-Sets in Stationary Linear
Filters" (Final-1.1, Chapter 7).

Tests:
  A -- the lemma by construction (added-noise garblings), a certified
       worst case, and a Monte Carlo realisation (paired, shift-averaged,
       plus an estimated-filter variant).
  B -- spectral crossing of the matched-variance family, the exhibited
       flip of the error ordering, a certified sign chart, the exact
       sign identity, and a root certified by endpoint signs.
  C -- the causal filtering version: CARE, Yovits-Jackson, discrete
       Riccati targets, Monte Carlo, and the closed form for P(tau).
  D -- nonlinear functionals: s(0)^2 and 1{s(0) > 0} in closed form,
       the path maximum by posterior sampling.
  E -- band-gap negative control: the spectral characterisation of
       Theorem 7.6 fails exactly where the Ss > 0 hypothesis is dropped.
  F -- measured-noise delay stress test: recorded gyroscope noise
       (Monado SLAM Datasets, MOC13_imustatic) added to a simulated OU
       signal, replayed at increasing causal delays and scored against
       the known truth.  A measured-noise stress test, not a proof of
       the theorem.
  G -- Test F extended: all three gyro axes, a finer delay ladder,
       a split-half consistency check on the y axis, and a qualitative
       shape comparison against Proposition 7.11's white-noise delay
       law (nothing fitted).  Also a measured-noise stress test, not
       a proof of the theorem.
"""

from . import spectra, certify, exp_a, exp_b, exp_c, exp_d, exp_e, exp_f, exp_g  # noqa: F401

__all__ = ["spectra", "certify", "exp_a", "exp_b", "exp_c", "exp_d", "exp_e",
           "exp_f", "exp_g"]
__version__ = "0.2.0"
