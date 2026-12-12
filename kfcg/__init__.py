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
"""

from . import spectra, certify, exp_a, exp_b, exp_c, exp_d, exp_e  # noqa: F401

__all__ = ["spectra", "certify", "exp_a", "exp_b", "exp_c", "exp_d", "exp_e"]
__version__ = "0.2.0"
