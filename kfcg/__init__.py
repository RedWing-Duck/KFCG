"""KFCG -- Kalman Filter Causal Garbling.

Numerical and certified tests of Lemma 7.6a and Theorem 7.6 of
Holder 2026, "Shape Classification of Failure-Sets in Stationary Linear
Filters" (Final-1.1, Chapter 7).

Tests:
  A -- the lemma by construction (added-noise garblings) + Monte Carlo.
  B -- spectral crossing of the matched-variance family, the exhibited
       flip of the error ordering, and a certified sign chart.
  C -- the causal filtering version: CARE + Monte Carlo, and the
       matched-variance non-monotonicity witness P(tau).
"""

from . import spectra, certify, test_a, test_b, test_c  # noqa: F401

__all__ = ["spectra", "certify", "test_a", "test_b", "test_c"]
__version__ = "0.1.0"
