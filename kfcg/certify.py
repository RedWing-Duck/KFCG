"""Minimal interval arithmetic with outward rounding (floats + math.nextafter).

Used in Test B to certify signs of D(omega) = h_tau2(omega) - h_tau1(omega)
on whole bands of frequencies, rather than sampling points, and in Test A
to enclose worst-case gap densities and error ratios.  Every operation
rounds its endpoints outward by one ulp, so the returned interval is a
rigorous enclosure of the exact real-arithmetic result over the input
intervals (up to the correctness of the elementary operations' own
rounding, which IEEE 754 guarantees to be correctly rounded for +, -, *, /).

Safety rules (tightened in the Dec 2026 fix package, following Claude's
review): no operation may produce a NaN bound.  An operation whose exact
result would involve 0 * inf, inf - inf, or similar raises ArithmeticError
instead of silently producing NaN, and the Interval constructor rejects
NaN bounds outright, so a certification can never pass on a NaN
comparison.  Division by a zero-containing interval returns the whole
line (-inf, inf), which is the sound extended-arithmetic enclosure; any
subsequent operation that would turn that into a NaN raises.

Constants: every constant that is not exactly representable is formed by
interval operations on point intervals (e.g. Interval(2.0) * point(v) *
point(tau)), never by pre-computing a float product, so the enclosure is
rigorous for the function built from the given float inputs with all
rounding pushed outward.
"""

import math

INF = math.inf


def _dn(x):
    return math.nextafter(x, -INF)


def _up(x):
    return math.nextafter(x, INF)


def _check(x):
    if math.isnan(x):
        raise ArithmeticError("interval operation produced a NaN bound")
    return x


class Interval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        lo = float(lo)
        hi = float(hi)
        if math.isnan(lo) or math.isnan(hi):
            raise ArithmeticError("interval with a NaN bound")
        if lo > hi:
            raise ValueError(f"empty interval: lo={lo} > hi={hi}")
        self.lo = lo
        self.hi = hi

    def __repr__(self):
        return f"Interval({self.lo!r}, {self.hi!r})"

    @staticmethod
    def point(x):
        return Interval(float(x), float(x))

    def width(self):
        return self.hi - self.lo

    def contains_zero(self):
        return self.lo <= 0.0 <= self.hi

    def strictly_positive(self):
        return self.lo > 0.0

    def strictly_negative(self):
        return self.hi < 0.0

    def __add__(self, other):
        other = _coerce(other)
        return Interval(
            _dn(_check(self.lo + other.lo)), _up(_check(self.hi + other.hi))
        )

    __radd__ = __add__

    def __sub__(self, other):
        other = _coerce(other)
        return Interval(
            _dn(_check(self.lo - other.hi)), _up(_check(self.hi - other.lo))
        )

    def __rsub__(self, other):
        return _coerce(other) - self

    def __mul__(self, other):
        other = _coerce(other)
        ps = (
            _check(self.lo * other.lo),
            _check(self.lo * other.hi),
            _check(self.hi * other.lo),
            _check(self.hi * other.hi),
        )
        return Interval(_dn(min(ps)), _up(max(ps)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _coerce(other)
        if other.contains_zero():
            # Sound extended-arithmetic enclosure.  Downstream operations
            # that would produce NaN from this (e.g. 0 * inf) raise.
            return Interval(-INF, INF)
        rec = Interval(_dn(1.0 / other.hi), _up(1.0 / other.lo))
        return self * rec

    def __rtruediv__(self, other):
        return _coerce(other) / self


def _coerce(x):
    if isinstance(x, Interval):
        return x
    return Interval.point(float(x))


# ---------------------------------------------------------------------------
# Interval versions of the spectral quantities of Chapter 7.
# Signal: Ss(w) = 2 / (1 + w^2).  All bands used here have w >= 0.
# Constants are built through interval operations on point intervals.
# ---------------------------------------------------------------------------

def Ss_iv(w):
    return Interval(2.0) / (Interval(1.0) + w * w)


def white_iv(r):
    """Constant spectrum S(w) = r, as an interval function."""

    def S(w):
        return Interval.point(r)

    return S


def ou_iv(var, rate):
    """OU spectrum 2 * rate * var / (rate^2 + w^2), as an interval function."""
    num = Interval(2.0) * Interval.point(rate) * Interval.point(var)
    rate_sq = Interval.point(rate) * Interval.point(rate)

    def S(w):
        return num / (rate_sq + w * w)

    return S


def matched_variance_iv(v, tau):
    """S_tau(w) = 2 v tau / (1 + tau^2 w^2), as an interval function."""
    num = Interval(2.0) * Interval.point(v) * Interval.point(tau)
    tau_sq = Interval.point(tau) * Interval.point(tau)

    def S(w):
        return num / (Interval(1.0) + tau_sq * (w * w))

    return S


def h_iv(S_theta_iv):
    """h(w) = Ss * S_theta / (Ss + S_theta) with interval arguments."""

    def h(w):
        ss = Ss_iv(w)
        st = S_theta_iv(w)
        return ss * st / (ss + st)

    return h


def h_diff_iv(Sa_iv, Sb_iv):
    """Enclosure of h_b - h_a in the factored, cancellation-free form

        h_b - h_a = Ss^2 (S_b - S_a) / ((Ss + S_a)(Ss + S_b)),

    which follows from h = Ss S/(Ss + S).  Evaluating h_b - h_a naively
    suffers the interval dependency problem (the shared Ss interval is
    treated as independent in the two terms); the factored form does not.
    """

    def D(w):
        ss = Ss_iv(w)
        sa = Sa_iv(w)
        sb = Sb_iv(w)
        return ss * ss * (sb - sa) / ((ss + sa) * (ss + sb))

    return D


def h_ratio_iv(Sa_iv, Sb_iv):
    """Enclosure of h_b / h_a in the factored form

        h_b / h_a = [S_b (Ss + S_a)] / [S_a (Ss + S_b)].
    """

    def R(w):
        ss = Ss_iv(w)
        sa = Sa_iv(w)
        sb = Sb_iv(w)
        return sb * (ss + sa) / (sa * (ss + sb))

    return R


# ---------------------------------------------------------------------------
# Certification drivers.
# ---------------------------------------------------------------------------

def _band_edges(lo, hi, n):
    edges = [lo + (hi - lo) * i / n for i in range(n + 1)]
    edges[-1] = hi  # exact: the union of subintervals is exactly [lo, hi]
    return edges


def certify_band(func, lo, hi, want, n0=8, max_n=1 << 16, collect=False):
    """Certify func(omega) has sign `want` (+1 or -1) throughout [lo, hi].

    Subdivides [lo, hi] into n subintervals and evaluates the interval
    enclosure on each; refines (doubling n) until every enclosure is
    strictly signed as wanted.  Returns (ok, n_used), or
    (ok, n_used, subintervals) with subintervals a list of
    (a, b, enc_lo, enc_hi) when collect=True.
    """
    n = n0
    while n <= max_n:
        edges = _band_edges(lo, hi, n)
        subs = []
        ok = True
        for i in range(n):
            enc = func(Interval(edges[i], edges[i + 1]))
            if collect:
                subs.append((edges[i], edges[i + 1], enc.lo, enc.hi))
            if want > 0 and not enc.strictly_positive():
                ok = False
                break
            if want < 0 and not enc.strictly_negative():
                ok = False
                break
        if ok:
            return (True, n, subs) if collect else (True, n)
        n *= 2
    return (False, n, []) if collect else (False, n)


def certify_root(func, lo, hi):
    """Certify a root of func inside [lo, hi] by endpoint signs (IVT).

    Evaluates func on POINT intervals at lo and hi.  The root is certified
    when the enclosure at lo is strictly positive and at hi strictly
    negative (the caller supplies the bracket orientation); continuity of
    func then gives a root in (lo, hi).  Uniqueness is the caller's
    responsibility (in Test B it follows from the factor
    1 - tau1 tau2 omega^2 being strictly decreasing in omega for
    omega > 0).  This replaces the old "enclosure straddles 0 on a wide
    bracket" check, which certifies nothing: interval arithmetic returns
    a straddling enclosure near any point where the function is small,
    root or not.
    """
    d_lo = func(Interval.point(lo))
    d_hi = func(Interval.point(hi))
    return {
        "ok": bool(d_lo.strictly_positive() and d_hi.strictly_negative()),
        "lo": float(lo),
        "hi": float(hi),
        "D_lo": [d_lo.lo, d_lo.hi],
        "D_hi": [d_hi.lo, d_hi.hi],
        "sign_lo": 1 if d_lo.strictly_positive() else 0,
        "sign_hi": -1 if d_hi.strictly_negative() else 0,
    }


def _enclose_extremes(func, lo, hi, n):
    """(min_lo, min_hi, max_lo, max_hi) of func's enclosures on n subintervals.

    ess inf of func over [lo, hi] lies in [min_lo, min_hi] and ess sup in
    [max_lo, max_hi].
    """
    edges = _band_edges(lo, hi, n)
    min_lo, min_hi, max_lo, max_hi = INF, INF, -INF, -INF
    for i in range(n):
        enc = func(Interval(edges[i], edges[i + 1]))
        min_lo = min(min_lo, enc.lo)
        min_hi = min(min_hi, enc.hi)
        max_lo = max(max_lo, enc.lo)
        max_hi = max(max_hi, enc.hi)
    return min_lo, min_hi, max_lo, max_hi


def worst_case_gap(S1_iv, S2_iv, band=(0.0, 40.0)):
    """Certified worst-case gap density and error ratio for a garbling pair.

    For Z = int g s with (1/2pi) int |g-hat|^2 = 1, the gap
    err(theta1) - err(theta2) = (1/2pi) int |g-hat|^2 (h1 - h2) is bounded
    below, over g with spectral mass in `band`, by ess inf (h1 - h2) on
    the band (Rayleigh-quotient / approximate-identity argument), and the
    ratio err(theta1)/err(theta2) is bounded above by ess sup (h1/h2).
    This returns rigorous enclosures of both quantities on the band:

      gap   : ess inf (h1 - h2)  in [gap_lo, gap_hi]
      ratio : ess sup (h1 / h2)  in [ratio_lo, ratio_hi]

    S1_iv, S2_iv are interval spectrum functions (theta1 the garbled,
    noisier channel).  The tail outside the band is the caller's analytic
    responsibility; see exp_a.worst_case for the tail bounds used here.
    """
    lo, hi = float(band[0]), float(band[1])
    D = h_diff_iv(S2_iv, S1_iv)   # h1 - h2
    R = h_ratio_iv(S2_iv, S1_iv)  # h1 / h2

    # Gap: uniform subdivision, doubling until the ess-inf enclosure is
    # tight (absolute 1e-9, or 0.2% relative, whichever is larger).
    n = 64
    while True:
        gap_lo, gap_hi, _, _ = _enclose_extremes(D, lo, hi, n)
        if (gap_hi - gap_lo) <= max(1e-9, 2e-3 * gap_lo) or n >= 16384:
            break
        n *= 2

    # Ratio: uniform base grid, then adaptive bisection of whichever
    # subinterval currently attains the largest upper end, until the
    # ess-sup enclosure is tight to 1e-6 absolute.
    n0 = 256
    edges = _band_edges(lo, hi, n0)
    subs = []
    for i in range(n0):
        enc = R(Interval(edges[i], edges[i + 1]))
        subs.append([edges[i], edges[i + 1], enc.lo, enc.hi])
    evals = n0
    while evals <= 60000:
        ratio_lo = max(s[2] for s in subs)
        ratio_hi = max(s[3] for s in subs)
        if ratio_hi - ratio_lo <= 1e-6:
            break
        idx = max(range(len(subs)), key=lambda j: subs[j][3])
        a, b, _, _ = subs.pop(idx)
        mid = 0.5 * (a + b)
        for x, y in ((a, mid), (mid, b)):
            enc = R(Interval(x, y))
            subs.append([x, y, enc.lo, enc.hi])
        evals += 2
    ratio_lo = max(s[2] for s in subs)
    ratio_hi = max(s[3] for s in subs)

    return {
        "band": [lo, hi],
        "gap_lo": gap_lo,
        "gap_hi": gap_hi,
        "gap_n": n,
        "ratio_lo": ratio_lo,
        "ratio_hi": ratio_hi,
        "ratio_evals": evals,
    }
