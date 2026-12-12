"""Minimal interval arithmetic with outward rounding (floats + math.nextafter).

Used in Test B to certify signs of D(omega) = h_tau2(omega) - h_tau1(omega)
on whole bands of frequencies, rather than sampling points.  Every operation
rounds its endpoints outward by one ulp, so the returned interval is a
rigorous enclosure of the exact real-arithmetic result over the input
intervals (up to the correctness of the elementary operations' own rounding,
which IEEE 754 guarantees to be correctly rounded for +, -, *, /).
"""

import math

INF = math.inf


def _dn(x):
    return math.nextafter(x, -INF)


def _up(x):
    return math.nextafter(x, INF)


class Interval:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        if hi is None:
            hi = lo
        assert lo <= hi
        self.lo = float(lo)
        self.hi = float(hi)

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
        return Interval(_dn(self.lo + other.lo), _up(self.hi + other.hi))

    __radd__ = __add__

    def __sub__(self, other):
        other = _coerce(other)
        return Interval(_dn(self.lo - other.hi), _up(self.hi - other.lo))

    def __rsub__(self, other):
        return _coerce(other) - self

    def __mul__(self, other):
        other = _coerce(other)
        ps = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        return Interval(_dn(min(ps)), _up(max(ps)))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _coerce(other)
        if other.contains_zero():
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
# ---------------------------------------------------------------------------

def Ss_iv(w):
    return 2.0 / (1.0 + w * w)


def white_iv(r):
    return Interval.point(r)


def ou_iv(var, rate):
    def S(w):
        return (2.0 * rate * var) / (rate * rate + w * w)

    return S


def matched_variance_iv(v, tau):
    """S_tau(w) = 2 v tau / (1 + tau^2 w^2), as an interval function."""

    def S(w):
        return (2.0 * v * tau) / (1.0 + (tau * tau) * (w * w))

    return S


def h_iv(S_theta_iv):
    """h(w) = Ss * S_theta / (Ss + S_theta) with interval arguments."""

    def h(w):
        ss = Ss_iv(w)
        st = S_theta_iv(w)
        return ss * st / (ss + st)

    return h


def certify_band(func, lo, hi, want, n0=8, max_n=1 << 16):
    """Certify func(omega) has sign `want` (+1 or -1) throughout [lo, hi].

    Subdivides [lo, hi] into n subintervals and evaluates the interval
    enclosure on each; refines (doubling n) until every enclosure is
    strictly signed as wanted.  Returns (ok, n_used).
    """
    n = n0
    while n <= max_n:
        ok = True
        edges = [lo + (hi - lo) * i / n for i in range(n + 1)]
        for i in range(n):
            enc = func(Interval(edges[i], edges[i + 1]))
            if want > 0 and not enc.strictly_positive():
                ok = False
                break
            if want < 0 and not enc.strictly_negative():
                ok = False
                break
        if ok:
            return True, n
        n *= 2
    return False, n
