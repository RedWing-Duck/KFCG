#!/usr/bin/env python3
"""Run KFCG tests A, B and C end to end and print a compact summary."""

import sys

from kfcg import test_a, test_b, test_c


def main():
    print("=" * 72)
    print("KFCG -- tests of Lemma 7.6a / Theorem 7.6 (Holder 2026, Ch. 7)")
    print("=" * 72)

    # ---------------- Test A ----------------
    res_a = test_a.run_test_a(mc=True)
    test_a.check_exact(res_a)
    test_a.check_mc(res_a)
    base = res_a["base"]
    print("\nTest A -- lemma by construction + Monte Carlo")
    print(f"  theta2 = white r2 = 0.5; err(theta2) for s(0): {base['s(0)']:.10f}")
    for row in res_a["rows"]:
        gaps = [row["errors"][k] - base[k] for k in base]
        print(f"  garbling {row['garbling']:<18s} min gap over battery: {min(gaps):.6f}"
              f"   (all {len(gaps)} gaps > 0)")
    nt = res_a["rows"][-1]
    print(f"  near-trivial rho=0.01: s(0) error ratio garbled/base = "
          f"{nt['errors']['s(0)'] / base['s(0)']:.6f} (> 1, small)")
    mc = res_a["mc"]
    print(f"  MC (M={mc['m']}, approx-id L=32 w0=1): exact err(theta2) = {mc['exact2']:.4f}")
    for gname, d in mc["garblings"].items():
        print(f"    {gname:<18s} exact {d['exact1']:.4f} | MC {d['mc1']:.4f} +- {d['se1']:.4f}"
              f"   vs theta2 MC {d['mc2']:.4f} +- {d['se2']:.4f}")

    # ---------------- Test B ----------------
    res_b = test_b.run_test_b()
    test_b.check(res_b)
    print("\nTest B -- matched-variance crossing, flip, certification")
    for row in res_b["flip"]:
        print(f"  tau=({row['tau1']}, {row['tau2']}): omega* = {row['omega_star']:.4f}; "
              f"low-g diff {row['low']['diff']:+.4f} (<0), high-g diff {row['high']['diff']:+.4f} (>0)"
              f"  -> ordering flips")
    for p in res_b["certification"]["pairs"]:
        print(f"  certified: D>0 on [0.05, w*/2], D<0 on [2w*, 20] for tau=({p['tau1']}, {p['tau2']})"
              f" (n={p['band_lo_n']}/{p['band_hi_n']}); bracket [{p['bracket'][0]:.4f}, {p['bracket'][1]:.4f}]"
              f" straddles 0")
    pc = res_b["certification"]["positive_control"]
    print(f"  positive control: h_theta1 - h_theta2 > 0 certified on [0.05, 30] (n={pc['n']})")

    # ---------------- Test C ----------------
    res_c = test_c.run_test_c(mc=True)
    test_c.check(res_c)
    print("\nTest C -- causal filtering version")
    print(f"  P(theta2) closed form: {res_c['P2_closed']:.10f}")
    print(f"  P(theta1) CARE (garbled, augmented state): {res_c['P1_care']:.10f}  (> P(theta2))")
    mcc = res_c["mc"]
    print(f"  MC ({mcc['runs']} runs): MSE theta2 {mcc['mse_theta2']:.4f}, "
          f"MSE theta1 {mcc['mse_theta1']:.4f}  (ordering matches CARE)")
    print("  matched-variance P(tau), section 6.2 scale (sampled-system values):")
    for r in res_c["part2"]:
        print(f"    tau={r['tau']:<5} P = {r['P_dt5e-4']:.7f}   (dt 1e-3: {r['P_dt1e-3']:.7f})")
    print(f"  witness: P(1) = {res_c['part2'][3]['P_dt5e-4']:.7f} vs 1/120 = {1/120:.7f}; "
          f"P(1) is the grid max, P(0.25) and P(4) below it -> non-monotone")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
