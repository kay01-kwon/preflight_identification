#!/usr/bin/env python3
"""Does the PNLS baseline convention matter?  Stage 1 of the two-stage
calibration with the baseline C fitted (the convention that produced the
frozen constants) against C pinned to the pre-segment median (the
convention of the deployed detector), carried through stage 2 and the
final identification.

For every dataset: per-run PNLS -> medians (C2_0, K_0) -> 9x9 score
grid around them -> (C2*, K*) -> M_ff and the CoM offset against the
load-cell truth.  Same code paths as analysis/pnls_centred.py; the only
switch is pin_baseline.

Usage: PYTHONPATH=<stubs> python analysis/pnls_baseline_ablation.py [out.csv]
"""
import contextlib
import csv
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import critical_value_getter_piecewise as cvp                       # noqa: E402
from constrained_calibration import prepare, score, MASS_KG, G, ROOT  # noqa: E402
from pnls_constants import PNLS_CONSTANTS                           # noqa: E402
from utils.extractor import load_excitation_dataset                 # noqa: E402

TRUTH = {('case_01', 'Mx'): -2.90, ('case_01', 'My'): -11.45, ('case_02', 'Mx'): -14.29,
         ('case_02', 'My'): -9.90, ('case_03', 'Mx'): -5.26, ('case_03', 'My'): 3.14,
         ('case_04', 'Mx'): 6.67, ('case_04', 'My'): 2.40, ('case_05', 'Mx'): 10.91,
         ('case_05', 'My'): -10.89}
SIGN = {'Mx': +1.0, 'My': -1.0}
MODES = (('free C', False), ('pinned C', True))


def stage1(bags, axis, gated, pin):
    by_bag = {b.name: b for b in bags}
    c2s, ks, cs, rel = [], [], [], []
    for name in sorted(gated):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                crit, fit = cvp.extract_piecewise(by_bag[name], axis, model='cosh', cosh_c2=None,
                                                  ramp_gain=None, pin_baseline=pin)
            c1, c2, c = fit['params']
            mdot = abs(cvp.commanded_ramp_rate(name))
            if mdot > 1e-6 and np.isfinite(c1) and np.isfinite(c2):
                c2s.append(abs(c2))
                ks.append(abs(c1) / mdot)
                cs.append(c)
        except Exception:
            continue
    return np.array(c2s), np.array(ks), np.array(cs)


def stage2(prep, c2_0, k_0):
    best = (np.inf, c2_0, k_0)
    for c2 in c2_0 * np.linspace(0.75, 1.25, 9):
        for k in k_0 * np.linspace(0.60, 1.40, 9):
            s = score(prep, float(c2), float(k))
            if s < best[0]:
                best = (s, float(c2), float(k))
    return best


def identify(bags, axis, key, c2, k):
    w = MASS_KG[key[0]] * G
    with contextlib.redirect_stdout(io.StringIO()):
        cr, _ = cvp.extract_piecewise_batch(bags, axis, cosh_c2=c2, ramp_gain=k)
    p = [c.onset_moment for c in cr if c.bag_name.startswith('pos')]
    n = [c.onset_moment for c in cr if c.bag_name.startswith('neg')]
    mff = 0.5 * (np.mean(p) + np.mean(n))
    return 1e3 * mff, SIGN[key[1]] * 1e3 * mff / w


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'docs/pnls_baseline_ablation.csv'
    rows = []
    for d in sorted(ROOT.glob('case_*/M[xy]')):
        axis = 'x' if d.name == 'Mx' else 'y'
        key = (d.parent.name, d.name)
        with contextlib.redirect_stdout(io.StringIO()):
            bags = load_excitation_dataset(d)
            crits, _ = cvp.extract_piecewise_batch(bags, axis)
        gated = {c.bag_name for c in crits}
        prep = prepare(bags, axis)
        res = {}
        for label, pin in MODES:
            c2s, ks, cs = stage1(bags, axis, gated, pin)
            c2_0, k_0 = float(np.median(c2s)), float(np.median(ks))
            s, c2f, kf = stage2(prep, c2_0, k_0)
            mff, off = identify(bags, axis, key, c2f, kf)
            res[label] = dict(n=len(c2s), c2_0=c2_0, k_0=k_0, c2=c2f, k=kf, score=s,
                              mff=mff, off=off, err=off - TRUTH[key],
                              c_med_deg=float(np.degrees(np.median(cs))))
        fz = PNLS_CONSTANTS[key]
        print(f'{key[0]}/{key[1]}  (frozen C2* {fz[0]:.3f}, K* {fz[1]:.4f})')
        for label, _ in MODES:
            r = res[label]
            print(f'  {label:9s} n={r["n"]:3d}  stage1 C2_0 {r["c2_0"]:.3f} K_0 {r["k_0"]:.4f}  '
                  f'median C {r["c_med_deg"]:+.2f} deg/s  ->  C2* {r["c2"]:.3f} K* {r["k"]:.4f}  '
                  f'M_ff {r["mff"]:+7.1f} mN.m  offset {r["off"]:+6.2f} mm  err {r["err"]:+5.2f}')
            rows.append(dict(case=key[0], axis=key[1], mode=label, **r, truth=TRUTH[key]))
        sys.stdout.flush()

    print('\nsummary over the 10 datasets')
    for label, _ in MODES:
        e = np.array([r['err'] for r in rows if r['mode'] == label])
        print(f'  {label:9s} RMS {np.sqrt(np.mean(e ** 2)):.2f} mm   max|e| {np.abs(e).max():.2f}   mean {e.mean():+.2f}')
    fr = [r for r in rows if r['mode'] == 'free C']
    pn = [r for r in rows if r['mode'] == 'pinned C']
    dc2 = np.array([100 * (b['c2_0'] / a['c2_0'] - 1) for a, b in zip(fr, pn)])
    dk = np.array([100 * (b['k_0'] / a['k_0'] - 1) for a, b in zip(fr, pn)])
    dc2s = np.array([100 * (b['c2'] / a['c2'] - 1) for a, b in zip(fr, pn)])
    dks = np.array([100 * (b['k'] / a['k'] - 1) for a, b in zip(fr, pn)])
    doff = np.array([b['off'] - a['off'] for a, b in zip(fr, pn)])
    print(f'  pinned vs free, stage-1 centre : C2_0 {np.median(dc2):+.1f}% (max |{np.abs(dc2).max():.1f}|%), '
          f'K_0 {np.median(dk):+.1f}% (max |{np.abs(dk).max():.1f}|%)')
    print(f'  pinned vs free, calibrated     : C2* {np.median(dc2s):+.1f}% (max |{np.abs(dc2s).max():.1f}|%), '
          f'K* {np.median(dks):+.1f}% (max |{np.abs(dks).max():.1f}|%)')
    print(f'  pinned vs free, final offset   : median |d| {np.median(np.abs(doff)):.2f} mm, max |d| {np.abs(doff).max():.2f} mm')
    same = sum(abs(a['c2'] - b['c2']) < 1e-9 and abs(a['k'] - b['k']) < 1e-9 for a, b in zip(fr, pn))
    print(f'  identical (C2*, K*) in {same}/10 datasets')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('written', out)


if __name__ == '__main__':
    main()
