#!/usr/bin/env python3
"""The PNLS baseline ablation, drawn from docs/pnls_baseline_ablation.csv.

  (a) stage-1 centre (C2_0, K_0) per dataset, fitted C -> pinned C as an
      arrow, with the stage-2 search box of the fitted-C centre
  (b) the calibrated pair (C2*, K*) the two centres lead to
  (c) the final CoM-offset error against the load cell, both conventions
      side by side, with the two RMS values

Usage: python analysis/pnls_baseline_ablation_figure.py [in.csv] [out.png]
"""
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FREE, PIN = '#c0392b', '#1f3b66'


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else 'docs/pnls_baseline_ablation.csv'
    out = sys.argv[2] if len(sys.argv) > 2 else 'docs/exp_pnls_baseline_ablation.png'
    rows = list(csv.DictReader(open(src)))
    keys = sorted({(r['case'], r['axis']) for r in rows})
    R = {(r['case'], r['axis'], r['mode']): {k: float(v) for k, v in r.items() if k not in ('case', 'axis', 'mode')}
         for r in rows}
    lab = [f'{c[-1]}/{a}' for c, a in keys]            # e.g. 1/Mx

    fig, (A, B, C) = plt.subplots(1, 3, figsize=(13.4, 4.2))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.14, wspace=0.28)

    # (a) stage-1 centres
    for (c, a), l in zip(keys, lab):
        f, p = R[(c, a, 'free C')], R[(c, a, 'pinned C')]
        A.annotate('', (p['c2_0'], p['k_0']), (f['c2_0'], f['k_0']),
                   arrowprops=dict(arrowstyle='-|>', color='0.45', lw=1.0, shrinkA=3, shrinkB=3))
        A.plot(f['c2_0'], f['k_0'], 'o', ms=6, color=FREE, zorder=4)
        A.plot(p['c2_0'], p['k_0'], 's', ms=5.5, color=PIN, zorder=4)
        A.text(f['c2_0'] + 0.05, f['k_0'], l, fontsize=7.5, color='0.3', va='center')
        bx = f['c2_0'] * np.array([0.75, 1.25, 1.25, 0.75, 0.75])
        by = f['k_0'] * np.array([0.60, 0.60, 1.40, 1.40, 0.60])
        A.plot(bx, by, '-', lw=0.5, color=FREE, alpha=0.35)
    A.plot([], [], 'o', color=FREE, label='fitted $C$ (frozen convention)')
    A.plot([], [], 's', color=PIN, label='pinned $C$ (pre-segment median)')
    A.plot([], [], '-', lw=0.5, color=FREE, alpha=0.5, label='stage-2 grid box of the fitted-$C$ centre')
    A.set_xlabel(r'stage-1 centre $C_2^{0}$ [rad/s]', fontsize=10)
    A.set_ylabel(r'stage-1 centre $K^{0}$ [(N$\cdot$m)$^{-1}$]', fontsize=10)
    A.set_title('(a) stage 1: per-dataset PNLS medians', fontsize=10)
    A.legend(fontsize=7.5, loc='upper right', framealpha=0.95)
    A.grid(alpha=0.25, lw=0.4)

    # (b) calibrated pairs
    same = 0
    for (c, a), l in zip(keys, lab):
        f, p = R[(c, a, 'free C')], R[(c, a, 'pinned C')]
        if abs(f['c2'] - p['c2']) < 1e-9 and abs(f['k'] - p['k']) < 1e-9:
            same += 1
        B.annotate('', (p['c2'], p['k']), (f['c2'], f['k']),
                   arrowprops=dict(arrowstyle='-|>', color='0.45', lw=1.0, shrinkA=3, shrinkB=3))
        B.plot(f['c2'], f['k'], 'o', ms=6, color=FREE, zorder=4)
        B.plot(p['c2'], p['k'], 's', ms=5.5, color=PIN, zorder=4)
        B.text(f['c2'] + 0.05, f['k'], l, fontsize=7.5, color='0.3', va='center')
    B.set_xlabel(r'calibrated $C_2^{*}$ [rad/s]', fontsize=10)
    B.set_ylabel(r'calibrated $K^{*}$ [(N$\cdot$m)$^{-1}$]', fontsize=10)
    B.set_title(f'(b) stage 2: calibrated pair  ({same}/10 identical)', fontsize=10)
    B.grid(alpha=0.25, lw=0.4)

    # (c) final offset error
    x = np.arange(len(keys))
    ef = np.array([R[(c, a, 'free C')]['err'] for c, a in keys])
    ep = np.array([R[(c, a, 'pinned C')]['err'] for c, a in keys])
    C.bar(x - 0.19, ef, 0.36, color=FREE, label=f'fitted $C$:  RMS {np.sqrt(np.mean(ef ** 2)):.2f} mm')
    C.bar(x + 0.19, ep, 0.36, color=PIN, label=f'pinned $C$:  RMS {np.sqrt(np.mean(ep ** 2)):.2f} mm')
    C.axhline(0, lw=0.6, color='0.4')
    C.set_xticks(x)
    C.set_xticklabels(lab, fontsize=8, rotation=45, ha='right')
    C.set_ylabel('CoM-offset error vs load cell [mm]', fontsize=10)
    d = np.abs(ep - ef)
    C.set_title(f'(c) final estimate  (|difference| median {np.median(d):.2f}, max {d.max():.2f} mm)', fontsize=10)
    C.legend(fontsize=8, loc='upper left', framealpha=0.95)
    C.grid(alpha=0.25, lw=0.4, axis='y')
    for ax in (A, B, C):
        ax.tick_params(labelsize=8.5)
    fig.suptitle('PNLS baseline convention: fitted $C$ (as frozen) against $C$ pinned to the pre-segment median',
                 fontsize=10.5, y=0.97)
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print('written', out)


if __name__ == '__main__':
    main()
