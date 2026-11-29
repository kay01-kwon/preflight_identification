#!/usr/bin/env python3
"""Why the PNLS onset bracket is asymmetric, on two measured runs.

Top row: the body rate with the time-quadratic seed fit, the free PNLS
fit and the calibrated COSH fit, the seed, the three onsets and the
bracket [seed - 0.10 s, seed + 0.30 s] (backward part red, forward part
blue).  Bottom row: the profiled cost over the candidate onset, inside
the bracket (the sweep) and outside it (one single-candidate fit per
point, the library's own cost).

  (a) backward example: the free fit presses against the -0.10 s wall;
      outside it the cost keeps falling along the C1-onset ridge into
      the pre-excitation transient -- the wall is what stops the drift
  (b) forward example: the calibrated COSH onset lands well after the
      quadratic seed (the seed is biased early); the forward side has to
      reach it, and it can, because the cost rises steeply on that side

The runs are chosen automatically from the datasets given: (a) the
edge-hitting run with the deepest ridge outside the wall, (b) the run
with the largest COSH-minus-seed delay.

Usage: python analysis/bracket_examples_figure.py [out.png] [case/axis ...]
"""
import contextlib
import io
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import critical_value_getter_piecewise as cvp
from constrained_calibration import ROOT
from pnls_constants import PNLS_CONSTANTS
from utils.extractor import load_excitation_dataset

SEED, FREE, PIN, COSH, SIG = '#1f77b4', '#c0392b', '#e67e22', '#1aa260', '0.55'
BACK, FWD = '#f4c7c3', '#cfe2f3'
BACK_S, FWD_S = 0.10, 0.30


def analyse(bag, axis, c2, k):
    with contextlib.redirect_stdout(io.StringIO()):
        sig = cvp.prepare_signals(bag, axis)
    i0, i1 = cvp.detect_excitation_window(sig['moment'], moment_cap=cvp.MOMENT_CAP.get(axis))
    w = slice(i0, i1 + 1)
    t, om, M = sig['t'][w], sig['omega'][w], sig['moment'][w]
    t = t - t[0]
    md = float(np.polyfit(t, M, 1)[0])
    q = cvp.piecewise_onset_fit(t, om)
    free = cvp.cosh_onset_fit(t, om, M, onset_guess=q['onset_idx'], moment_floor=0.0)
    pin = cvp.cosh_onset_fit(t, om, M, onset_guess=q['onset_idx'], moment_floor=0.0,
                             pin_baseline=True)               # same fit, C pinned to the median
    cal = cvp.cosh_onset_fit(t, om, np.zeros_like(t), onset_guess=None, c2_fixed=c2,
                             moment_floor=0.0, ramp_gain=k, ramp_rate=md)
    return dict(name=bag.name, t=t, om=om, M=M, q=q, free=free, pin=pin, cal=cal, seed=q['onset_idx'])


def wide_profile(d, lo_s=-0.45, hi_s=0.45, n=90):
    """The same profiled cost outside the bracket, one single-candidate
    fit per point (analysis/pnls_cost_figure.py does the same)."""
    t, om, M, s = d['t'], d['om'], d['M'], d['seed']
    dt = float(np.median(np.diff(t)))
    js = np.unique(np.clip(np.round(s + np.linspace(lo_s, hi_s, n) / dt).astype(int), 8, len(t) - 9))
    cs = []
    for g in js:
        r = cvp.cosh_onset_fit(t, om, M, onset_guess=int(g), sweep_back_s=0.0, sweep_ahead_s=0.0,
                               moment_floor=0.0)
        cs.append(r['cost_of'][int(g)])
    return js, np.array(cs)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'docs/exp_bracket_examples.png'
    sets = sys.argv[2:] or ['case_05/My', 'case_05/Mx', 'case_02/My', 'case_01/Mx']
    runs = []
    for cs in sets:
        case, ad = cs.split('/')
        c2, k = PNLS_CONSTANTS[(case, ad)]
        axis = 'x' if ad == 'Mx' else 'y'
        with contextlib.redirect_stdout(io.StringIO()):
            bags = load_excitation_dataset(ROOT / case / ad)
        for bag in bags:
            if cvp.commanded_ramp_rate(bag.name) is None:
                continue
            d = analyse(bag, axis, c2, k)
            d['label'] = f'{case}/{ad}/{bag.name}'
            d['dt'] = float(np.median(np.diff(d['t'])))
            d['d_free'] = (d['free']['onset_idx'] - d['seed']) * d['dt']
            d['d_cal'] = (d['cal']['onset_idx'] - d['seed']) * d['dt']
            d['d_pin'] = (d['pin']['onset_idx'] - d['seed']) * d['dt']
            d['on_wall'] = d['free']['onset_idx'] == d['free']['sweep_lo']
            runs.append(d)
    print(f'{len(runs)} runs; on the backward wall: {sum(r["on_wall"] for r in runs)}')

    # (a): among wall-hitting runs, the one whose cost keeps falling most beyond the wall
    cand = [r for r in runs if r['on_wall']] or runs
    for r in cand:
        js, cs = wide_profile(r, -0.30, 0.0, 31)
        r['ridge_drop'] = float(np.log(cs[js >= r['free']['sweep_lo']].min() / cs.min()))
    a = max(cand, key=lambda r: r['ridge_drop'])
    # (b): the largest forward displacement of the calibrated onset
    b = max(runs, key=lambda r: r['d_cal'])
    for d in (a, b):
        d['wide'] = wide_profile(d)
        print(f'  {d["label"]}: free {d["d_free"]:+.2f} s, pinned-C {d["d_pin"]:+.2f} s, COSH {d["d_cal"]:+.2f} s from the seed'
              f'{"  (on the wall)" if d["on_wall"] else ""}')

    fig, axs = plt.subplots(2, 2, figsize=(11.0, 6.4), sharex='col',
                            gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.08, wspace=0.18))
    for col, (d, tag) in enumerate(((a, '(a) backward side: the wall stops the ridge'),
                                    (b, '(b) forward side: reaching the late physical onset'))):
        t, s = d['t'], d['seed']
        sg = np.sign(np.polyfit(t, d['M'], 1)[0]) or 1.0
        om = sg * d['om']                       # response drawn rising
        tau = t - t[s]
        A, B = axs[0, col], axs[1, col]
        lo, hi = t[d['free']['sweep_lo']] - t[s], t[d['free']['sweep_hi']] - t[s]
        for ax in (A, B):
            ax.axvspan(lo, 0, color=BACK, alpha=0.7, lw=0, zorder=0)
            ax.axvspan(0, hi, color=FWD, alpha=0.7, lw=0, zorder=0)
            ax.axvline(0, color=SEED, ls='--', lw=1.2, zorder=2)
            ax.axvline(d['d_free'], color=FREE, ls='--', lw=1.3, zorder=2)
            ax.axvline(d['d_pin'], color=PIN, ls='--', lw=1.1, zorder=2)
            ax.axvline(d['d_cal'], color=COSH, ls='--', lw=1.3, zorder=2)
            ax.grid(alpha=0.25, lw=0.4)
            ax.tick_params(labelsize=8.5)
        # ── rate and the three fits ──
        A.plot(tau, np.degrees(om), '.', ms=2.6, color=SIG, zorder=1, label=r'measured $\omega$')
        A.plot(tau, np.degrees(sg * d['q']['omega_pred']), '-', lw=1.3, color=SEED, alpha=0.9, zorder=3,
               label='time-quadratic seed fit')
        A.plot(tau, np.degrees(sg * d['free']['omega_pred']), '-', lw=1.6, color=FREE, zorder=4,
               label=r'free PNLS fit ($C_1, C_2$, onset)')
        A.plot(tau, np.degrees(sg * d['pin']['omega_pred']), '--', lw=1.5, color=PIN, zorder=4,
               label=r'PNLS, $C$ pinned to the pre-segment median')
        A.plot(tau, np.degrees(sg * d['cal']['omega_pred']), '-', lw=1.6, color=COSH, zorder=4,
               label=r'calibrated COSH ($C_2^{*}, K^{*}$ pinned)')
        ymax = np.degrees(om).max()
        A.set_ylim(np.degrees(om).min() - 0.42 * ymax, ymax * 1.12)   # room below the data for the onset block
        blk = [(r'seed $j_0$ = 0 (quadratic)', SEED),
               (rf'free PNLS $j^{{*}}$ = {1e3 * d["d_free"]:+.0f} ms', FREE),
               (rf'PNLS, pinned $C$: {1e3 * d["d_pin"]:+.0f} ms', PIN),
               (rf'calibrated COSH $t_c$ = {1e3 * d["d_cal"]:+.0f} ms', COSH)]
        for i_, (txt, colr) in enumerate(blk):          # south-east corner, clear of the rising curve
            A.text(0.98, 0.04 + 0.068 * (len(blk) - 1 - i_), txt, transform=A.transAxes, color=colr,
                   fontsize=8.5, ha='right', va='bottom')
        # band labels at mid-height, inside their bands (the curves are still low there)
        A.text(lo - 0.015, ymax * 0.26, 'backward\n$-0.10$ s', color='#a93226', fontsize=8.5,
               ha='right', va='center')
        A.text(hi / 2, ymax * 0.26, 'forward  $+0.30$ s', color='#1f4e9a', fontsize=8.5,
               ha='center', va='center')
        A.set_title(f'{tag}\n{d["label"]}', fontsize=10)
        A.set_xlim(-0.45, 0.65)
        if col == 0:
            A.set_ylabel(r'$\omega \cdot \mathrm{sign}(\dot M)$ [deg/s]', fontsize=10)
            A.legend(fontsize=7.8, loc='upper left', framealpha=0.92)
        # ── profiled cost ──
        js, cs = d['wide']
        tj = (js - s) * d['dt']
        B.plot(tj, cs, '-', lw=0.9, color='0.6', zorder=1, label='outside the bracket (single-candidate fits)')
        ks = np.array(sorted(d['free']['cost_of']))
        B.plot((ks - s) * d['dt'], [d['free']['cost_of'][k_] for k_ in ks], '-', lw=1.6, color='#1f3b66',
               zorder=3, label='swept inside the bracket')
        B.plot(d['d_free'], d['free']['cost_of'][d['free']['onset_idx']], 'o', ms=7, mfc='none', mec=FREE, mew=1.6,
               zorder=4)
        kp = np.array(sorted(d['pin']['cost_of']))
        B.plot((kp - s) * d['dt'], [d['pin']['cost_of'][k_] for k_ in kp], '--', lw=1.3, color=PIN,
               zorder=3, label='swept, $C$ pinned')
        B.plot(d['d_pin'], d['pin']['cost_of'][d['pin']['onset_idx']], 's', ms=6, mfc='none', mec=PIN, mew=1.4,
               zorder=4)
        B.set_yscale('log')
        B.set_xlabel(r'candidate onset $t_j - t_{j_0}$ [s]  (seed at 0)', fontsize=10)
        if col == 0:
            B.set_ylabel(r'profiled cost$(j)$ [(rad/s)$^2$]', fontsize=10)
            B.legend(fontsize=7.8, loc='upper right', framealpha=0.92)
            B.text((lo - 0.45) / 2, cs.min() * 1.45, 'ridge beyond the wall:\ncost flat or lower,\nnothing stops a drift',
                   color='#a93226', fontsize=8.5, ha='center', va='bottom')
        else:
            B.text(0.03, 0.95, 'no ridge forward:\ncost rises steeply', color='#1f4e9a',
                   fontsize=8.5, ha='left', va='top', transform=B.transAxes)
    fig.savefig(out, dpi=600, bbox_inches='tight')
    print('written', out)


if __name__ == '__main__':
    main()
