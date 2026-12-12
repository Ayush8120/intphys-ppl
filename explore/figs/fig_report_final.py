"""Figures added in the final report (2026-12-11). Run from the repository root after the runs exist
(data/rules_runs.pkl, data/rules_eig_{A,MIX}.pkl, explore/ucb/rules_ucbmix_b0.5.pkl):
    python explore/figs/fig_report_final.py          # writes figures/
  other_case.png               demo vs ball right of the pivot ('other': the arm falls off its supports)
  rules_transfer_zs.png        zero-shot transfer to the 10 variants (random interventions)
  eig_curves_report.png        held-out / Original-grid P(true) vs interventions: random, EIG, MIX
  intervened_props_report.png  share of interventions per property per 10-step block: random, EIG, MIX, bonus + MIX
  eig_where.png                scenes EIG gets wrong, with EIG's and random's predictions
"EIG" in the report is mode A of run_rules_eig.py (data/rules_eig_A.pkl)."""
import io, os, sys, pickle
sys.path.insert(0, '.'); sys.path.insert(0, 'explore/figs')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1'); os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
import fig_extra as fx, fig_report as fr, scene as sc, rule_model as rm, run_rules as rr, vt_catapult as vc

OUT = 'figures'
fx.OUTD = OUT
fx.RUNS = {('EIG' if k == 'EIG-A' else k): v for k, v in fx.RUNS.items()}
fx.COL = {('EIG' if k == 'EIG-A' else k): v for k, v in fx.COL.items()}
save = lambda n: (plt.savefig(f'{OUT}/{n}', dpi=300, bbox_inches='tight', facecolor='white'), plt.close())


def transfer_zero_shot():
    runs = pickle.load(open('data/rules_runs.pkl', 'rb'))['runs']
    T = pd.concat([r['transfer'] for r in runs]).groupby('level')[['zero_shot']].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); x = np.arange(len(T))
    ax.bar(x, T['zero_shot']['mean'], 0.5, yerr=T['zero_shot']['std'], color=fr.S1, label='zero-shot',
           error_kw=dict(ecolor=fr.INK2, lw=0.8, capsize=0))
    ax.axhline(1/3, c=fr.INK2, ls='--', lw=1, label='uniform guess (1/3)')
    ax.set_xticks(x, T.index, rotation=30); ax.set(ylim=(0, 1), ylabel='mean P(true outcome)'); ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, ncol=2, fontsize=8, loc='upper left')
    plt.tight_layout(); plt.savefig(f'{OUT}/rules_transfer_zs.png'); plt.close()


def props(name='intervened_props_report.png'):
    keys = ['random', 'EIG', 'MIX', 'bonus + MIX (β = 0.5)']; blocks = np.arange(10)
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.6), sharey=True, gridspec_kw=dict(wspace=0.06, hspace=0.55)); axs = axs.ravel()
    for ax, k in zip(axs, keys):
        L = pd.concat([r['log'] for r in fx.load(fx.RUNS[k])]); L = L[L.prop != 'demo']; L['b'] = (L.step - 1) // 10
        M = L.groupby(['b', 'prop']).size().unstack(fill_value=0).reindex(columns=sc.PROPS, fill_value=0)
        im = ax.imshow((M.T / M.sum(1)).values, aspect='auto', cmap=fr.BLUES, vmin=0, vmax=0.5)
        ax.set_xticks(blocks[::3], [f'{10*b+1}–{10*b+10}' for b in blocks[::3]], fontsize=8); ax.grid(False)
        ax.set_title(k, fontsize=11); ax.set_xlabel('interventions', fontsize=9)
        ax.set_yticks(range(len(sc.PROPS)), [fx.PNAME[p] for p in sc.PROPS], fontsize=9)
    cb = fig.colorbar(im, ax=axs, pad=0.02, fraction=0.04)
    cb.set_label('share of interventions in the 10-step block\n(8 seeds; random = 1/9 ≈ 0.11 each)', fontsize=9); cb.outline.set_visible(False)
    save(name)


def scene_png(wd, action):
    """t = 0 frame of a scene with the tool placed, as the Virtual Tools viewer draws it (600 x 600)."""
    import pygame as pg
    from pyGameWorld.viewer import drawWorld
    from pyGameWorld.helpers import word2Color
    pg.init()
    w = vc._base_world(wd=wd)
    w.addPlacedCompound('PLACED', vc.tool_polys(action['x'], action['y']), word2Color('blue'), 1.)
    a = pg.surfarray.array3d(drawWorld(w)).transpose(1, 0, 2)
    b = io.BytesIO(); Image.fromarray(a).save(b, format='PNG'); return b.getvalue()


def eig_where():
    wd0 = sc.demo_world(); a = dict(sc.DEMO_ACTION)
    cases = [('demonstration', wd0, 'left support at x = 165'),
             ('left support moved', sc.apply(wd0, 'cradle_x', 230.0), 'left support at x = 230'),
             ('goal raised', sc.apply(wd0, 'goal_h', 220.0), 'goal top 220 px above the floor')]
    P = {}
    for nm, f in [('EIG', 'data/rules_eig_A.pkl'), ('random', 'data/rules_runs.pkl')]:
        D = pickle.load(open(f, 'rb')); model = rm.RuleListModel(D['lo'], D['hi'], **rr.PRIOR)
        Xq = np.array([sc.features(wd, a) for _, wd, _ in cases])
        P[nm] = np.mean([rm.predictive(model, r['final_samples'], r['X'], r['y'], Xq) for r in D['runs']], 0)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 5.0))
    fmt = lambda p: ' / '.join(f'{v:.2f}' for v in p)
    for k, (ax, (nm, wd, sub)) in enumerate(zip(axs, cases)):
        truth = rr.observe(wd, a)
        ax.imshow(Image.open(io.BytesIO(scene_png(wd, a))).crop((0, 120, 600, 600))); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'{nm}\n({sub})', fontsize=10)
        ax.set_xlabel(f'true outcome: {truth}\nP(stat / cat / roll), EIG:  {fmt(P["EIG"][k])}\n'
                      f'P(stat / cat / roll), random: {fmt(P["random"][k])}', fontsize=8.5)
        print(nm, truth, P['EIG'][k].round(2), P['random'][k].round(2))
    plt.tight_layout(); plt.savefig(f'{OUT}/eig_where.png', dpi=250, bbox_inches='tight', facecolor='white'); plt.close()


if __name__ == '__main__':
    with plt.rc_context(fr.RC):
        fx.other_case()
        transfer_zero_shot()
        fx.learning_curves(['random', 'EIG', 'MIX'], 'eig_curves_report.png')
        props()
        eig_where()
    print('wrote', ', '.join(['other_case.png', 'rules_transfer_zs.png', 'eig_curves_report.png', 'intervened_props_report.png', 'eig_where.png']))
