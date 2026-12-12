"""Extra figures for the EIG / coverage-bonus results (2026-12-07). Run from the project root:
    python explore/figs/fig_extra.py          # writes explore/figs/*.png
other_case.png            demo (catapult) vs ball moved right of the pivot ('other': arm knocked off its supports)
eig_learning_curves.png   held-out and Original-grid P(true) vs interventions: random, EIG-A, MIX, bonus+MIX (β=0.5)
ucbmix_feature_usage.png  Fig 5 (relations used by rules) for bonus+MIX β=0.5
intervened_props.png      which property each method intervened on, per 10-step block
ucbmix_recovery.png       Fig 4 (recovery maps, seed 0, exact sampler replay) for bonus+MIX β=0.5
"""
import os, sys, pickle
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'; os.environ['SDL_VIDEODRIVER'] = 'dummy'
sys.path.insert(0, '.')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import fig_report as fr, rule_model as rm, run_rules as rr, scene as sc, vt_catapult as vc
OUTD = 'explore/figs'
RUNS = {'random': 'data/rules_runs.pkl', 'EIG-A': 'data/rules_eig_A.pkl', 'MIX': 'data/rules_eig_MIX.pkl',
        'bonus + MIX (β = 0.5)': 'explore/ucb/rules_ucbmix_b0.5.pkl'}
COL = {'random': '#888780', 'EIG-A': '#7c3aed', 'MIX': '#2a9d5c', 'bonus + MIX (β = 0.5)': '#eb6834'}
PNAME = {'tool': 'tool position', 'ball_x': 'ball x', 'strut_x': 'pivot x', 'strut_h': 'pivot height', 'cradle_x': 'left-support x',
         'cradle_h': 'left-support height', 'arm_len': 'arm length', 'goal_x': 'goal x', 'goal_h': 'goal height'}
load = lambda f: sorted(pickle.load(open(f, 'rb'))['runs'], key=lambda r: r['seed'])
save = lambda n: (plt.savefig(f'{OUTD}/{n}', dpi=300, bbox_inches='tight', facecolor='white'), plt.close())


def other_case():
    import pygame as pg
    from pyGameWorld.viewer import drawWorld
    from pyGameWorld.helpers import word2Color
    pg.init(); wd0 = sc.demo_world(); act = dict(sc.DEMO_ACTION)
    T = [0.0, 1.5, 2.0, 2.5, 3.5, 10.0]; idx = [int(round(t / vc.DT)) for t in T]
    rows = []
    for v in [200, 390]:
        wd = wd0 if v == 200 else sc.apply(wd0, 'ball_x', v)
        lab, _ = vc.parse(vc.simulate(act, wd=wd), wd=wd)
        w = vc._base_world(wd=wd)
        w.addPlacedCompound('PLACED', vc.tool_polys(act['x'], act['y']), word2Color(act.get('color', 'blue')), 1.)
        ball = w.getObject('Ball'); frames, trail = {}, []
        for i in range(max(idx) + 1):
            s = drawWorld(w); trail.append([int(c) for c in w._invert(ball.getPos())])
            if len(trail) > 1: pg.draw.lines(s, (220, 60, 60), False, trail, 3)
            if i in idx: frames[i] = pg.surfarray.array3d(s).transpose(1, 0, 2)[260:600, 60:600]
            w.step(vc.DT)
        rows.append((v, lab, [frames[i] for i in idx]))
    fig, axs = plt.subplots(2, len(T), figsize=(12, 3.4), gridspec_kw=dict(wspace=0.04, hspace=0.12))
    for r, (v, lab, fs) in enumerate(rows):
        for c, (t, im) in enumerate(zip(T, fs)):
            ax = axs[r, c]; ax.imshow(im); fr.clean(ax)
            if r == 0: ax.set_title(f't = {t:.1f} s', fontsize=10)
        txt = 'ball at left end (demo)' if v == 200 else 'ball right of the pivot'
        axs[r, 0].set_ylabel(f'ball x = {v}\n{txt}\n→ {lab}', fontsize=9, rotation=0, ha='right', va='center', labelpad=6)
    save('other_case.png')


def learning_curves(keys=None, name='eig_learning_curves.png'):
    R = {k: load(f) for k, f in RUNS.items() if keys is None or k in keys}; steps = [h['step'] for h in R['random'][0]['hist']]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    for ax, key, ttl in [(axs[0], 'heldout', 'held-out interventions (n = 300)'), (axs[1], 'original_grid', 'Original tool-position grid (n = 603)')]:
        ends = []
        for k, runs in R.items():
            A = np.array([[h[key] for h in r['hist']] for r in runs]); m, se = A.mean(0), A.std(0, ddof=1) / np.sqrt(len(A))
            ax.fill_between(steps, m - se, m + se, color=COL[k], alpha=.18, lw=0); ax.plot(steps, m, c=COL[k], lw=2, label=k)
            ends.append([m[-1], m[-1], k])
        ends.sort(key=lambda e: e[0])                     # dodge end labels so they don't overlap
        for i in range(1, len(ends)): ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.04)
        for v, yl, k in ends:
            ax.annotate(f'{v:.2f}', (steps[-1], yl), xytext=(4, 0), textcoords='offset points', va='center', fontsize=7.5, color=COL[k])
        ax.axhline(1/3, c=fr.INK2, ls='--', lw=1); ax.set(xlabel='interventions', title=ttl, ylim=(0, 1))
    axs[0].set_ylabel('mean P(true outcome)'); axs[0].legend(frameon=False, fontsize=8, loc='lower right')
    save(name)


def feature_usage():
    runs = load(RUNS['bonus + MIX (β = 0.5)']); steps = [h['step'] for h in runs[0]['hist']]
    U = np.array([[h['usage'] for h in r['hist']] for r in runs]).mean(0); order = np.argsort(-U[-1])[:10]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    im = ax.imshow(U[:, order].T, aspect='auto', cmap=fr.BLUES, vmin=0, vmax=1)
    ax.set_yticks(range(len(order)), [sc.FEATURE_NAMES[i] for i in order]); ax.set_xticks(range(len(steps)), steps)
    ax.grid(False); ax.set_xlabel('interventions'); ax.set_title('bonus + MIX (β = 0.5): relations used by the rules', fontsize=9)
    cb = plt.colorbar(im, pad=0.01); cb.set_label('P(relation used by a rule)'); cb.outline.set_visible(False)
    save('ucbmix_feature_usage.png')


def intervened_props():
    keys = ['random', 'EIG-A', 'bonus + MIX (β = 0.5)']; blocks = np.arange(10)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, k in zip(axs, keys):
        L = pd.concat([r['log'] for r in load(RUNS[k])]); L = L[L.prop != 'demo']; L['b'] = (L.step - 1) // 10
        M = L.groupby(['b', 'prop']).size().unstack(fill_value=0).reindex(columns=sc.PROPS, fill_value=0)
        M = (M.T / M.sum(1)).values
        im = ax.imshow(M, aspect='auto', cmap=fr.BLUES, vmin=0, vmax=0.5)
        ax.set_xticks(blocks, [f'{10*b+1}–{10*b+10}' for b in blocks], rotation=45, fontsize=7); ax.grid(False)
        ax.set_title(k, fontsize=10); ax.set_xlabel('interventions')
    axs[0].set_yticks(range(len(sc.PROPS)), [PNAME[p] for p in sc.PROPS])
    cb = fig.colorbar(im, ax=axs, pad=0.01); cb.set_label('share of interventions\nin the block (8 seeds)'); cb.outline.set_visible(False)
    save('intervened_props.png')


def recovery(seed=0):
    rgb = {o: np.array(to_rgb(fr.OUTC[o])) for o in fr.OUT}; SHOW = [0, 10, 30, 60, 100]
    D = pickle.load(open(RUNS['bonus + MIX (β = 0.5)'], 'rb')); run = [r for r in D['runs'] if r['seed'] == seed][0]
    model = rm.RuleListModel(D['lo'], D['hi'], **rr.PRIOR); X, y = run['X'], run['y']
    E1 = rr.grid_set('Original', 'data/gt_catapult_det.csv'); smp = rr.Sampler(model, 1000 + seed); maps, scores = {}, {}
    def checkpoint(t):
        S = smp.advance(X[:t + 1], y[:t + 1], rr.ITER_EVAL, keep=True)
        P = rm.predictive(model, S, X[:t + 1], y[:t + 1], E1[0]); scores[t] = rr.p_true(P, E1[1])
        if t in SHOW: maps[t] = P
    checkpoint(0)
    for t in range(1, rr.N_INTERVENTIONS + 1):
        if t in rr.CHECKPOINTS: checkpoint(t)
        else: smp.advance(X[:t + 1], y[:t + 1], rr.ITER_PER_STEP)
    logged = {h['step']: h['original_grid'] for h in run['hist']}
    assert all(abs(scores[t] - logged[t]) < 1e-9 for t in SHOW), (scores, logged)
    def omap(ax, P, title):
        vc.draw_scene(ax, alpha=0.3)
        for (gx, gy), p in zip(E1[2], P):
            k = int(np.argmax(p)); ax.add_patch(plt.Rectangle((gx - 10, gy - 10), 20, 20, fc=rgb[fr.OUT[k]], alpha=0.15 + 0.8 * float(p.max()), lw=0))
        ax.set_title(title, fontsize=10); fr.clean(ax)
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.4), gridspec_kw=dict(hspace=0.25, wspace=0.08)); axs = axs.ravel()
    omap(axs[0], np.eye(3)[E1[1]], 'ground truth (603 tool placements)')
    for ax, t in zip(axs[1:], SHOW):
        omap(ax, maps[t], f'bonus + MIX after {t} interventions\nmean P(true) = {scores[t]:.2f}')
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=fr.OUTC[o]) for o in fr.OUT], labels=fr.OUT, loc='lower center', ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.03), fontsize=10)
    save('ucbmix_recovery.png'); print('recovery scores', {t: round(scores[t], 3) for t in SHOW})


if __name__ == '__main__':
    other_case()
    with plt.rc_context(fr.RC): learning_curves(); feature_usage(); intervened_props()
    recovery()
    print('wrote', OUTD)
