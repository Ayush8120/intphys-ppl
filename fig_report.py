"""All figures of the M2 report, from the saved runs. Run from the project root after run_rules.py:
    python fig_report.py            # writes figures/
  trajectories.png        one noise-free ball path per mini-interaction on the Original level
  variants_grid.png       the Original level and the 10 test variants
  rules_learning_curves.png, rules_feature_usage.png, rules_map_{original,v231530,v231916}.png, rules_transfer.png,
  rules_learned.txt       (the learned-rules table)
  rules_recovery.png      ground truth vs posterior maps after 0/10/30/60/100 interventions (seed 0; the sampler is
                          replayed exactly with run_rules' RNG and schedule, and checked against the logged scores)
Recovered 2026-12-06 from the scripts that made the submitted figures; reruns are byte-identical to them.
"""
import os, pickle
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import vt_catapult as vc, scene as sc, rule_model as rm, run_rules as rr

OUT = rr.OUT
OUTC = {'stationary': '#1baf7a', 'catapult': '#eb6834', 'rolling': '#2a78d6'}
DESC = {'Original': 'original level (training)', 'v230215': 'larger ball (r 15 → 29.5)', 'v230302': 'smaller ball (r 15 → 4.5)',
        'v230410': 'whole catapult shifted left', 'v230518': 'catapult raised on tall supports', 'v231530': 'arm extended to the left',
        'v231710': 'arm extended left, shortened right;\nball moved left', 'v231806': 'thick arm, tall back wall;\nball starts high',
        'v231916': 'taller goal', 'v232427': 'shorter goal', 'v232802': 'much larger ball (r 47), moved right'}
SAVE = lambda name: plt.savefig(f'figures/{name}', dpi=300, bbox_inches='tight', facecolor='white')


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#c3c2b7')


# ======================================================================= trajectories + variants grid
def fig_trajectories():
    gt = pd.read_csv('data/gt_catapult_det.csv'); gt = gt[gt.color == 'blue']

    def pick(lab, x0, y0):
        g = gt[gt.outcome == lab]; i = ((g.x - x0) ** 2 + (g.y - y0) ** 2).idxmin(); return dict(x=float(g.x[i]), y=float(g.y[i]))
    EX = [('stationary', pick('stationary', 220, 320), 'tool left of pivot'),
          ('catapult', dict(x=400.0, y=420.0), 'the demonstration'),
          ('rolling', pick('rolling', 330, 260), 'tool right of pivot, low')]
    base = vc.baseline()
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.0), gridspec_kw=dict(wspace=0.12))
    for ax, (lab, a, why) in zip(axs[:3], EX):
        tr = vc.simulate(a); assert vc.parse(tr)[0] == lab
        vc.draw_scene(ax, a, alpha=0.45)
        ax.plot(*base['ball'].T, ':', c='k', lw=1); ax.plot(*tr['ball'].T, '-', c=OUTC[lab], lw=2.2); ax.plot(*tr['ball'][-1], 'o', c=OUTC[lab], ms=5)
        ax.set_title(f"{lab}: {why}\ntool at ({a['x']:.0f}, {a['y']:.0f})", fontsize=9)
        clean(ax)
    axs[3].axis('off')
    axs[3].legend(handles=[plt.Line2D([], [], c=OUTC[o], lw=3) for o in OUT] + [plt.Line2D([], [], c='k', ls=':', lw=1)],
                  labels=[f'ball path: {o}' for o in OUT] + ['ball path with no tool'], loc='center', frameon=False, fontsize=9)
    SAVE('trajectories.png'); plt.close()


def fig_variants_grid():
    fig, axs = plt.subplots(3, 4, figsize=(11, 8.6)); axs = axs.ravel()
    for ax, lv in zip(axs, ['Original'] + list(vc.VARIANTS)):
        vc.draw_scene(ax, level=lv, alpha=0.9)
        clean(ax)
        ax.set_title(f'{lv}\n{DESC[lv]}', fontsize=9, color='#0b0b0b')
    axs[-1].axis('off')
    plt.tight_layout()
    SAVE('variants_grid.png'); plt.close()


# ======================================================================= rule-list results
RC = {'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
      'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e',
      'ytick.color': '#52514e', 'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6,
      'figure.facecolor': 'white', 'savefig.dpi': 300, 'savefig.bbox': 'tight'}
INK2 = '#52514e'
S1, S2 = '#2a78d6', '#eb6834'
BLUES = LinearSegmentedColormap.from_list('b', ['#fcfcfb', '#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'])


def fig_rules():
    R = pickle.load(open('data/rules_runs.pkl', 'rb')); runs = R['runs']
    model = rm.RuleListModel(R['lo'], R['hi'])
    steps = [h['step'] for h in runs[0]['hist']]

    # learning curves
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for key, c, nm in [('heldout', S1, f"held-out interventions (n={R['n_heldout']})"),
                       ('original_grid', S2, 'Original tool-position grid (n=603)')]:
        A = np.array([[h[key] for h in r['hist']] for r in runs])
        axs[0].fill_between(steps, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color=c, alpha=.15, lw=0)
        axs[0].plot(steps, A.mean(0), c=c, lw=2, label=nm)
        axs[0].annotate(f'{A.mean(0)[-1]:.2f}', (steps[-1], A.mean(0)[-1]), xytext=(4, 0), textcoords='offset points',
                        va='center', color='#0b0b0b', fontsize=8)
    axs[0].axhline(1/3, c=INK2, ls='--', lw=1, label='uniform guess (1/3)')
    axs[0].set(ylim=(0, 1), xlabel='interventions', ylabel='mean P(true outcome)'); axs[0].legend(frameon=False, fontsize=8, loc='lower right')
    NR = np.array([[h['n_rules'] for h in r['hist']] for r in runs])
    axs[1].fill_between(steps, NR.mean(0) - NR.std(0), NR.mean(0) + NR.std(0), color=S1, alpha=.15, lw=0)
    axs[1].plot(steps, NR.mean(0), c=S1, lw=2)
    axs[1].set(xlabel='interventions', ylabel='rules in list (posterior mean)', ylim=(0, None))
    plt.tight_layout(); plt.savefig('figures/rules_learning_curves.png'); plt.close()

    # which relations are used (top 10 at the end)
    U = np.array([[h['usage'] for h in r['hist']] for r in runs]).mean(0)
    order = np.argsort(-U[-1])[:10]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    im = ax.imshow(U[:, order].T, aspect='auto', cmap=BLUES, vmin=0, vmax=1)
    ax.set_yticks(range(len(order)), [sc.FEATURE_NAMES[i] for i in order]); ax.set_xticks(range(len(steps)), steps)
    ax.grid(False); ax.set_xlabel('interventions')
    cb = plt.colorbar(im, pad=0.01); cb.set_label('P(relation used by a rule)'); cb.outline.set_visible(False)
    plt.tight_layout(); plt.savefig('figures/rules_feature_usage.png'); plt.close()

    # predicted vs ground-truth maps
    def outcome_map(ax, level, P, xy, title):
        vc.draw_scene(ax, level=level, alpha=0.35)
        for (x, y), p in zip(xy, P):
            ax.add_patch(plt.Rectangle((x - 10, y - 10), 20, 20, fc=to_rgb(OUTC[OUT[int(np.argmax(p))]]),
                                       alpha=0.15 + 0.8 * float(p.max()), lw=0))
        ax.set_title(title, fontsize=9); ax.grid(False)

    def map_pair(level, path, fname):
        X, y, xy = rr.grid_set(level, path)
        P = rm.predictive(model, runs[0]['final_samples'], runs[0]['X'], runs[0]['y'], X)
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.7))
        outcome_map(axs[0], level, P, xy, f'{level}: predicted, seed 0 (mean P(true) = {P[np.arange(len(y)), y].mean():.2f})')
        outcome_map(axs[1], level, np.eye(3)[y], xy, f'{level}: ground truth')
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=OUTC[o]) for o in OUT], labels=OUT, loc='lower center',
                   ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
        plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig(fname); plt.close()

    map_pair('Original', 'data/gt_catapult_det.csv', 'figures/rules_map_original.png')
    map_pair('v231916', 'data/gt_catapult_variants_det.csv', 'figures/rules_map_v231916.png')   # best transfer
    map_pair('v231530', 'data/gt_catapult_variants_det.csv', 'figures/rules_map_v231530.png')   # worst transfer

    # transfer
    T = pd.concat([r['transfer'] for r in runs]).groupby('level')[['zero_shot', 'one_obs']].agg(['mean', 'std'])
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(T)); w = 0.38
    for i, (c, col, nm) in enumerate([('zero_shot', S1, 'zero-shot'), ('one_obs', S2, 'after 1 observation')]):
        ax.bar(x + (i - .5) * w, T[c]['mean'], w - 0.03, yerr=T[c]['std'], color=col, label=nm,
               error_kw=dict(ecolor=INK2, lw=0.8, capsize=0))
    ax.axhline(1/3, c=INK2, ls='--', lw=1, label='uniform guess (1/3)')
    ax.set_xticks(x, T.index, rotation=30); ax.set(ylim=(0, 1), ylabel='mean P(true outcome)'); ax.grid(axis='x', visible=False)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc='upper left')
    plt.tight_layout(); plt.savefig('figures/rules_transfer.png'); plt.close()

    # learned rules as text (the report's learned-rules table)
    with open('figures/rules_learned.txt', 'w') as fh:
        for r in runs:
            top = r['hist'][-1]['rules'][0]; rules = top['example']
            med, lo, hi = list(top['t_med']), list(top['t_lo']), list(top['t_hi'])
            C = model.counts(rules, r['X'], r['y']); P = model.dc.pred(C); j = 0
            fh.write(f"seed {r['seed']}  (structure freq {top['freq']:.2f})\n")
            for i, rule in enumerate(rules):
                ps = []
                for f, d, _ in rule:
                    ps.append(f"{sc.FEATURE_NAMES[f]} {'<' if d == 0 else '>'} {med[j]:.0f} [{lo[j]:.0f},{hi[j]:.0f}]"); j += 1
                fh.write(f"  {'IF' if i == 0 else 'ELIF'} {' AND '.join(ps)} -> {OUT[int(np.argmax(P[i]))]} "
                         f"P={P[i].max():.2f} n={int(C[i].sum())}\n")
            fh.write(f"  ELSE -> {OUT[int(np.argmax(P[-1]))]} P={P[-1].max():.2f} n={int(C[-1].sum())}\n\n")


# ======================================================================= recovery maps (seed 0, exact replay)
def fig_recovery():
    rgb = {o: np.array(to_rgb(OUTC[o])) for o in OUT}
    SEED, SHOW = 0, [0, 10, 30, 60, 100]
    R = pickle.load(open('data/rules_runs.pkl', 'rb')); run = R['runs'][SEED]
    model = rm.RuleListModel(R['lo'], R['hi']); X, y = run['X'], run['y']
    E1 = rr.grid_set('Original', 'data/gt_catapult_det.csv')
    smp = rr.Sampler(model, 1000 + SEED); maps, scores = {}, {}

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
            k = int(np.argmax(p)); ax.add_patch(plt.Rectangle((gx - 10, gy - 10), 20, 20, fc=rgb[OUT[k]], alpha=0.15 + 0.8 * float(p.max()), lw=0))
        ax.set_title(title, fontsize=10); clean(ax)
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 7.4), gridspec_kw=dict(hspace=0.25, wspace=0.08)); axs = axs.ravel()
    omap(axs[0], np.eye(3)[E1[1]], 'ground truth (603 tool placements)')
    for ax, t in zip(axs[1:], SHOW):
        omap(ax, maps[t], f'posterior after {t} interventions\nmean P(true) = {scores[t]:.2f}')
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=OUTC[o]) for o in OUT], labels=OUT, loc='lower center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.03), fontsize=10)
    SAVE('rules_recovery.png'); plt.close()
    print('recovery scores', {t: round(scores[t], 3) for t in SHOW})


if __name__ == '__main__':
    os.makedirs('figures', exist_ok=True)
    with plt.rc_context(): fig_trajectories()
    with plt.rc_context(): fig_variants_grid()
    with plt.rc_context(RC): fig_rules()
    with plt.rc_context(): fig_recovery()
    print('wrote figures/')
