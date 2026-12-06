"""Virtual Tools Catapult level (+ its structural variants): simulate a tool placement and parse it
into a mini-interaction.

Coordinates are pyGameWorld's: pixels, origin bottom-left, y UP.

Action / features (M2 start):  {'x', 'y'}  = centre of the placed tool,  'color' = tool colour.
Outcomes (mini-interactions on the Ball):  stationary | catapult | rolling   (+ 'other' = parser fallthrough)

Every function takes `level=<name>` (a key of LEVELS); default 'Original'.
"""
import copy
import glob
import json
import os
import sys

import numpy as np

# Virtual Tools code + levels live in the sibling checkout ../gen-tool-use (next to this repo).
# Override with the environment variable GEN_TOOL_USE=/path/to/gen-tool-use if it is elsewhere.
_HERE = os.path.dirname(os.path.realpath(__file__))   # realpath: also works through symlinks
GEN_TOOL_USE = os.environ.get('GEN_TOOL_USE', os.path.join(_HERE, '..', 'gen-tool-use'))
VT_ENV = os.path.normpath(os.path.join(GEN_TOOL_USE, 'tool-games', 'environment'))
if VT_ENV not in sys.path:
    sys.path.insert(0, VT_ENV)
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

from pyGameWorld import loadFromDict, noisifyWorld  # noqa: E402
from pyGameWorld.helpers import word2Color          # noqa: E402

LEVEL_PATH = os.path.join(VT_ENV, 'Trials/Original/Catapult.json')
VARIANT_DIR = os.path.normpath(os.path.join(GEN_TOOL_USE, 'few-shot-learner', 'virtual-tools-backbone',
                                            'virtualtools', 'trials', 'Original', 'Catapult'))

# name -> level dict. Variants keep their timestamp suffix as the name (e.g. 'v230215').
LEVELS = {'Original': json.load(open(LEVEL_PATH))}
VARIANT_EDITS = {}   # name -> the template describing what was changed relative to Original
for _f in sorted(glob.glob(os.path.join(VARIANT_DIR, 'Catapult_*.json'))):
    _nm = 'v' + os.path.basename(_f).split('-')[1].split('.')[0]
    LEVELS[_nm] = json.load(open(_f))
    _t = os.path.join(VARIANT_DIR, 'templates', os.path.basename(_f))
    VARIANT_EDITS[_nm] = json.load(open(_t)) if os.path.exists(_t) else None
VARIANTS = [k for k in LEVELS if k != 'Original']
LEVEL = LEVELS['Original']   # back-compat

TOOL = 'obj2'                                  # the 72x72 square (the demo tool in the proposal figure)
COLORS = ['blue', 'red', 'green', 'grey']      # red = ball's colour, green = goal's colour
OUTCOMES = ['stationary', 'catapult', 'rolling']
ALL_LABELS = OUTCOMES + ['other']

# SSUP collision noise (Allen et al. 2020): direction + elasticity only, sigma = 0.1  (unused for now)
SSUP_NOISE = dict(noise_position_static=0, noise_position_moving=0,
                  noise_collision_direction=0.1, noise_collision_elasticity=0.1,
                  noise_gravity=0, noise_object_friction=0, noise_object_density=0,
                  noise_object_elasticity=0)

# Parser thresholds (justified in notebook 01, section 3)
CONTACT_GAP = 2.0   # px: ball surface within this of a catapult shape => "on the platform"
EPS_DEV = 40.0      # px: max deviation from the no-tool baseline below this => stationary
HOP_MIN = 15.0      # px: rise above lift-off height needed for a catapult
AIR_MIN = 0.3       # s : minimum airborne time after lift-off for a catapult

T_MAX, DT = 10.0, 0.1


def geometry(level='Original'):
    """Per-level landmarks (for binning features relative to the mechanism)."""
    o = LEVELS[level]['world']['objects']
    sx = [v[0] for v in o['Strut']['vertices']]
    pts = [v for p in o['Catapult']['polys'] for v in p]
    return dict(pivot_x=(min(sx) + max(sx)) / 2, strut_top=max(v[1] for v in o['Strut']['vertices']),
                arm_x=(min(v[0] for v in pts), max(v[0] for v in pts)),
                arm_top=max(v[1] for v in o['Catapult']['polys'][-1]),
                ball=tuple(o['Ball']['position']), ball_r=o['Ball']['radius'])


# Original-level constants kept for notebook 01
_g = geometry()
PIVOT_X, ARM_X = _g['pivot_x'], (165.0, _g['arm_x'][1])


# --------------------------------------------------------------------------- simulation
def _world_dict(level='Original', ball_x=None):
    wd = copy.deepcopy(LEVELS[level]['world'])
    wd['gcond'] = None              # never stop early on goal success
    if ball_x is not None:          # intervention: slide the ball along the arm (keeps its height)
        wd['objects']['Ball']['position'] = [float(ball_x), wd['objects']['Ball']['position'][1]]
    return wd


def _base_world(level='Original', ball_x=None, wd=None):
    """wd = an explicit (already edited) world dict; overrides level/ball_x."""
    if wd is not None:
        wd = copy.deepcopy(wd); wd['gcond'] = None
        return loadFromDict(wd)
    return loadFromDict(_world_dict(level, ball_x))


def ball_x_range(level='Original'):
    """Ball-centre x range that keeps the ball on the arm (back wall .. free end)."""
    o = LEVELS[level]['world']['objects']
    back = max(v[0] for v in o['Catapult']['polys'][0])      # inner face of the back wall
    g = geometry(level)
    return back + g['ball_r'], g['arm_x'][1] - g['ball_r']


def tool_polys(x, y, tool=TOOL, level='Original'):
    return [[[vx + x, vy + y] for vx, vy in poly] for poly in LEVELS[level]['tools'][tool]]


def is_valid(action, tool=TOOL, level='Original', ball_x=None, wd=None):
    """False if the placement overlaps an object or leaves the screen."""
    x, y = action['x'], action['y']
    if not (0 < x < 600 and 0 < y < 600):
        return False
    w = _base_world(level, ball_x, wd)
    return not any(w.checkCollision((x, y), p) for p in LEVELS[level]['tools'][tool])


def _ball_gap(ball, obj):
    p = ball._cpBody.position
    return min(s.point_query(p).distance for s in obj._exposeShapes()) - ball.getRadius()


def simulate(action=None, noise=None, seed=None, tool=TOOL, level='Original', ball_x=None, wd=None, T=T_MAX, dt=DT):
    """Roll out one placement. action=None => no tool (baseline).

    Returns dict of arrays sampled every dt: t, ball (N,2), gap (N,), tool (N,2), ball_local (N,2)
    — or None if the placement is invalid.
    """
    w = _base_world(level, ball_x, wd)
    if action is not None:
        if not is_valid(action, tool, level, ball_x, wd):
            return None
        w.addPlacedCompound('PLACED', tool_polys(action['x'], action['y'], tool, level),
                            word2Color(action.get('color', 'blue')), 1.)
    if noise:
        if seed is not None:
            np.random.seed(seed)     # noisyWorld draws from numpy's global RNG
        w = noisifyWorld(w, **noise)
    ball, cat = w.getObject('Ball'), w.getObject('Catapult')
    placed = w.getObject('PLACED') if action is not None else None
    n = int(round(T / dt)) + 1
    B, G, P, L = np.zeros((n, 2)), np.zeros(n), np.full((n, 2), np.nan), np.zeros((n, 2))
    for i in range(n):
        B[i] = ball.getPos()
        L[i] = cat._cpBody.world_to_local(ball._cpBody.position)   # ball in the catapult's own frame
        G[i] = _ball_gap(ball, cat)
        if placed is not None:
            P[i] = placed.getPos()
        w.step(dt)
    return dict(t=np.arange(n) * dt, ball=B, gap=G, tool=P, ball_local=L)


_BASELINE = {}


def baseline(level='Original', ball_x=None, wd=None):
    """Noise-free no-tool trajectory (Original: ball settles ~20 px left against the back wall)."""
    key = json.dumps(wd, sort_keys=True) if wd is not None else (level, None if ball_x is None else float(ball_x))
    if key not in _BASELINE:
        if len(_BASELINE) > 5000:
            _BASELINE.clear()
        _BASELINE[key] = simulate(None, level=level, ball_x=ball_x, wd=wd)
    return _BASELINE[key]


# --------------------------------------------------------------------------- parser
def _runs(mask):
    """[(start, end)) index ranges where mask is True."""
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def trajectory_stats(traj, level='Original', ball_x=None, dt=DT, wd=None):
    b, on = traj['ball'], traj['gap'] < CONTACT_GAP
    base = baseline(level, ball_x, wd)
    L, Lb = traj['ball_local'], base['ball_local']
    dev = float(np.linalg.norm(b - base['ball'], axis=1).max())      # world frame, vs no-tool run
    dev_local = float(np.linalg.norm(L - Lb, axis=1).max())                       # catapult frame, vs no-tool run
    disp_local = float(np.linalg.norm(L - L[0], axis=1).max())                    # catapult frame, vs own start
    still = min(dev_local, disp_local)   # "ball did not move relative to the catapult", either reference
    hop, air, t_lift = 0.0, 0.0, np.nan
    for s, e in _runs(~on):
        if s == 0:              # never was on the platform before this run
            continue
        h = float(b[s - 1:e, 1].max() - b[s - 1, 1])   # rise above lift-off height
        if h > hop:
            hop, air, t_lift = h, (e - s) * dt, (s - 1) * dt
    moved_on = float(np.abs(np.diff(b[:, 0]))[on[:-1]].sum())   # x-travel while touching the platform
    return dict(still=still, dev=dev, dev_local=dev_local, disp_local=disp_local, hop=hop, air=air, t_lift=t_lift, moved_on=moved_on,
                ball_xf=float(b[-1, 0]), ball_yf=float(b[-1, 1]))


def parse(traj, level='Original', ball_x=None, wd=None):
    """Rules, checked in order:
       stationary : in the catapult's own frame, the ball stays within EPS_DEV of EITHER its no-tool baseline
                    OR its own start.  Catapult frame => riding a tipping arm counts as stationary;
                    either reference => absorbs the no-tool settle (Original: ~20 px; v231530: 116 px roll)
                    and also a tool pinning the ball before that settle happens.
       catapult   : ball leaves the platform, rises > HOP_MIN above lift-off, airborne >= AIR_MIN
       rolling    : ball travels > EPS_DEV in x while in contact with the platform
       other      : anything else (e.g. tool deflects a falling ball in v231806)
    """
    s = trajectory_stats(traj, level, ball_x, wd=wd)
    if s['still'] < EPS_DEV:
        lab = 'stationary'
    elif s['hop'] > HOP_MIN and s['air'] >= AIR_MIN:
        lab = 'catapult'
    elif s['moved_on'] > EPS_DEV:
        lab = 'rolling'
    else:
        lab = 'other'
    return lab, s


# --------------------------------------------------------------------------- batch collection
def grid_actions(level='Original', step=20, x_range=(40, 580), y_range=(40, 580), colors=('blue',)):
    """All valid tool-centre placements on a regular grid (same grid for every level)."""
    acts = [dict(x=x, y=y) for x in range(*x_range, step) for y in range(*y_range, step)]
    acts = [a for a in acts if is_valid(a, level=level)]
    return [dict(a, color=c) for a in acts for c in colors]


def _job(args):
    action, noise, seed, level = args
    traj = simulate(action, noise=noise, seed=seed, level=level)
    if traj is None:
        return None
    lab, s = parse(traj, level)
    return dict(level=level, **action, seed=seed, outcome=lab, **s)


def collect(actions, n_reps=1, noise=None, seed0=0, procs=None, level='Original'):
    """Simulate every action n_reps times (distinct seeds) in parallel; returns a DataFrame."""
    import multiprocessing as mp
    import pandas as pd
    baseline(level)   # compute once in the parent so forked workers inherit it
    jobs = [(a, noise, seed0 + k * len(actions) + i, level)
            for k in range(n_reps) for i, a in enumerate(actions)]
    with mp.get_context('fork').Pool(procs or max(1, mp.cpu_count() - 2)) as pool:
        rows = pool.map(_job, jobs, chunksize=8)
    return pd.DataFrame([r for r in rows if r is not None])


# --------------------------------------------------------------------------- drawing
_MPL = {'blue': '#1f3fff', 'red': '#e02020', 'green': '#20b040', 'grey': '#7f7f7f', 'black': 'k'}


def draw_scene(ax, action=None, alpha=1.0, show_tool=True, level='Original', ball_x=None, wd=None):
    from matplotlib.patches import Circle, Polygon
    for nm, o in (wd if wd is not None else _world_dict(level, ball_x))['objects'].items():
        if nm.startswith('_'):
            continue
        c = _MPL.get(o.get('color', 'black'), 'k')
        if o['type'] == 'Poly':
            ax.add_patch(Polygon(o['vertices'], fc=c, alpha=alpha))
        elif o['type'] == 'Compound':
            for p in o['polys']:
                ax.add_patch(Polygon(p, fc=c, alpha=alpha))
        elif o['type'] == 'Ball':
            ax.add_patch(Circle(o['position'], o['radius'], fc=c, alpha=alpha))
        elif o['type'] == 'Container':
            ax.add_patch(Polygon(o['points'], fc='#9be89b', ec='k', alpha=alpha))
    if action is not None and show_tool:
        for p in tool_polys(action['x'], action['y'], level=level):
            ax.add_patch(Polygon(p, fc=_MPL[action.get('color', 'blue')], ec='k', alpha=0.6 * alpha))
    ax.set_xlim(0, 600); ax.set_ylim(0, 600); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
