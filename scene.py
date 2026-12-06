"""Scenes = edited Catapult world dicts. Interventions, validity, landmarks and relational features.

Semantics and ranges: see the feature definitions below.
"""
import copy

import numpy as np

import vt_catapult as vc
from pyGameWorld import loadFromDict

DEMO_ACTION = dict(x=400.0, y=420.0)
TOOL_Y_MIN = 37.0          # tool half-height 36 + 1 px


# --------------------------------------------------------------------------- landmarks
def landmarks(wd):
    """Reference points of a scene (world dict), before simulation."""
    o = wd['objects']
    sv, cv = np.array(o['Strut']['vertices'], float), np.array(o['Cradle']['vertices'], float)
    polys = [np.array(p, float) for p in o['Catapult']['polys']]
    allv = np.concatenate(polys)
    arm = polys[-1]
    gp = np.array(o['Goal']['points'], float)
    gtop = gp[:, 1].max()
    return dict(pivot_x=sv[:, 0].mean(), strut_top=sv[:, 1].max(),
                cradle_x=cv[:, 0].mean(), cradle_top=cv[:, 1].max(),
                arm_left=allv[:, 0].min(), back_inner=polys[0][:, 0].max(),
                free_end=arm[:, 0].max(), arm_top=arm[:, 1].max(), cat_bottom=allv[:, 1].min(),
                ball_x=float(o['Ball']['position'][0]), ball_y=float(o['Ball']['position'][1]),
                ball_r=float(o['Ball']['radius']),
                goal_x=gp[np.isclose(gp[:, 1], gtop), 0].min(), goal_top=gtop)


# --------------------------------------------------------------------------- interventions
def _set_top(verts, top):
    v = np.array(verts, float)
    v[np.isclose(v[:, 1], v[:, 1].max()), 1] = top
    return v.tolist()


def _shift_x(verts, dx):
    v = np.array(verts, float); v[:, 0] += dx
    return v.tolist()


def _rest_catapult(wd):
    """Lift/lower catapult + ball so the arm's underside rests on the taller support."""
    L = landmarks(wd)
    dy = max(L['strut_top'], L['cradle_top']) - L['cat_bottom']
    if abs(dy) > 1e-9:
        o = wd['objects']
        o['Catapult']['polys'] = [(np.array(p, float) + [0, dy]).tolist() for p in o['Catapult']['polys']]
        o['Ball']['position'] = [o['Ball']['position'][0], o['Ball']['position'][1] + dy]


def apply(wd, prop, value):
    """Return a copy of world dict `wd` with one property set to `value`."""
    wd = copy.deepcopy(wd)
    o, L = wd['objects'], landmarks(wd)
    if prop == 'ball_x':
        o['Ball']['position'] = [float(value), o['Ball']['position'][1]]
    elif prop == 'strut_x':
        o['Strut']['vertices'] = _shift_x(o['Strut']['vertices'], value - L['pivot_x'])
    elif prop == 'cradle_x':
        o['Cradle']['vertices'] = _shift_x(o['Cradle']['vertices'], value - L['cradle_x'])
    elif prop == 'strut_h':
        o['Strut']['vertices'] = _set_top(o['Strut']['vertices'], value); _rest_catapult(wd)
    elif prop == 'cradle_h':
        o['Cradle']['vertices'] = _set_top(o['Cradle']['vertices'], value); _rest_catapult(wd)
    elif prop == 'arm_len':
        arm = np.array(o['Catapult']['polys'][-1], float)
        arm[np.isclose(arm[:, 0], arm[:, 0].max()), 0] = value
        o['Catapult']['polys'][-1] = arm.tolist()
    elif prop == 'goal_x':
        o['Goal']['points'] = _shift_x(o['Goal']['points'], value - L['goal_x'])
    elif prop == 'goal_h':
        o['Goal']['points'] = _set_top(o['Goal']['points'], value)
    else:
        raise KeyError(prop)
    return wd


def prop_range(prop, wd):
    L = landmarks(wd)
    return {'ball_x': (L['back_inner'] + L['ball_r'], L['free_end'] - L['ball_r']),
            'strut_x': (192.0, 414.0), 'cradle_x': (150.0, 274.0),
            'strut_h': (40.0, 300.0), 'cradle_h': (40.0, 300.0),
            'arm_len': (330.0, 560.0), 'goal_x': (430.0, 520.0), 'goal_h': (30.0, 260.0)}[prop]


SCENE_PROPS = ['ball_x', 'strut_x', 'strut_h', 'cradle_x', 'cradle_h', 'arm_len', 'goal_x', 'goal_h']
PROPS = ['tool'] + SCENE_PROPS


def scene_valid(wd, tol=1.0):
    """False if a moving object overlaps any other object by more than `tol` px at t = 0.
    (Static-static overlaps, e.g. wall corners, exist in every original level and never interact.)"""
    w = loadFromDict(copy.deepcopy(dict(wd, gcond=None)))
    shapes = [(nm, s, ob.isStatic()) for nm, ob in w.objects.items() for s in ob._exposeShapes()]
    for i in range(len(shapes)):
        for j in range(i + 1, len(shapes)):
            (n1, s1, st1), (n2, s2, st2) = shapes[i], shapes[j]
            if n1 == n2 or (st1 and st2):
                continue
            pts = s1.shapes_collide(s2).points
            if any(p.distance < -tol for p in pts):
                return False
    return True


def demo_world():
    return vc._world_dict('Original')


def sample_intervention(rng, base_wd, base_action=DEMO_ACTION, prop=None):
    """One property changed from the base scene. Returns (prop, value, wd, action); may be invalid."""
    prop = prop or PROPS[rng.integers(len(PROPS))]
    if prop == 'tool':
        a = dict(x=float(rng.uniform(40, 580)), y=float(rng.uniform(TOOL_Y_MIN, 580)))
        return prop, (a['x'], a['y']), copy.deepcopy(base_wd), a
    lo, hi = prop_range(prop, base_wd)
    v = float(rng.uniform(lo, hi))
    return prop, v, apply(base_wd, prop, v), dict(base_action)


# --------------------------------------------------------------------------- features
# (name, kind, fn(L, tool)) ; kind: 'dx' (left/right), 'dy' (below/above), 'len' (scalar length/height)
FEATURES = [
    ('tool.x - pivot.x', 'dx', lambda L, t: t[0] - L['pivot_x']),
    ('tool.y - strut.top', 'dy', lambda L, t: t[1] - L['strut_top']),
    ('tool.x - free_end.x', 'dx', lambda L, t: t[0] - L['free_end']),
    ('tool.y - arm.top', 'dy', lambda L, t: t[1] - L['arm_top']),
    ('tool.x - arm.left', 'dx', lambda L, t: t[0] - L['arm_left']),
    ('tool.x - cradle.x', 'dx', lambda L, t: t[0] - L['cradle_x']),
    ('tool.x - ball.x', 'dx', lambda L, t: t[0] - L['ball_x']),
    ('tool.y - ball.y', 'dy', lambda L, t: t[1] - L['ball_y']),
    ('tool.x - goal.x', 'dx', lambda L, t: t[0] - L['goal_x']),
    ('tool.y - goal.top', 'dy', lambda L, t: t[1] - L['goal_top']),
    ('ball.x - arm.left', 'dx', lambda L, t: L['ball_x'] - L['arm_left']),
    ('ball.x - pivot.x', 'dx', lambda L, t: L['ball_x'] - L['pivot_x']),
    ('ball.x - free_end.x', 'dx', lambda L, t: L['ball_x'] - L['free_end']),
    ('strut.top', 'len', lambda L, t: L['strut_top']),
    ('cradle.top', 'len', lambda L, t: L['cradle_top']),
    ('strut.top - cradle.top', 'dy', lambda L, t: L['strut_top'] - L['cradle_top']),
    ('arm length', 'len', lambda L, t: L['free_end'] - L['arm_left']),
    ('pivot.x - arm.left', 'dx', lambda L, t: L['pivot_x'] - L['arm_left']),
    ('free_end.x - pivot.x', 'dx', lambda L, t: L['free_end'] - L['pivot_x']),
    ('goal.x - free_end.x', 'dx', lambda L, t: L['goal_x'] - L['free_end']),
    ('goal.top - arm.top', 'dy', lambda L, t: L['goal_top'] - L['arm_top']),
]
FEATURE_NAMES = [f[0] for f in FEATURES]
F = len(FEATURES)


def features(wd, action):
    L = landmarks(wd)
    t = (action['x'], action['y'])
    return np.array([fn(L, t) for _, _, fn in FEATURES], float)


def describe(f, direction, t):
    """Text for predicate  feature_f  <direction>  t, e.g. 'tool is more than 40 px left of pivot'."""
    name, kind, _ = FEATURES[f]
    if kind == 'len':
        return f"{name} {'<' if direction == 0 else '>'} {t:.0f} px"
    a, b = [s.strip() for s in name.split(' - ')]
    a, b = a.split('.')[0] if '.' in a else a, b.rsplit('.', 1)[0] if '.' in b else b
    neg, pos = ('left of', 'right of') if kind == 'dx' else ('below', 'above')
    if direction == 0:     # feature < t
        return (f"{a} more than {-t:.0f} px {neg} {b}" if t <= 0
                else f"{a} less than {t:.0f} px {pos} {b} (or {neg} it)")
    return (f"{a} more than {t:.0f} px {pos} {b}" if t >= 0
            else f"{a} less than {-t:.0f} px {neg} {b} (or {pos} it)")
