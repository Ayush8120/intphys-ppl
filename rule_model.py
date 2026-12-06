"""Bayesian rule lists over continuous relational features, sampled with Metropolis-Hastings.

Hypothesis  d = [rule_1, ..., rule_m] + default.   rule = [pred, ...] (a conjunction),  pred = (f, dir, t):
    dir 0: x[f] < t      dir 1: x[f] > t
An action is decided by the FIRST rule whose predicates all hold; otherwise by the default.

Prior:
    m            ~ Poisson(lam) truncated to M_MIN..M_MAX   (default M_MIN = 0; 2026-11-16 run: M_MIN = 1)
    len(rule)    ~ Poisson(eta) truncated to 1..L_MAX
    (f, dir)     ~ uniform over F features x 2 directions
    t            ~ Uniform(lo_f, hi_f)    (range of feature f under the intervention distribution)
    theta_rule   ~ Dirichlet(alpha), integrated out -> Dirichlet-categorical SEQUENCE likelihood
Thresholds: the likelihood is constant between consecutive observed values of x[f], so the conditional of t is
exact: pick an interval with prob ∝ length x likelihood, then t uniform inside it.
"""
import numpy as np
from scipy.special import gammaln, logsumexp

NO = 3


class DC:
    def __init__(self, alpha):
        self.a = np.full(NO, float(alpha)); self.A = self.a.sum()

    def logp(self, c):
        c = np.asarray(c, float)
        return gammaln(self.A) - gammaln(self.A + c.sum(-1)) + (gammaln(self.a + c) - gammaln(self.a)).sum(-1)

    def pred(self, c):
        c = np.asarray(c, float)
        return (self.a + c) / (self.A + c.sum(-1, keepdims=True))


def _log_trunc_pois(k, lam, lo, hi):
    ks = np.arange(lo, hi + 1)
    logz = logsumexp(ks * np.log(lam) - gammaln(ks + 1))
    if k < lo or k > hi:
        return -np.inf
    return k * np.log(lam) - gammaln(k + 1) - logz


class RuleListModel:
    def __init__(self, lo, hi, alpha=0.5, lam=2.0, eta=1.0, m_max=6, l_max=3, m_min=0):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.F = len(self.lo)
        self.rng_len = self.hi - self.lo
        assert np.all(self.rng_len > 0), 'every feature needs a positive prior range'
        self.dc = DC(alpha)
        self.lam, self.eta, self.m_max, self.l_max, self.m_min = lam, eta, m_max, l_max, m_min
        self.Pm = {k: _log_trunc_pois(k, lam, m_min, m_max) for k in range(m_max + 2)}
        self.Pl = {k: _log_trunc_pois(k, eta, 1, l_max) for k in range(l_max + 2)}

    # ---- prior / likelihood
    def log_prior(self, rules):
        lp = self.Pm[len(rules)]
        for r in rules:
            lp += self.Pl[len(r)] + sum(-np.log(2 * self.F) - np.log(self.rng_len[f]) for f, _, _ in r)
        return lp

    @staticmethod
    def fires(rule, X):
        m = np.ones(len(X), bool)
        for f, d, t in rule:
            m &= (X[:, f] < t) if d == 0 else (X[:, f] > t)
        return m

    def assign(self, rules, X):
        idx = np.full(len(X), len(rules))
        free = np.ones(len(X), bool)
        for i, r in enumerate(rules):
            m = self.fires(r, X) & free
            idx[m] = i; free &= ~m
        return idx

    def counts(self, rules, X, y):
        idx = self.assign(rules, X)
        C = np.zeros((len(rules) + 1, NO))
        np.add.at(C, (idx, y), 1)
        return C

    def loglik(self, rules, X, y):
        return float(self.dc.logp(self.counts(rules, X, y)).sum())

    def predict(self, rules, X, y, Xq):
        C = self.counts(rules, X, y)
        return self.dc.pred(C)[self.assign(rules, Xq)]

    # ---- MCMC
    MOVES = ['add_rule', 'rem_rule', 'add_pred', 'rem_pred', 'chg_pred', 'swap', 'gibbs_t']
    QM = np.array([0.10, 0.10, 0.15, 0.15, 0.15, 0.10, 0.25])

    def _new_pred(self, rng):
        f = int(rng.integers(self.F))
        return (f, int(rng.integers(2)), float(rng.uniform(self.lo[f], self.hi[f])))

    def _gibbs_t(self, rules, i, j, X, y, rng):
        f, d, _ = rules[i][j]
        v = np.unique(X[:, f]); v = v[(v > self.lo[f]) & (v < self.hi[f])]
        edges = np.concatenate([[self.lo[f]], v, [self.hi[f]]])
        lens = np.diff(edges)
        ok = lens > 0
        mids = (edges[:-1] + edges[1:]) / 2
        ll = np.full(len(mids), -np.inf)
        for k in np.where(ok)[0]:
            rules[i][j] = (f, d, float(mids[k]))
            ll[k] = self.loglik(rules, X, y)
        w = np.log(np.where(ok, lens, 1)) + ll
        w = np.exp(w - logsumexp(w))
        k = rng.choice(len(w), p=w)
        rules[i][j] = (f, d, float(rng.uniform(edges[k], edges[k + 1])))

    def step(self, rules, X, y, rng, ll=None):
        """One MH step. Returns (rules, loglik)."""
        if ll is None:
            ll = self.loglik(rules, X, y)
        mv = self.MOVES[rng.choice(len(self.MOVES), p=self.QM)]
        q = dict(zip(self.MOVES, self.QM))
        m = len(rules)
        new = [list(r) for r in rules]
        if mv == 'add_rule':
            if m + 1 > self.m_max:
                return rules, ll
            pos = int(rng.integers(m + 1)); new.insert(pos, [self._new_pred(rng)])
            log_h = self.Pm[m + 1] - self.Pm[m] + self.Pl[1] + np.log(q['rem_rule']) - np.log(q['add_rule'])
        elif mv == 'rem_rule':
            if m == 0:
                return rules, ll
            i = int(rng.integers(m))
            if len(new[i]) != 1:
                return rules, ll
            new.pop(i)
            log_h = self.Pm[m - 1] - self.Pm[m] - self.Pl[1] + np.log(q['add_rule']) - np.log(q['rem_rule'])
        elif mv == 'add_pred':
            if m == 0:
                return rules, ll
            i = int(rng.integers(m)); L = len(new[i])
            if L + 1 > self.l_max:
                return rules, ll
            new[i].insert(int(rng.integers(L + 1)), self._new_pred(rng))
            log_h = self.Pl[L + 1] - self.Pl[L] + np.log(q['rem_pred']) - np.log(q['add_pred'])
        elif mv == 'rem_pred':
            if m == 0:
                return rules, ll
            i = int(rng.integers(m)); L = len(new[i])
            if L == 1:
                return rules, ll
            new[i].pop(int(rng.integers(L)))
            log_h = self.Pl[L - 1] - self.Pl[L] + np.log(q['add_pred']) - np.log(q['rem_pred'])
        elif mv == 'chg_pred':
            if m == 0:
                return rules, ll
            i = int(rng.integers(m)); j = int(rng.integers(len(new[i])))
            new[i][j] = self._new_pred(rng)
            log_h = 0.0                     # proposal = prior for that predicate: prior and proposal cancel
        elif mv == 'swap':
            if m < 2:
                return rules, ll
            i, j = rng.choice(m, 2, replace=False)
            new[i], new[j] = new[j], new[i]
            log_h = 0.0
        else:  # gibbs_t: exact conditional, always accepted
            if m == 0:
                return rules, ll
            i = int(rng.integers(m)); j = int(rng.integers(len(new[i])))
            self._gibbs_t(new, i, j, X, y, rng)
            return new, self.loglik(new, X, y)
        ll_new = self.loglik(new, X, y)
        if np.log(rng.random()) < ll_new - ll + log_h:
            return new, ll_new
        return rules, ll

    def run(self, X, y, n_iter, rng, init=None, thin=10, burn=0):
        rules = [list(r) for r in (init or [])]
        ll = self.loglik(rules, X, y)
        samples = []
        for it in range(n_iter):
            rules, ll = self.step(rules, X, y, rng, ll)
            if it >= burn and (it - burn) % thin == 0:
                samples.append(([list(r) for r in rules], ll + self.log_prior(rules)))
        return rules, samples


# --------------------------------------------------------------------------- posterior summaries
def structure_key(rules):
    return tuple(tuple((f, d) for f, d, _ in r) for r in rules)


def predictive(model, samples, X, y, Xq):
    return np.mean([model.predict(r, X, y, Xq) for r, _ in samples], axis=0)
