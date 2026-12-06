"""
Bayesian rule lists in Gen.jl: a port of rule_model.py (2026-12-06).

Model (same prior and likelihood as rule_model.RuleListModel):
    m          ~ Poisson(lam) truncated to m_min..m_max                    address :m
    len(rule i)~ Poisson(eta) truncated to 1..l_max                        address (:len, i)
    feature f  ~ uniform over F;  direction d ~ Bernoulli(0.5)             (:f, i, j), (:d, i, j)
                 (d = false: x[f] < t;  d = true: x[f] > t)
    cutoff t   ~ Uniform(lo_f, hi_f)                                       (:t, i, j)
    outcome n  ~ Polya urn of its bucket: (count so far + alpha)/(bucket size so far + 3 alpha)   (:y, n)
    The urn is the bucket frequencies theta ~ Dirichlet(alpha) integrated out, written one draw at a time;
    its joint equals the Dirichlet-categorical sequence likelihood used in Python.

Inference: the 7 Metropolis-Hastings moves of rule_model.py, written as ONE Gen proposal (which picks the move,
then its random choices) plus ONE involution (a Julia function, Gen's `mh(trace, proposal, args, involution)`).
Pairs: add_rule <-> rem_rule, add_pred <-> rem_pred; chg_pred, swap and gibbs_t are their own inverses.
A move that is impossible in the current state (e.g. add_rule at m_max) maps the state to itself (accepted, no
change), as the Python sampler returns the state unchanged. Gen computes the acceptance ratio itself from the model
scores and the forward/backward proposal scores; nothing is hand-coded.
gibbs_t proposes the exact conditional of one cutoff (interval ∝ length × likelihood, then uniform inside), so its
acceptance ratio is 1 up to rounding: a check on the port.
"""
module RuleListGen

using Gen, Random

export Prm, rule_list, proposal, involution, step!, run_chain, loglik, predictive, eig_a, rules_cm, init_trace, extend,
       trunc_poisson, MOVES, QM

const NO = 3
const Pred = Tuple{Int,Int,Float64}          # (feature 1-based, dir 0 '<' / 1 '>', cutoff)

struct Prm
    lo::Vector{Float64}; hi::Vector{Float64}
    alpha::Float64; lam::Float64; eta::Float64
    m_min::Int; m_max::Int; l_max::Int
end
Prm(lo, hi; alpha=0.5, lam=2.0, eta=1.0, m_min=0, m_max=6, l_max=3) =
    Prm(Float64.(lo), Float64.(hi), alpha, lam, eta, m_min, m_max, l_max)
nfeat(p::Prm) = length(p.lo)

# ---------------------------------------------------------------- truncated Poisson as a Gen distribution
struct TruncPoisson <: Gen.Distribution{Int} end
const trunc_poisson = TruncPoisson()
lfact(k) = sum(log, 1:k; init=0.0)
function Gen.logpdf(::TruncPoisson, k::Integer, lam::Real, lo::Integer, hi::Integer)
    (k < lo || k > hi) && return -Inf
    lz = logsumexp([kk * log(lam) - lfact(kk) for kk in lo:hi])
    return k * log(lam) - lfact(k) - lz
end
function Gen.random(::TruncPoisson, lam::Real, lo::Integer, hi::Integer)
    ks = collect(lo:hi)
    w = [exp(Gen.logpdf(trunc_poisson, k, lam, lo, hi)) for k in ks]
    return ks[categorical(w ./ sum(w))]
end
(d::TruncPoisson)(args...) = Gen.random(d, args...)
Gen.is_discrete(::TruncPoisson) = true
Gen.has_output_grad(::TruncPoisson) = false
Gen.has_argument_grads(::TruncPoisson) = (false, false, false)
Gen.logpdf_grad(::TruncPoisson, k, args...) = (nothing, nothing, nothing, nothing)

# ---------------------------------------------------------------- rule lists (plain Julia)
@inline holds(pr::Pred, x) = pr[2] == 0 ? x[pr[1]] < pr[3] : x[pr[1]] > pr[3]
@inline fires(rule, x) = all(pr -> holds(pr, x), rule)
"""Bucket of x: the first rule whose conditions all hold; m + 1 = the default."""
function bucket(rules, x)
    for (i, r) in enumerate(rules)
        fires(r, x) && return i
    end
    return length(rules) + 1
end

function counts(rules, X, y)
    C = zeros(length(rules) + 1, NO)
    for n in axes(X, 1)
        C[bucket(rules, view(X, n, :)), y[n]] += 1
    end
    return C
end

"""Log likelihood of y (Polya urn = Dirichlet-categorical sequence), plain Julia, for the gibbs_t proposal."""
function loglik(rules, X, y, alpha)
    C = zeros(length(rules) + 1, NO); ll = 0.0
    for n in axes(X, 1)
        b = bucket(rules, view(X, n, :))
        ll += log((C[b, y[n]] + alpha) / (C[b, 1] + C[b, 2] + C[b, 3] + NO * alpha))
        C[b, y[n]] += 1
    end
    return ll
end

# ---------------------------------------------------------------- the generative model
@gen function rule_list(X::Matrix{Float64}, p::Prm)
    m = ({:m} ~ trunc_poisson(p.lam, p.m_min, p.m_max))
    rules = Vector{Vector{Pred}}(undef, m)
    for i in 1:m
        L = ({(:len, i)} ~ trunc_poisson(p.eta, 1, p.l_max))
        rule = Vector{Pred}(undef, L)
        for j in 1:L
            f = ({(:f, i, j)} ~ uniform_discrete(1, nfeat(p)))
            d = ({(:d, i, j)} ~ bernoulli(0.5))
            t = ({(:t, i, j)} ~ uniform(p.lo[f], p.hi[f]))
            rule[j] = (f, Int(d), t)
        end
        rules[i] = rule
    end
    C = zeros(m + 1, NO)
    for n in 1:size(X, 1)
        b = bucket(rules, view(X, n, :))
        tot = C[b, 1] + C[b, 2] + C[b, 3]
        yn = ({(:y, n)} ~ categorical([(C[b, k] + p.alpha) / (tot + NO * p.alpha) for k in 1:NO]))
        C[b, yn] += 1
    end
    return rules
end

"""Choice map of a whole hypothesis plus the observations."""
function rules_cm(rules, y)
    cm = choicemap((:m, length(rules)))
    for (i, r) in enumerate(rules)
        cm[(:len, i)] = length(r)
        for (j, (f, d, t)) in enumerate(r)
            cm[(:f, i, j)] = f; cm[(:d, i, j)] = d == 1; cm[(:t, i, j)] = t
        end
    end
    for n in eachindex(y)
        cm[(:y, n)] = y[n]
    end
    return cm
end

init_trace(X, y, p; rules=Vector{Pred}[]) = first(generate(rule_list, (X, p), rules_cm(rules, y)))

"""Add observations (warm start): same hypothesis, longer data."""
function extend(trace, Xnew, ynew)
    p = get_args(trace)[2]; N0 = size(get_args(trace)[1], 1)
    cm = choicemap(); for n in (N0 + 1):size(Xnew, 1); cm[(:y, n)] = ynew[n]; end
    return first(update(trace, (Xnew, p), (UnknownChange(), NoChange()), cm))
end

# ---------------------------------------------------------------- MCMC: proposal + involution
const MOVES = (:add_rule, :rem_rule, :add_pred, :rem_pred, :chg_pred, :swap, :gibbs_t)
const QM = [0.10, 0.10, 0.15, 0.15, 0.15, 0.10, 0.25]     # same move probabilities as rule_model.py

"""Exact conditional of cutoff (i, j): intervals between observed values of its feature, weight length × likelihood."""
function t_conditional(rules, i, j, X, y, p)
    f, d, _ = rules[i][j]
    v = unique(sort(X[:, f])); v = v[(v .> p.lo[f]) .& (v .< p.hi[f])]
    edges = [p.lo[f]; v; p.hi[f]]; lens = diff(edges)
    lw = fill(-Inf, length(lens)); r2 = [copy(r) for r in rules]
    for k in eachindex(lens)
        lens[k] > 0 || continue
        r2[i][j] = (f, d, (edges[k] + edges[k+1]) / 2)
        lw[k] = log(lens[k]) + loglik(r2, X, y, p.alpha)
    end
    return edges, exp.(lw .- logsumexp(lw))
end

@gen function proposal(trace, y)
    rules = get_retval(trace); X, p = get_args(trace); m = length(rules); F = nfeat(p)
    mv = ({:mv} ~ categorical(QM))
    if mv == 1                                    # add_rule: position, then a 1-condition rule from the prior
        {:pos} ~ uniform_discrete(1, m + 1)
        f = ({:f} ~ uniform_discrete(1, F)); {:d} ~ bernoulli(0.5); {:t} ~ uniform(p.lo[f], p.hi[f])
    elseif mv == 2 && m >= 1                      # rem_rule (only 1-condition rules can go)
        {:i} ~ uniform_discrete(1, m)
    elseif mv == 3 && m >= 1                      # add_pred: rule, position, condition from the prior
        i = ({:i} ~ uniform_discrete(1, m)); {:pos} ~ uniform_discrete(1, length(rules[i]) + 1)
        f = ({:f} ~ uniform_discrete(1, F)); {:d} ~ bernoulli(0.5); {:t} ~ uniform(p.lo[f], p.hi[f])
    elseif mv == 4 && m >= 1                      # rem_pred
        i = ({:i} ~ uniform_discrete(1, m)); {:j} ~ uniform_discrete(1, length(rules[i]))
    elseif mv == 5 && m >= 1                      # chg_pred: replace one condition by a prior draw
        i = ({:i} ~ uniform_discrete(1, m)); {:j} ~ uniform_discrete(1, length(rules[i]))
        f = ({:f} ~ uniform_discrete(1, F)); {:d} ~ bernoulli(0.5); {:t} ~ uniform(p.lo[f], p.hi[f])
    elseif mv == 6 && m >= 2                      # swap two rules (ordered pair of distinct rules)
        {:i} ~ uniform_discrete(1, m); {:j2} ~ uniform_discrete(1, m - 1)
    elseif mv == 7 && m >= 1                      # gibbs_t: one cutoff from its exact conditional
        i = ({:i} ~ uniform_discrete(1, m)); j = ({:j} ~ uniform_discrete(1, length(rules[i])))
        edges, w = t_conditional(rules, i, j, X, y, p)
        k = ({:k} ~ categorical(w)); {:t} ~ uniform(edges[k], edges[k+1])
    end
    return nothing
end

"""Involution on (hypothesis, proposal choices). Returns (new trace, backward choices, log weight).
log weight = log p(new) - log p(old) (all values are copied, so the Jacobian is 1); Gen adds the proposal terms."""
function involution(trace, fwd, _, args)
    y = args[1]; X, p = get_args(trace)
    rules = [copy(r) for r in get_retval(trace)]; m = length(rules)
    mv = fwd[:mv]; bwd = choicemap((:mv, mv))
    same = (trace, fwd, 0.0)                      # impossible move: identity
    if mv == 1
        m + 1 > p.m_max && return same
        pos = fwd[:pos]; insert!(rules, pos, [(fwd[:f], Int(fwd[:d]), fwd[:t])])
        bwd[:mv] = 2; bwd[:i] = pos
    elseif mv == 2
        (m == 0 || length(rules[fwd[:i]]) != 1) && return same
        i = fwd[:i]; (f, d, t) = rules[i][1]; deleteat!(rules, i)
        bwd[:mv] = 1; bwd[:pos] = i; bwd[:f] = f; bwd[:d] = d == 1; bwd[:t] = t
    elseif mv == 3
        m == 0 && return same
        i = fwd[:i]; L = length(rules[i]); L + 1 > p.l_max && return same
        insert!(rules[i], fwd[:pos], (fwd[:f], Int(fwd[:d]), fwd[:t]))
        bwd[:mv] = 4; bwd[:i] = i; bwd[:j] = fwd[:pos]
    elseif mv == 4
        m == 0 && return same
        i = fwd[:i]; j = fwd[:j]; length(rules[i]) == 1 && return same
        (f, d, t) = rules[i][j]; deleteat!(rules[i], j)
        bwd[:mv] = 3; bwd[:i] = i; bwd[:pos] = j; bwd[:f] = f; bwd[:d] = d == 1; bwd[:t] = t
    elseif mv == 5
        m == 0 && return same
        i = fwd[:i]; j = fwd[:j]; (f, d, t) = rules[i][j]
        rules[i][j] = (fwd[:f], Int(fwd[:d]), fwd[:t])
        bwd[:i] = i; bwd[:j] = j; bwd[:f] = f; bwd[:d] = d == 1; bwd[:t] = t
    elseif mv == 6
        m < 2 && return same
        i = fwd[:i]; j2 = fwd[:j2]; j = j2 >= i ? j2 + 1 : j2
        rules[i], rules[j] = rules[j], rules[i]
        bwd[:i] = i; bwd[:j2] = j2
    else
        m == 0 && return same
        i = fwd[:i]; j = fwd[:j]; (f, d, t_old) = rules[i][j]
        edges, _ = t_conditional(rules, i, j, X, y, p)     # does not depend on the current cutoff
        rules[i][j] = (f, d, fwd[:t])
        bwd[:i] = i; bwd[:j] = j; bwd[:k] = searchsortedlast(edges, t_old); bwd[:t] = t_old
    end
    new_trace, _ = generate(rule_list, (X, p), rules_cm(rules, y))
    return new_trace, bwd, get_score(new_trace) - get_score(trace)
end

step!(trace, y; check=false) = mh(trace, proposal, (y,), involution; check=check)

"""n_iter MH steps; keeps a copy of the hypothesis at iterations 0, thin, 2 thin, ... (as rule_model.run)."""
function run_chain(trace, y, n_iter; thin=10, keep=false)
    S = Vector{Vector{Pred}}[]
    for it in 0:(n_iter - 1)
        trace, _ = step!(trace, y)
        keep && it % thin == 0 && push!(S, [copy(r) for r in get_retval(trace)])
    end
    return trace, S
end

"""EIG-A of each candidate (rows of Xc) under the equally weighted samples S (as run_rules_eig.eig, mode 'A'):
H(mean_h p_h(a)) - mean_h H(p_h(a)), with p_h(a) = (count + alpha)/(size + 3 alpha) of the bucket h puts a in."""
function eig_a(S, X, y, Xc, alpha)
    n = size(Xc, 1); mix = zeros(n, NO); within = zeros(n)
    ent(v) = -sum(q * log(max(q, 1e-300)) for q in v)
    for rules in S
        C = counts(rules, X, y); Pr = (C .+ alpha) ./ (sum(C, dims=2) .+ NO * alpha)
        Hb = [ent(view(Pr, b, :)) for b in axes(Pr, 1)]
        for c in 1:n
            b = bucket(rules, view(Xc, c, :)); mix[c, :] .+= view(Pr, b, :); within[c] += Hb[b]
        end
    end
    mix ./= length(S); within ./= length(S)
    return [ent(view(mix, c, :)) for c in 1:n] .- within
end

"""Posterior predictive at Xq: mean over samples of the bucket's (count + alpha)/(size + 3 alpha)."""
function predictive(S, X, y, Xq, alpha)
    P = zeros(size(Xq, 1), NO)
    for rules in S
        C = counts(rules, X, y)
        Pr = (C .+ alpha) ./ (sum(C, dims=2) .+ NO * alpha)
        for q in axes(Xq, 1)
            P[q, :] .+= Pr[bucket(rules, view(Xq, q, :)), :]
        end
    end
    return P ./ length(S)
end

end # module
