# Tests for the Gen port (2026-12-06).  Run from gen/:  julia --project=. test_gen.jl
#  T1  Gen trace score == Python log_prior + loglik on 500 random hypotheses (gen/data/test_hyps.json)
#  T2  Gen's own round-trip check of the involution (mh(...; check=true)) on 5000 steps with data
#  T3  gibbs_t log acceptance ratio == 0 (it proposes the exact conditional)
#  T4  with no data the chain must recover the prior: m, rule lengths, features, directions, cutoffs
using Gen, NPZ, JSON, Random, Printf, Statistics
include("RuleListGen.jl"); using .RuleListGen

C = npzread("data/common.npz"); S0 = npzread("data/seed0.npz")
p = Prm(C["lo"], C["hi"]); X = S0["X"]; y = S0["y"] .+ 1          # labels 1..3 in Julia
F = length(p.lo)

# ---------------- T1
cases = JSON.parsefile("data/test_hyps.json"); maxerr = 0.0
for c in cases
    rules = [[(Int(q[1]), Int(q[2]), Float64(q[3])) for q in r] for r in c["rules"]]
    N = c["N"]
    tr = init_trace(X[1:N, :], y[1:N], p; rules=rules)
    global maxerr = max(maxerr, abs(get_score(tr) - (c["log_prior"] + c["loglik"])))
end
@printf("T1 score match: %d cases, max |Gen - Python| = %.2e  %s\n", length(cases), maxerr, maxerr < 1e-8 ? "PASS" : "FAIL")

# ---------------- T2
Random.seed!(1)
tr = init_trace(X, y, p); nacc = zeros(Int, 7); nmv = zeros(Int, 7)
t0 = time()
for it in 1:5000
    global tr
    tr, a = step!(tr, y; check=true)
end
@printf("T2 involution round trip: 5000 checked steps without error  PASS  (%.1f ms/step with checks)\n", (time() - t0) / 5)

# ---------------- T3
function log_ratio(tr, y, mvc)
    fwd_tr, _ = generate(proposal, (tr, y), choicemap((:mv, mvc)))
    new_tr, bwd, w = involution(tr, get_choices(fwd_tr), nothing, (y,))
    bs, _ = assess(proposal, (new_tr, y), bwd)
    return w + bs - get_score(fwd_tr), new_tr
end
Random.seed!(2); worst = 0.0; tr = init_trace(X, y, p)
for it in 1:3000                                  # mix the state with ordinary steps, test gibbs_t on the way
    global tr, worst
    tr, _ = step!(tr, y)
    if length(get_retval(tr)) > 0 && it % 3 == 0
        r, _ = log_ratio(tr, y, 7); worst = max(worst, abs(r))
    end
end
@printf("T3 gibbs_t log acceptance ratio: max |r| = %.2e  %s\n", worst, worst < 1e-8 ? "PASS" : "FAIL")

# ---------------- T4  prior recovery (no observations)
X0 = zeros(0, F); y0 = Int[]
Random.seed!(3); M = Int[]; L = Int[]; fs = Int[]; ds = Int[]; u = Float64[]
for ch in 1:4
    local trc = init_trace(X0, y0, p)
    for it in 1:150_000
        trc, _ = step!(trc, y0)
        if it > 1000 && it % 10 == 0
            r = get_retval(trc); push!(M, length(r))
            for rule in r
                push!(L, length(rule))
                for (f, d, t) in rule
                    push!(fs, f); push!(ds, d); push!(u, (t - p.lo[f]) / (p.hi[f] - p.lo[f]))
                end
            end
        end
    end
end
pm = [exp(Gen.logpdf(trunc_poisson, k, p.lam, p.m_min, p.m_max)) for k in 0:p.m_max]
pl = [exp(Gen.logpdf(trunc_poisson, k, p.eta, 1, p.l_max)) for k in 1:p.l_max]
em = [mean(M .== k) for k in 0:p.m_max]; el = [mean(L .== k) for k in 1:p.l_max]
println("T4 prior recovery (", length(M), " kept states):")
println("   m      : target ", round.(pm, digits=3), "\n            chain  ", round.(em, digits=3))
println("   length : target ", round.(pl, digits=3), "\n            chain  ", round.(el, digits=3))
@printf("   features: share range %.3f..%.3f (target %.3f) | dir '>' share %.3f (0.5) | cutoff position mean %.3f (0.5), sd %.3f (%.3f)\n",
        minimum([mean(fs .== f) for f in 1:F]), maximum([mean(fs .== f) for f in 1:F]), 1 / F, mean(ds), mean(u), std(u), sqrt(1 / 12))
@printf("   max |chain - target|: m %.3f, length %.3f\n", maximum(abs.(em .- pm)), maximum(abs.(el .- pl)))

# ---------------- speed
Random.seed!(4); tr = init_trace(X, y, p); t0 = time()
for it in 1:20000; global tr; tr, _ = step!(tr, y); end
@printf("speed: %.3f ms/step on 101 observations (no checks)\n", (time() - t0) / 20)
