# EIG-chosen interventions with Gen inference (2026-12-06). Port of run_rules_eig.py, modes A and MIX.
# Pools: the exact pools the Python runs saw, simulated in advance (gen/export_pools.py), so no Python at run time.
# Schedule as run_rules_eig.py: 4 chains warm-started; after each observation 600 MH steps per chain, every 10th kept
# (240 samples) and used to score the next pool; at checkpoints 1500 steps per chain (600 samples) + evaluation.
#   A   : run the highest-EIG-A candidate; if its simulation is invalid or 'other', the next highest
#   MIX : per step, the Python run's coin (p = 0.5): EIG-A as above, or random = the first valid candidate in pool order
# Ties in EIG are broken by pool order (Julia's sortperm is stable; numpy's argsort(-e) is not, so tied picks may differ).
# Usage (from gen/):  julia --project=. run_gen_eig.jl <seed> <A|MIX> [rep]  -> results/gen_eig_<mode>_seed<seed>[_rep<r>].json
using Gen, NPZ, JSON, Random, Statistics
include("RuleListGen.jl"); using .RuleListGen

const N_CHAINS, ITER_PER_STEP, ITER_EVAL, N_INT = 4, 600, 1500, 100
seed = parse(Int, ARGS[1]); mode = ARGS[2]; @assert mode in ("A", "MIX")
rep = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 0      # rep > 0: rerun with other MCMC randomness
Random.seed!(1000 + seed + 100_000 * rep)
C = npzread("data/common.npz"); P = npzread("data/pool_seed$seed.npz"); V = npzread("data/variants.npz")
levels = readlines("data/levels.txt"); props = readlines("data/props_seed$seed.txt")
p = Prm(C["lo"], C["hi"]); F = length(p.lo)
HX, Hy, GX, Gy = C["HX"], C["Hy"] .+ 1, C["GX"], C["Gy"] .+ 1
CPS = Set(C["checkpoints"]); OUT = ["stationary", "catapult", "rolling"]
ptrue(Pr, yy) = mean(Pr[n, yy[n]] for n in eachindex(yy))

X = reshape(P["demo_X"], 1, :); y = [Int(P["demo_y"]) + 1]
traces = [init_trace(X, y, p) for _ in 1:N_CHAINS]
function advance!(traces, yy, n; keep=false)
    S = Vector{Vector{Tuple{Int,Int,Float64}}}[]
    for c in eachindex(traces)
        traces[c], Sc = run_chain(traces[c], yy, n; keep=keep); append!(S, Sc)
    end
    return S
end
hist = []
function checkpoint(step)
    S = advance!(traces, y, ITER_EVAL; keep=true)
    use = zeros(F); for r in S, f in unique([q[1] for rule in r for q in rule]); use[f] += 1; end
    push!(hist, Dict("step" => step, "heldout" => ptrue(predictive(S, X, y, HX, p.alpha), Hy),
                     "original_grid" => ptrue(predictive(S, X, y, GX, p.alpha), Gy),
                     "n_rules" => mean(length.(S)), "usage" => use ./ length(S)))
    return S
end

t0 = time(); S = checkpoint(0); log = []; n_fallback = 0
for t in 1:N_INT
    global X, y, S, n_fallback
    m = findall(P["step"] .== t); Xc = P["X"][m, :]; Yc = P["y"][m]
    e = eig_a(S, X, y, Xc, p.alpha)
    how = mode == "A" ? "EIG-A" : (P["coin"][t] < 0.5 ? "EIG-A" : "random")
    order = how == "EIG-A" ? sortperm(e; rev=true) : collect(eachindex(e))
    rank = 0; i = 0
    for (r, k) in enumerate(order)
        rank, i = r - 1, k
        Yc[k] >= 0 && break
        how != "random" && (n_fallback += 1)
    end
    X = vcat(X, Xc[i:i, :]); y = vcat(y, Yc[i] + 1)
    push!(log, Dict("step" => t, "how" => how, "prop" => props[P["prop"][m[i]] + 1], "outcome" => OUT[Yc[i] + 1],
                    "eig" => e[i], "rank" => rank, "pool" => length(m), "eig_pool_mean" => mean(e), "eig_pool_max" => maximum(e)))
    for c in eachindex(traces); traces[c] = extend(traces[c], X, y); end
    S = t in CPS ? checkpoint(t) : advance!(traces, y, ITER_PER_STEP; keep=true)
end
final = copy(traces); trans = []
for lv in levels
    VX, Vy = V["VX_$lv"], V["Vy_$lv"] .+ 1
    zs = ptrue(predictive(S, X, y, VX, p.alpha), Vy); ones = Float64[]
    for k in P["one_obs_k_$lv"] .+ 1
        X1, y1 = vcat(X, VX[k:k, :]), vcat(y, Vy[k])
        S1 = advance!([extend(tr, X1, y1) for tr in final], y1, ITER_EVAL; keep=true)
        push!(ones, ptrue(predictive(S1, X1, y1, VX, p.alpha), Vy))
    end
    push!(trans, Dict("level" => lv, "n" => length(Vy), "zero_shot" => zs, "one_obs" => mean(ones)))
end
mkpath("results")
open(rep == 0 ? "results/gen_eig_$(mode)_seed$seed.json" : "results/gen_eig_$(mode)_seed$(seed)_rep$rep.json", "w") do io
    JSON.print(io, Dict("seed" => seed, "mode" => mode, "hist" => hist, "transfer" => trans, "log" => log,
                        "n_fallback" => n_fallback, "seconds" => time() - t0))
end
println("seed $seed $mode: $(round(time() - t0, digits=1)) s, fallbacks $n_fallback, held-out at 100 $(round(hist[end]["heldout"], digits=3))")
