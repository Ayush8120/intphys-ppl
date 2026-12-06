# Rerun of the random-intervention rule-list experiment with Gen inference (2026-12-06).
# Same data (the demo + 100 interventions Python saw, per seed), same schedule as run_rules.py:
#   4 chains, warm-started; 600 MH steps per chain after each new observation; at checkpoints 1500 steps per chain
#   kept every 10th (600 samples) -> held-out (300) and Original-grid P(true); after 100: zero-shot transfer to the
#   10 variants and one-observation updates on the SAME variant cases Python used (3 per variant).
# Usage (from gen/):  julia --project=. run_gen.jl <seed> [rep]  -> results/gen_seed<seed>.json (rep r: gen_seed<seed>_rep<r>.json)
using Gen, NPZ, JSON, Random, Statistics
include("RuleListGen.jl"); using .RuleListGen

const N_CHAINS, ITER_PER_STEP, ITER_EVAL = 4, 600, 1500
seed = parse(Int, ARGS[1]); rep = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 0   # rep > 0: rerun with other MCMC randomness
Random.seed!(1000 + seed + 100_000 * rep)
C = npzread("data/common.npz"); D = npzread("data/seed$seed.npz"); V = npzread("data/variants.npz")
levels = readlines("data/levels.txt")
p = Prm(C["lo"], C["hi"]); F = length(p.lo)
X, y = D["X"], D["y"] .+ 1
HX, Hy, GX, Gy = C["HX"], C["Hy"] .+ 1, C["GX"], C["Gy"] .+ 1
CPS = Set(C["checkpoints"])
ptrue(P, yy) = mean(P[n, yy[n]] for n in eachindex(yy))

traces = [init_trace(X[1:1, :], y[1:1], p) for _ in 1:N_CHAINS]
function advance!(traces, yy, n; keep=false)
    S = Vector{Vector{Tuple{Int,Int,Float64}}}[]
    for c in eachindex(traces)
        traces[c], Sc = run_chain(traces[c], yy, n; keep=keep)
        append!(S, Sc)
    end
    return S
end
hist = []; S = nothing
function checkpoint(step)
    Xa, ya = X[1:step+1, :], y[1:step+1]
    S = advance!(traces, ya, ITER_EVAL; keep=true)
    use = zeros(F); for r in S, f in unique([q[1] for rule in r for q in rule]); use[f] += 1; end
    push!(hist, Dict("step" => step,
        "heldout" => ptrue(predictive(S, Xa, ya, HX, p.alpha), Hy),
        "original_grid" => ptrue(predictive(S, Xa, ya, GX, p.alpha), Gy),
        "n_rules" => mean(length.(S)), "usage" => use ./ length(S)))
    return S
end

t0 = time()
S = checkpoint(0)
for t in 1:(size(X, 1) - 1)
    global S
    for c in eachindex(traces); traces[c] = extend(traces[c], X[1:t+1, :], y[1:t+1]); end
    if t in CPS
        S = checkpoint(t)
    else
        advance!(traces, y[1:t+1], ITER_PER_STEP)
    end
end
final = copy(traces)
trans = []
for lv in levels
    VX, Vy = V["VX_$lv"], V["Vy_$lv"] .+ 1
    zs = ptrue(predictive(S, X, y, VX, p.alpha), Vy)
    ones = Float64[]
    for k in D["one_obs_k_$lv"] .+ 1
        X1, y1 = vcat(X, VX[k:k, :]), vcat(y, Vy[k])
        tr1 = [extend(tr, X1, y1) for tr in final]
        S1 = advance!(tr1, y1, ITER_EVAL; keep=true)
        push!(ones, ptrue(predictive(S1, X1, y1, VX, p.alpha), Vy))
    end
    push!(trans, Dict("level" => lv, "n" => length(Vy), "zero_shot" => zs, "one_obs" => mean(ones)))
end
mkpath("results")
open(rep == 0 ? "results/gen_seed$seed.json" : "results/gen_seed$(seed)_rep$rep.json", "w") do io
    JSON.print(io, Dict("seed" => seed, "hist" => hist, "transfer" => trans, "seconds" => time() - t0,
                        "final_rules" => [[[collect(q) for q in rule] for rule in r] for r in S[1:10:end]]))
end
println("seed $seed: $(round(time() - t0, digits=1)) s, held-out at 100 $(round(hist[end]["heldout"], digits=3))")
