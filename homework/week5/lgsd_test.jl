using Random
using LinearAlgebra
using Plots

# --- helper to capture the GD trajectory without changing your lsgd() ---
function lsgd_trace(A, b; alpha, x0=zeros(size(A,2)), nIters::Int=200)
    m, n = size(A)
    x = copy(x0)
    xs = Vector{Vector{eltype(x0)}}(undef, nIters + 1)
    xs[1] = copy(x)
    for k in 1:nIters
        r = A * x - b
        g = A' * r
        x -= alpha * g
        xs[k+1] = copy(x)
    end
    return xs
end

# problem size
m, n = 100, 50

# α = 1 / σ1(A)^2 (via SVD, as the prompt requires)
function alpha_from_svd(A)
    s = svd(A; full=false)
    return 1 / (s.S[1]^2)
end

# one plot with all four σ
plt = plot(title="log10(||x_k - x̂||) vs k for different σ",
           xlabel="k (iteration)", ylabel="log10(norm)")

for σ in (0.1, 0.5, 1.0, 2.0)
    # regenerate same A, xtrue, noise each time; only b changes with σ
    Random.seed!(0)
    A      = randn(m, n)
    xtrue  = rand(n)
    noise  = randn(m)
    b      = A * xtrue + σ * noise

    # target is the LS minimizer x̂ (depends on b, so changes with σ)
    x̂ = A \ b

    # step size from largest singular value
    α = alpha_from_svd(A)

    # run GD and record iterates
    xs = lsgd_trace(A, b; alpha=α, x0=zeros(n), nIters=200)

    # distances to x̂
    dists = [norm(x - x̂) for x in xs]

    # plot log10(||x_k - x̂||)
    plot!(0:length(dists)-1, log10.(dists), label="σ = $(σ)")
end

display(plt)
