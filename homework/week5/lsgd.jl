using LinearAlgebra

"""
    x = lsgd(A, b ; alpha=0, x0=zeros(size(A,2)), nIters::Int=200)
Perform gradient descent to solve the least-squares problem: ``\\argmin_x 0.5 ‖ A x - b ‖ ``
# In:
- `A` `m × n` matrix
- `b` vector of length `m`
# Option:
- `alpha` step size to use, and must satisfy ``0 < α < 2 / σ1(A)^2``
to guarantee convergence,
where ``σ1(A)`` is the first (largest) singular value. Ch.6 explains a default value for `alpha`
- `x0` is the initial starting vector (of length `n`) to use.
   Its default value is all zeros for simplicity.
- `nIters` is the number of iterations to perform (default 200)
Out:
- `x` vector of length `n` containing the approximate LS solution
"""
function lsgd(A::AbstractMatrix, b::AbstractVector;
    alpha::Union{Nothing,Real}=nothing,
    x0::AbstractVector=zeros(eltype(A), size(A,2)),
    nIters::Int=200,
    tol::Real=0)

    m, n = size(A)
    length(b) == m || throw(DimensionMismatch("A is $m×$n but b has length $(length(b))"))
    length(x0) == n || throw(DimensionMismatch("x0 must have length $n (got $(length(x0)))"))

    L = opnorm(A)^2
    α = alpha === nothing ? inv(L) : float(alpha)
    (α > 0 && α < 2/L) || throw(ArgumentError("alpha must satisfy 0 < alpha < 2/σ₁(A)^2 (≈ $(2/L))"))
    At = adjoint(A)
    x  = copy(x0)
    r  = similar(b)              # residual: r = A*x - b
    g  = similar(x)              # gradient: g = A' * r

    oneα = -α

    for k in 1:nIters
    # r = A*x - b
    mul!(r, A, x)                   # r := A*x
    axpy!(-one(eltype(r)), b, r)    # r := r - b

    # g = A' * r
    mul!(g, At, r)

    if tol > 0
    # Early stop on gradient norm
    if norm(g) <= tol
        return x
    end
    end

    # x -= α * g
    axpy!(oneα, g, x)               # x := x + (-α) * g
    end

    return x
    end