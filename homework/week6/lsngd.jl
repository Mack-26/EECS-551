using LinearAlgebra

"""
    x = lsngd(A, y ; x0 = zeros(size(A,2)), nIters = 200, mu = 0)

Perform Nesterov's fast gradient method (accelerated gradient descent)
to solve the LS problem
``\\hat{x} = \\argmin_x 1⁄2 ‖ A x - y ‖₂²``

# In:
- `A`      `M × N` matrix
- `y`      vector of length `M`

# Option:
- `x0`      initial starting vector (of length `N`); default 0 vector.
- `nIters`  number of iterations to perform; default 200.
- `mu`      step size, must satisfy ``0 < μ ≤ 1 / σ₁(A)²`` to ensure convergence,
            where ``σ₁(A)`` is the spectral norm of `A`.
            If `mu=0` (default), it is set to `1 / opnorm(A)^2`.

# Out:
- `x`       vector of length `N` containing the final approximate solution
"""
function lsngd(A::AbstractMatrix{<:Number}, y::AbstractVector{<:Number} ;
               x0::AbstractVector{<:Number} = zeros(eltype(y), size(A,2)),
               nIters::Int = 200, mu::Real = 0)

    # If mu is not provided, use the theoretical upper bound for convergence.
    if mu == 0
        mu = 1 / opnorm(A)^2
    end

    # Initialization
    x = copy(x0)
    z = copy(x0)
    t = 1.0

    for _ in 1:nIters
        grad_fx = A' * (A * x - y)
        z_new = x - mu * grad_fx

        t_new = (1 + sqrt(1 + 4 * t^2)) / 2

        x_new = z_new + ((t - 1) / t_new) * (z_new - z)

        x = x_new
        z = z_new
        t = t_new
    end

    return x
end