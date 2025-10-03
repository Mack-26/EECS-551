using LinearAlgebra
using SparseArrays

"""
    A = first_diffs_2d_matrix(m, n)

Constructs the sparse finite difference operator for a 2D `m × n` grid.

# In
- `m`, `n` are positive integers

# Out
- `A` is a `2mn × mn` sparse matrix such that `A * vec(X)` computes:
    * first differences down the columns (∂/∂x, size m×n)
    * first differences across the rows (∂/∂y, size m×n)

Periodic boundary conditions are used.
"""
function first_diffs_2d_matrix(m::Int, n::Int)
    # 1D finite difference with periodic boundary conditions
    function D(k)
        rows = Int[]
        cols = Int[]
        vals = Int[]
        # main diagonal -1
        for i in 1:k
            push!(rows, i)
            push!(cols, i)
            push!(vals, -1)
        end
        # superdiagonal +1
        for i in 1:k-1
            push!(rows, i)
            push!(cols, i + 1)
            push!(vals, 1)
        end
        # wrap-around entry
        push!(rows, k)
        push!(cols, 1)
        push!(vals, 1)
        sparse(rows, cols, vals, k, k)
    end

    Dm = D(m)
    Dn = D(n)

    # Kronecker product structure
    Ax = kron(I(n), Dm)   # ∂/∂x (down columns)
    Ay = kron(Dn, I(m))   # ∂/∂y (across rows)

    vcat(Ax, Ay)
end


# # small test
# m, n = 3, 4
# A = first_diffs_2d_matrix(m, n)

# # test matrix
# X = reshape(1:m*n, m, n)

# # finite diffs directly
# Dm = first_diffs_2d_matrix(m, n)[1:m*n, 1:m*n] # extract Dm block (for check only)
# Dn = first_diffs_2d_matrix(m, n)[m*n+1:end, 1:m*n] # Dn block

# # compute manually
# dfdx = Dm * vec(X)
# dfdy = Dn * vec(X)

# # compare to explicit differences
# dfdx_ref = vec((X[[2:end; 1], :] .- X))   # periodic down columns
# dfdy_ref = vec((X[:, [2:end; 1]] .- X))   # periodic across rows

# println("dfdx matches? ", dfdx ≈ dfdx_ref)
# println("dfdy matches? ", dfdy ≈ dfdy_ref)

# # full A check
# println("A * vec(X) matches stacked diffs? ", A * vec(X) ≈ vcat(dfdx_ref, dfdy_ref))
