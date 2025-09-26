"""
A = first_diffs_2d_matrix(m, n)

Return a sparse (2mn)×(mn) matrix A such that
A * vec(X) = vcat(vec(X * Dn), vec(Dm * X)),
i.e., forward periodic differences along x (columns) and y (rows).
"""
function first_diffs_2d_matrix(m::Int, n::Int)
    using LinearAlgebra: I
    using SparseArrays

    # 1D periodic forward-difference matrices
    # D_n: n×n with -1 on diag, +1 on superdiag, wrap (n,1)=1
    Dn = spdiagm(0 => -ones(n), 1 => ones(n-1))
    Dn = Dn + sparse(n,1,1.0,n,n)  # wrap

    Dm = spdiagm(0 => -ones(m), 1 => ones(m-1))
    Dm = Dm + sparse(m,1,1.0,m,m)  # wrap

    # Build A using Kronecker products
    Ax = kron(Dn', I(m))   # (mn)×(mn)
    Ay = kron(I(n), Dm)    # (mn)×(mn)

    # Stack x- then y-differences
    return vcat(Ax, Ay)    # (2mn)×(mn) sparse
end
