using LinearAlgebra: I
using SparseArrays

"""
A = first_diffs_2d_matrix(m, n)

Return a sparse (2mn)×(mn) matrix A such that
A * vec(X) = vcat(vec(X * Dn), vec(Dm * X)),
i.e., forward differences along x (columns) and y (rows).
"""
function first_diffs_2d_matrix(m::Int, n::Int)
    # Forward difference matrices (non-periodic)
    Dm = spdiagm(0 => -ones(m), 1 => ones(m-1))  # m×m
    Dn = spdiagm(0 => -ones(n), 1 => ones(n-1))  # n×n
    
    # Swapped order
    Ax = kron(I(n), Dm)    # (mn)×(mn) 
    Ay = kron(Dn', I(m))   # (mn)×(mn)
    
    return vcat(Ax, Ay)    # (2mn)×(mn)
end