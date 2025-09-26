using LinearAlgebra
""" matrixrange(A::AbstractMatrix)
Return orthonormal basis matrix for the range of matrix `A`.
"""
function matrixrange(A::AbstractMatrix)
    U, S, Vt = svd(A)
    tol = maximum(size(A)) * eps(real(S[1]))
    r = sum(S .> tol)
    return U[:, 1:r]
end