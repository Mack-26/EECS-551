using LinearAlgebra
"""
   R = orthcompnull(A, X)
Project each column of `X` onto the orthogonal complement of the null space
of the input matrix `A`.
In:
* `A` `M × N` matrix
* `X` vector of length `N`, or matrix with `N` rows and many columns
Out:
* `R` : vector or matrix of the same size as `X`
For full credit, your solution should be computationally efficient!
"""
function orthcompnull(A, X)
    U, S, Vt = svd(A)
    tol = 1e-09
    r = count(>(tol), S)
    
    if r > 0
        Vr = Vt[:,1:r]
        projector = (y) -> Vr * (Vr' * y)
    else 
        projector = (y) -> zeros(eltype(y), size(y))
    end
    return projector(X)
end