using LinearAlgebra

"""
    normals = compute_normals(data, L)
# In:
# - `data`: M × N × d array (d images)
# - `L`:    3 × d matrix (columns = light directions)
# Out:
# - `normals`: M × N × 3 array of unit surface normals
"""
function compute_normals(data, L)
    M, N, d = size(data)
    size(L, 1) == 3 || throw(DimensionMismatch("L must be 3×d"))
    d == size(L, 2) || throw(DimensionMismatch("data has $d slices but L has $(size(L,2)) columns"))
    d >= 3 || throw(ArgumentError("need at least 3 lighting directions (got $d)"))

    Lt = transpose(L)              # d × 3
    normals = Array{float(eltype(data))}(undef, M, N, 3)

    for i in 1:M, j in 1:N
        I = @view data[i, j, :]    # length d
        g = Lt \ I                 # 3-vector ≈ ρ n (least-squares)
        ng = norm(g)
        if ng > 0
            normals[i, j, 1] = g[1] / ng
            normals[i, j, 2] = g[2] / ng
            normals[i, j, 3] = g[3] / ng
        else
            normals[i, j, 1] = 0
            normals[i, j, 2] = 0
            normals[i, j, 3] = 0
        end
    end
    return normals
end
