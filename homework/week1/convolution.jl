""" H, y = convolution(h, x)
Compute discrete convolution of the input vectors `h` and `x`
via matrix multiplication,
returning both the matrix `H` and result `y`.
# In:
- `h` vector of length `K`
- `x` vector of length `N`
# Out:
- `H` `M × N` convolution matrix defined by `h`
- `y` vector of length `M` containing the discrete convolution
of `h` and `x` computed using `H`.

"""
function convolution(h, x)
    h=vec(h)
    x= vec(x)
    K = length(h)
    N = length(x)
    M = N + K - 1
    H = zeros(M, N)
    for n in 1:N
        H[n:n+K-1, n] .= h
    end
    y = H * x
    return H, y
end