using LinearAlgebra
"""
z = orthcomp1(y, x)
Project `y` onto the orthogonal complement of `Span({x})`
# In:
* `y` vector
* `x` nonzero vector of same length, both possibly very long
# Out:
* `z` vector of same length
For full credit, your solution should be computationally efficient.
"""
function orthcomp1(y, x)
    return y - (dot(y, x) / dot(x, x)) * x
end

# Example usage:
y = [1, 2, 4]
z= [0, 2, 2]
print(orthcomp1(y, z))  # Output should be [1.0, 0.0, 2.0]