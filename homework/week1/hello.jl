import Pkg
Pkg.add("IJulia")
using IJulia
# Register a kernel named "Julia 1.11" that uses your current Julia env
# IJulia.installkernel("Julia 1.11", env=Base.active_project())
