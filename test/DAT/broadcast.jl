using Test
using YAXArrays
using DiskArrays

function sample_arrays()
    a = YAXArray(ones(3,4))
    b = YAXArray(zeros(3,4))
    c = YAXArray([1.0  NaN 3.0; 4.0 5.0 NaN])
    return a, b, c
end

a, b, c = sample_arrays()

# Broadcasts on in-memory YAXArrays route through DimensionalData
# (eager). LAZY_INMEMORY_XMAP[] no longer affects broadcast — only
# direct xmap() calls. Disk-backed cubes still go through XStyle.

@testset "YAXArray broadcast (in-memory, eager via DimensionalData)" begin
    # Scalar broadcasting
    x1 = a .+ 1
    @test eltype(x1) == eltype(a)
    @test size(x1) == size(a)
    @test all(x1[:] .== 2.0)
    @test !DiskArrays.isdisk(x1)

    x2 = 1 .+ a
    @test all(x2[:] .== 2.0)
    @test !DiskArrays.isdisk(x2)

    # Element-wise addition
    xadd = a .+ b
    @test all(xadd[:] .== 1.0)
    @test !DiskArrays.isdisk(xadd)

    # Element-wise multiplication
    xmul = a .* b
    @test all(xmul[:] .== 0.0)
    @test !DiskArrays.isdisk(xmul)

    # Unary functions
    xneg = -a
    @test all(xneg[:] .== -1.0)
    @test !DiskArrays.isdisk(xneg)

    xabs = abs.(xneg)
    @test all(xabs[:] .== 1.0)
    @test !DiskArrays.isdisk(xabs)

    # Logical / predicates
    xisnan = isnan.(c)
    @test eltype(xisnan) == Bool
    @test xisnan[1,2] == true
    @test xisnan[2,3] == true
    @test xisnan[1,1] == false

    xnotnan = .!isnan.(c)
    @test xnotnan[1,1] == true
    @test xnotnan[1,2] == false

    # Mixed operations
    xmix = (a .+ b) .* 2 .- 1
    @test all(xmix[:] .== 1.0)

    # Chained broadcasts
    xchain = .!isnan.(c .+ 1)
    @test xchain[1,2] == false
    @test xchain[1,1] == true

    # Mixed operations with numbers
    xscalar = a .* 3 .+ 1
    @test all(xscalar[:] .== 4.0)
    @test isa(a .+ b, YAXArray)
end

# These patterns ALL hit the XStyle path before the BroadcastStyle
# fix. Routing in-memory cubes through DimensionalData picks up its
# well-tested handling of literal_pow / type-conversion / arbitrary
# nesting. Regression tests so we don't lose it again.
@testset "YAXArray broadcast (Julia-rich patterns now supported)" begin
    H = YAXArray(rand(10, 4) .+ 1.0)   # in-memory, positive

    # `x .^ N` for integer literal goes through Base.literal_pow with
    # Ref(^) and Val(N) args. The XStyle path couldn't handle this.
    @test size((H .^ 2).data) == (10, 4)
    @test all((H .^ 2).data .≈ H.data .^ 2)

    # gk_var-shape: depth + literal_pow + multiple cubes + scalars
    L = YAXArray(rand(10, 4) .+ 1.0)
    C = YAXArray(rand(10, 4) .+ 1.0)
    O = YAXArray(rand(10, 4) .+ 1.0)
    ln_hl = log.(H ./ L)
    ln_co = log.(C ./ O)
    gk = 0.5 .* ln_hl .^ 2 .- (2.0 * log(2.0) - 1.0) .* ln_co .^ 2
    expected = 0.5 .* log.(H.data ./ L.data) .^ 2 .-
               (2.0 * log(2.0) - 1.0) .* log.(C.data ./ O.data) .^ 2
    @test gk.data ≈ expected

    # Type-as-function broadcasts: Int.(round.(x)), Float32.(x)
    @test eltype((Int.(round.(H))).data) == Int
    @test eltype((Float32.(H)).data) == Float32
end
