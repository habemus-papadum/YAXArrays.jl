# API extensions: closes xarray-parity gaps surfaced by helium's 145
# scripts. See docs/data/yaxarrays-api-proposal.md in the helium repo
# for context.
#
# Three additions, all built on `mapCube`:
#   rolling(arr; dim, window, min_count) → RollingYAX with mean/std/var/sum
#   diff(arr; dim, n)
#   shift(arr; dim, n)
#
# Lives at the top level (not under `Cubes/`) because it depends on
# `mapCube` which is defined in `DAT/DAT.jl`, loaded after `Cubes/`.

using Statistics: Statistics
using DimensionalData: DimensionalData as DD

# ── rolling ──────────────────────────────────────────────────────────

"""
    RollingYAX(cube, dim, window, min_count)

Lazy rolling-window descriptor. Materialize with `mean`, `std`, `var`,
or `sum`. Constructed via [`rolling`](@ref).
"""
struct RollingYAX{C}
    cube::C
    dim::Symbol
    window::Int
    min_count::Int
end

"""
    rolling(arr::YAXArray; dim::Symbol = :time, window::Int, min_count::Int = window) -> RollingYAX

Build a rolling-window view of `arr` along `dim` with the given `window`
size. The result is left-aligned: position `i` in the output uses
input positions `(i-window+1):i`. The first `window-1` positions are
NaN-padded unless enough non-NaN values are present to satisfy
`min_count`.

Materialize with `mean`, `std`, `var`, or `sum` from `Statistics` /
`Base`.

# Example

    using YAXArrays, Statistics
    c = YAXArray((Dim{:time}(1:1000),), randn(1000))
    σ = std(rolling(c; dim=:time, window=24))
"""
function rolling(arr::YAXArray; dim::Symbol = :time,
                 window::Int, min_count::Int = window)
    window > 0 || throw(ArgumentError("window must be ≥ 1"))
    min_count > 0 || throw(ArgumentError("min_count must be ≥ 1"))
    min_count <= window || throw(ArgumentError("min_count must be ≤ window"))
    DD.hasdim(arr, dim) || throw(ArgumentError("cube has no dimension :$dim"))
    RollingYAX(arr, dim, window, min_count)
end

# kernels operate on a 1-D Vector along the rolling dimension.
# In-memory fast path for any 1-D-along-dim kernel.
#
# `mapCube` carries ~250-300 ms per invocation of compile + planning
# cost that doesn't amortize with array size — it's a true per-call
# constant. For an in-memory cube the right thing is to loop in plain
# Julia along the named dim. Same philosophy as the BroadcastStyle
# dispatch in `DAT/broadcast.jl`. Disk-backed cubes still go through
# mapCube so the chunk-aware machinery applies.
function _apply_along_dim!(kernel!::F, cube::YAXArray, dim::Symbol,
                            out_eltype::Type = Float64) where {F}
    i_dim = findfirst(d -> DD.name(d) == dim, DD.dims(cube))
    i_dim === nothing && error("dim :$dim not found in cube")
    nd  = ndims(cube.data)
    out = similar(cube.data, out_eltype)
    loopaxes = ntuple(j -> j == i_dim ? Base.OneTo(1) : axes(cube.data, j), nd)
    for I in CartesianIndices(loopaxes)
        inds = ntuple(j -> j == i_dim ? Colon() : I[j], nd)
        xin  = view(cube.data, inds...)
        xout = view(out,        inds...)
        kernel!(xout, xin)
    end
    YAXArray(DD.dims(cube), out, cube.properties)
end

# Predicate: is the cube backed by plain in-memory storage?
_is_inmem(cube::YAXArray) = cube.data isa Array

function _rolling_apply(r::RollingYAX, kernel!::F) where {F}
    cube = r.cube
    n, mc = r.window, r.min_count

    if _is_inmem(cube)
        return _apply_along_dim!(cube, r.dim, Float64) do xout, xin
            kernel!(xout, xin, n, mc)
        end
    end
    mapCube(cube; indims = InDims(r.dim),
                  outdims = OutDims(r.dim),
                  inplace = true) do xout, xin
        kernel!(xout, xin, n, mc)
    end
end

function _rolling_mean!(out, x, n::Int, mc::Int)
    T = length(x)
    fill!(out, NaN)
    @inbounds for i in 1:T
        i < mc && continue
        lo = max(1, i - n + 1)
        acc = 0.0
        nv  = 0
        for j in lo:i
            v = x[j]
            if !isnan(v)
                acc += v
                nv  += 1
            end
        end
        out[i] = nv >= mc ? acc / nv : NaN
    end
    out
end

function _rolling_var!(out, x, n::Int, mc::Int; ddof::Int = 0)
    T = length(x)
    fill!(out, NaN)
    @inbounds for i in 1:T
        i < mc && continue
        lo = max(1, i - n + 1)
        acc = 0.0
        nv  = 0
        for j in lo:i
            v = x[j]
            if !isnan(v)
                acc += v
                nv  += 1
            end
        end
        if nv >= mc && nv - ddof > 0
            μ = acc / nv
            ssq = 0.0
            for j in lo:i
                v = x[j]
                if !isnan(v)
                    ssq += (v - μ)^2
                end
            end
            out[i] = ssq / (nv - ddof)
        end
    end
    out
end

function _rolling_std!(out, x, n::Int, mc::Int)
    _rolling_var!(out, x, n, mc)
    @inbounds for i in eachindex(out)
        out[i] = sqrt(out[i])
    end
    out
end

function _rolling_sum!(out, x, n::Int, mc::Int)
    T = length(x)
    fill!(out, NaN)
    @inbounds for i in 1:T
        i < mc && continue
        lo = max(1, i - n + 1)
        acc = 0.0
        nv  = 0
        for j in lo:i
            v = x[j]
            if !isnan(v)
                acc += v
                nv  += 1
            end
        end
        out[i] = nv >= mc ? acc : NaN
    end
    out
end

Statistics.mean(r::RollingYAX) = _rolling_apply(r, _rolling_mean!)
Statistics.var(r::RollingYAX)  = _rolling_apply(r, _rolling_var!)
Statistics.std(r::RollingYAX)  = _rolling_apply(r, _rolling_std!)
Base.sum(r::RollingYAX)        = _rolling_apply(r, _rolling_sum!)

# ── diff / shift ────────────────────────────────────────────────────

"""
    diff(arr::YAXArray; dim::Symbol = :time, n::Int = 1) -> YAXArray

Lag-`n` difference along `dim`. The output keeps the same shape as
`arr`; the first `n` positions are NaN-padded.

xarray's `diff` shrinks the axis by `n`; this version preserves
length for compatibility with sibling variables on the same axis.
"""
function Base.diff(arr::YAXArray; dim::Symbol = :time, n::Int = 1)
    n >= 0 || throw(ArgumentError("n must be ≥ 0"))
    DD.hasdim(arr, dim) || throw(ArgumentError("cube has no dimension :$dim"))
    if n == 0
        return arr
    end
    kernel! = (xout, xin) -> begin
        T = length(xin)
        fill!(xout, NaN)
        @inbounds if n < T
            for i in (n + 1):T
                xout[i] = xin[i] - xin[i - n]
            end
        end
        xout
    end
    if _is_inmem(arr)
        return _apply_along_dim!(kernel!, arr, dim, Float64)
    end
    mapCube(arr; indims = InDims(dim), outdims = OutDims(dim),
                  inplace = true) do xout, xin
        kernel!(xout, xin)
    end
end

"""
    shift(arr::YAXArray; dim::Symbol = :time, n::Int = 1) -> YAXArray

Shift `arr` along `dim` by `n` positions. Positive `n` moves values
forward (later); negative `n` moves them backward (earlier). Vacated
positions are NaN-padded. Output shape matches the input.
"""
function shift(arr::YAXArray; dim::Symbol = :time, n::Int = 1)
    DD.hasdim(arr, dim) || throw(ArgumentError("cube has no dimension :$dim"))
    if n == 0
        return arr
    end
    kernel! = (xout, xin) -> begin
        T = length(xin)
        fill!(xout, NaN)
        @inbounds if n > 0
            if n < T
                for i in (n + 1):T
                    xout[i] = xin[i - n]
                end
            end
        else
            m = -n
            if m < T
                for i in 1:(T - m)
                    xout[i] = xin[i + m]
                end
            end
        end
        xout
    end
    if _is_inmem(arr)
        return _apply_along_dim!(kernel!, arr, dim, Float64)
    end
    mapCube(arr; indims = InDims(dim), outdims = OutDims(dim),
                  inplace = true) do xout, xin
        kernel!(xout, xin)
    end
end
