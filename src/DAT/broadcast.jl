# YAXArray broadcast routing
#
# Two paths:
#
#   - In-memory backings (YAXArray.data <: AbstractArray that isn't a
#     DiskArrays.AbstractDiskArray) → fall through to DimensionalData's
#     `DimensionalStyle{...}` machinery. This handles the full Julia
#     broadcast surface (literal_pow, type-cast, arbitrary depth) the
#     same way it handles any other AbstractDimArray. We get hundreds
#     of lines of well-tested broadcast for free.
#
#   - Disk-backed backings (DiskArrays.AbstractDiskArray, including
#     ZArray, SubDiskArray, GMWOPResult) → use the XStyle path so we
#     can produce a deferred operation graph instead of materializing
#     a multi-GB array on the first .+ . This is the only place the
#     Xmap rewriter still gets to run.
#
# Note: this means the old `LAZY_INMEMORY_XMAP[]` flag no longer
# affects broadcasts — it only applies when calling `xmap()`
# directly. Broadcasts on in-memory cubes are always eager (which is
# what users almost always want).

import DiskArrays: AbstractDiskArray

struct XStyle <: Broadcast.BroadcastStyle end

# Disk-backed YAXArrays go through XStyle.
Base.BroadcastStyle(::Type{<:YAXArray{T,N,A}}) where {T,N,A<:AbstractDiskArray} =
    XStyle()
# In-memory YAXArrays follow DimensionalData's lead.
Base.BroadcastStyle(::Type{<:YAXArray{T,N,A}}) where {T,N,A} =
    DD.DimensionalStyle{typeof(Base.BroadcastStyle(A))}()

# DimWindowArray (used by the moving-window machinery) stays on XStyle
# regardless of backing — its broadcast semantics depend on Xmap.
Base.BroadcastStyle(::Type{<:DimWindowArray}) = XStyle()

# Resolution rules: anything XStyle wins over DD/non-DD broadcasts so
# disk-backed reads stay lazy when mixed with in-memory cubes.
Base.BroadcastStyle(::Broadcast.AbstractArrayStyle, ::XStyle) = XStyle()
Base.BroadcastStyle(::XStyle, ::Broadcast.AbstractArrayStyle) = XStyle()
Base.BroadcastStyle(::DD.DimensionalStyle, ::XStyle) = XStyle()
Base.BroadcastStyle(::XStyle, ::DD.DimensionalStyle) = XStyle()

to_yax(x::Number) = YAXArray((), fill(x))
to_yax(x::DD.AbstractDimArray) = x
to_yax(x::DimWindowArray) = x

Base.broadcastable(d::DimWindowArray) = d
Base.broadcastable(d::YAXArray) = d

function Base.broadcasted(::XStyle, f, args...)
    return Broadcast.Broadcasted{XStyle}(f, args)
end
function Base.materialize(bc::Broadcast.Broadcasted{XStyle})
    args2 = map(arg -> arg isa Broadcast.Broadcasted ? Base.materialize(arg) : arg, bc.args)
    args2 = map(to_yax, args2)
    # determine output type by calling `eltype` on a dummy function call
    dummy_args = map(a -> first(a.data), args2)
    outtype = typeof(bc.f(dummy_args...))
    return xmap(XFunction(bc.f; inplace=false), args2..., output=XOutput(; outtype))
end
function Base.materialize!(bc::Broadcast.Broadcasted{XStyle})
    args2 = map(arg -> arg isa Broadcast.Broadcasted ? Base.materialize(arg) : arg, bc.args)
    args2 = map(to_yax, args2)
    dummy_args = map(a -> first(a.data), args2)
    outtype = typeof(bc.f(dummy_args...))
    return xmap(XFunction(bc.f; inplace=true), args2..., output=XOutput(; outtype))
end
