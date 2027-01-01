"""
    For(f, inds)
    For(f, n::Integer)

Product of the independent measures `f(i)` for each `i` in `inds` (or `1:n`).
"""
struct For{F,I<:Tuple{AbstractVector}} <: AbstractProductMeasure
    f::F
    inds::I # A 1-tuple: the variational parameters are accessed with `only(d.inds)`
end

For(f, inds::AbstractVector) = For(f, (inds,))
For(f, n::Integer) = For(f, Base.OneTo(n))

# Comprehension instead of `map`, which would return a `StructArray` of distributions.
MeasureBase.marginals(d::For) = [d.f(i) for i in only(d.inds)]

Base.length(d::For) = length(only(d.inds))
Base.size(d::For) = size(only(d.inds))

function MeasureBase.logdensity_def(d::For, x::AbstractVector)
    return sum(zip(only(d.inds), x)) do (i, xᵢ)
        logdensity_def(d.f(i), xᵢ)
    end
end

Base.rand(rng::AbstractRNG, d::For) = [ntrand(rng, dᵢ) for dᵢ in marginals(d)]
