```@meta
CurrentModule = AugmentedGPLikelihoods
```

```@setup dist_plots
using CairoMakie
using AugmentedGPLikelihoods.SpecialDistributions
using Distributions
CairoMakie.activate!(; type="svg")
to_name(d::PolyaGamma) = "PG($(d.b),$(d.c))"
function plot_hist_and_pdf(pgs)
    colors = Makie.wong_colors()
    fig = Figure(; size=(800, 600))
    for (i, pg) in enumerate(pgs)
        ω = rand(pg, 10000)
        ax = Axis(fig[fldmod1(i, 2)...]; title=to_name(pg))
        hist!(ax, ω; bins=50, normalization=:pdf, color=colors[1])
        lines!(ax, LinRange(0, maximum(ω), 1000), x -> pdf(pg, x); color=colors[2], linewidth=2)
        vlines!(ax, mean(pg); color=colors[3], linewidth=2)
        vlines!(ax, mean(ω); color=colors[4], linewidth=2)
    end
    return fig
end
```

## Additional distributions

### Pólya-Gamma

```@docs
SpecialDistributions.PolyaGamma
```

```@example dist_plots
pgs = [PolyaGamma(1, 0), PolyaGamma(2, 0), PolyaGamma(1, 2.5), PolyaGamma(3.5, 4.3)]
fig = plot_hist_and_pdf(pgs)
save("pg-plots.svg", fig); nothing # hide
```

![Polya-Gamma density plots](pg-plots.svg)

### Negative Multinomial

```@docs
SpecialDistributions.NegativeMultinomial
```

### Pólya-Gamma Poisson

```@docs
SpecialDistributions.PolyaGammaPoisson
```

### Pólya-Gamma Negative Multinomial

```@docs
SpecialDistributions.PolyaGammaNegativeMultinomial
```

## Additional likelihoods

```@docs
LaplaceLikelihood
StudentTLikelihood
```

## `NamedTuple`/`TupleVector` distribution interface

```@docs
SpecialDistributions.AbstractNTDist
SpecialDistributions.NTDist
SpecialDistributions.ntrand
SpecialDistributions.ntmean
SpecialDistributions.tvrand
SpecialDistributions.tvmean
```
