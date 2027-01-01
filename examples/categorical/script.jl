# # Multi-Class Classification

# We load all the necessary packages
using AbstractGPs
using ApproximateGPs
using ArraysOfArrays
using AugmentedGPLikelihoods
using Distributions
using LinearAlgebra
using SplitApplyCombine
# Plotting libraries
using CairoMakie
CairoMakie.activate!(; type="svg")

# We create some random data (sorted for plotting reasons)
N = 100
Nclass = 3
x = collect(range(-10, 10; length=N));

# We will present simultaneously the bijective and non-bijective likelihood
liks = [
    CategoricalLikelihood(BijectiveSimplexLink(LogisticSoftMaxLink(Nclass))),
    CategoricalLikelihood(LogisticSoftMaxLink(Nclass)),
];

# This is small hack until https://github.com/JuliaGaussianProcesses/GPLikelihoods.jl/pull/68 is merged
AugmentedGPLikelihoods.nlatent(::CategoricalLikelihood{<:BijectiveSimplexLink}) = Nclass - 1
AugmentedGPLikelihoods.nlatent(::CategoricalLikelihood{<:LogisticSoftMaxLink}) = Nclass

# This is type piracy, but it makes life so much easier ;)
SplitApplyCombine.invert(x::ArrayOfSimilarArrays) = nestedview(flatview(x)')
# We define the models
kernel = 5.0 * with_lengthscale(SqExponentialKernel(), 2.0)
gp = GP(kernel)
fz = gp(x, 1e-8);
# We use a multi-output GP to generate our (N-1) latent GPs
gpm = GP(IndependentMOKernel(kernel))
X = MOInput(x, Nclass - 1);

# We sample (N-1) latent GPs to force the setting of the bijective version
# which the non-bijective version should also be able to recover
fs = rand(gpm(X, 1e-6))
fs = nestedview(reduce(hcat, Iterators.partition(fs, N)))
lik_true = liks[1](invert(fs)) # the likelihood
y = rand(lik_true);

# We build the one-hot encoding for each likelihood (different)
Ys = map(liks) do lik
    Y = nestedview(sort(unique(y))[1:nlatent(lik)] .== permutedims(y))
    return Y
end;
# We plot the sampled data
colors = Makie.wong_colors()
function plot_data!(ax)
    for (k, f) in enumerate(vcat(fs, [zeros(N)]))
        in_class = y .== k
        scatter!(ax, x[in_class], y[in_class]; color=colors[k], label="$k")
        lines!(ax, x, f; color=colors[k], linewidth=3)
    end
end

fig_data = Figure()
ax_data = Axis(fig_data[1, 1]; xlabel="x")
plot_data!(ax_data)
Legend(fig_data[1, 2], ax_data, "Class")
fig_data
# ## CAVI Updates
# We write our CAVI algorithmm
function u_posterior(fz, m, S)
    return posterior(SparseVariationalApproximation(Centered(), fz, MvNormal(copy(m), S)))
end

function cavi!(fz::AbstractGPs.FiniteGP, lik, x, Y, ms, Ss, qΩ; niter=10)
    K = ApproximateGPs._chol_cov(fz)
    for _ in 1:niter
        posts_u = u_posterior.(Ref(fz), ms, Ss)
        posts_fs = marginals.([p_u(x) for p_u in posts_u])
        aux_posterior!(qΩ, lik, Y, SplitApplyCombine.invert(posts_fs))
        Ss .= inv.(
            Symmetric.(Ref(inv(K)) .+ Diagonal.(expected_auglik_precision(lik, qΩ, Y)))
        )
        ms .= Ss .* (expected_auglik_potential(lik, qΩ, Y) .- Ref(K \ mean(fz)))
    end
    return ms, Ss
end
# Now we just initialize the variational parameters and run CAVI
ms_Ss = map(liks, Ys) do lik, Y
    m = nestedview(zeros(N, nlatent(lik)))
    S = [Matrix{Float64}(I(N)) for _ in 1:nlatent(lik)]
    qΩ = init_aux_posterior(lik, N)
    fz = gp(x, 1e-8)
    cavi!(fz, lik, x, Y, m, S, qΩ; niter=20)
    return (; m, S)
end
# And visualize the obtained variational posterior
x_te = -10:0.01:10
titles = ["Bijective Logistic-softmax", "Logistic-softmax"]
fig = Figure(; size=(1000, 450))
axs = [Axis(fig[1, i]; title=titles[i], xlabel="x") for i in 1:2]
for i in 1:2
    plot_data!(axs[i])
    for j in 1:nlatent(liks[i])
        μ, σ² = mean_and_var(u_posterior(fz, ms_Ss[i].m[j], ms_Ss[i].S[j])(x_te))
        σ = sqrt.(σ²)
        band!(axs[i], x_te, μ .- σ, μ .+ σ; color=(colors[j], 0.3))
        lines!(axs[i], x_te, μ; color=(colors[j], 0.5), linewidth=3)
    end
end
Legend(fig[1, 3], axs[1], "Class")
fig

# We also compare the predicted class probabilities (dashed) to the true ones (solid)
p_fig = Figure(; size=(1000, 450))
p_axs = [Axis(p_fig[1, i]; title=titles[i], xlabel="x", ylabel="p(y=k|f)") for i in 1:2]
for i in 1:2
    for k in 1:Nclass
        in_class = y .== k
        scatter!(p_axs[i], x[in_class], y[in_class] / Nclass; color=colors[k], label="$k")
    end

    lik_pred = liks[i].(
        invert(
            mean.([
                u_post(x_te) for u_post in u_posterior.(Ref(fz), ms_Ss[i].m, ms_Ss[i].S)
            ]),
        ),
    )
    ps = getproperty.(lik_pred, :p)
    lik_pred_x = liks[i].(
        invert(
            mean.([u_post(x) for u_post in u_posterior.(Ref(fz), ms_Ss[i].m, ms_Ss[i].S)])
        ),
    )
    ps_x = getproperty.(lik_pred_x, :p)
    ps_true = getproperty.(lik_true.v, :p)
    for k in 1:Nclass
        lines!(p_axs[i], x, invert(ps_true)[k]; color=colors[k], linewidth=2)
        lines!(p_axs[i], x_te, invert(ps)[k]; color=colors[k], linewidth=2, linestyle=:dash)
    end
end
Legend(p_fig[1, 3], p_axs[1], "Class")
p_fig
# ## ELBO
# How can one compute the Augmented ELBO?
# Again AugmentedGPLikelihoods provides helper functions
# to not have to compute everything yourself
function aug_elbo(lik, u_posts, x, y)
    qfs = marginals.([post(x) for post in u_posts])
    qΩ = aux_posterior(lik, y, invert(qfs))
    return expected_logtilt(lik, qΩ, y, invert(qfs)) - aux_kldivergence(lik, qΩ, y) -
           sum(post -> kldivergence(post.approx.q, post.approx.fz), u_posts)
end

# However the ELBO is non-valid to compute for the bijective likelihood,
# we only test it there.
let (lik, (; m, S), y) = (liks[1], ms_Ss[1], Ys[1])
    u_posts = u_posterior.(Ref(fz), m, S)
    qfs = marginals.([post(x) for post in u_posts])
    qΩ = aux_posterior(lik, y, invert(qfs))
    aug_elbo(lik, u_posterior.(Ref(fz), m, S), x, y)
end
# ## Gibbs Sampling
# We create our Gibbs sampling algorithm (we could do something fancier with
# AbstractMCMC)
function gibbs_sample(fz, lik, Y, fs, Ω; nsamples=200)
    K = ApproximateGPs._chol_cov(fz)
    Σ = [zeros(N, N) for _ in 1:nlatent(lik)]
    μ = [zeros(N) for _ in 1:nlatent(lik)]
    return map(1:nsamples) do _
        aux_sample!(Ω, lik, Y, invert(fs))
        Σ .= inv.(Symmetric.(Ref(inv(K)) .+ Diagonal.(auglik_precision(lik, Ω, Y))))
        μ .= Σ .* (auglik_potential(lik, Ω, Y) .- Ref(K \ mean(fz)))
        rand!.(MvNormal.(μ, Σ), fs)
        return copy(fs)
    end
end;
# We initialize our random variables
samples = map(liks, Ys) do lik, Y
    fs_init = nestedview(randn(N, nlatent(lik)))
    Ω = init_aux_variables(lik, N)
    ## Run the sampling for default number of iterations (200)
    return gibbs_sample(fz, lik, Y, fs_init, Ω)
    ## And visualize the samples overlapped to the variational posterior
    ## that we found earlier.
end;

for i in 1:2
    for fs in samples[i]
        for j in 1:nlatent(liks[i])
            lines!(axs[i], x, fs[j]; color=(colors[j], 0.07))
        end
    end
end
fig
