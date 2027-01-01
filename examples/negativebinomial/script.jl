# # Event counting with Negative Binomial

# We load all the necessary packages
using AbstractGPs
using ApproximateGPs
using AugmentedGPLikelihoods
using Distributions
using LinearAlgebra
# Plotting libraries
using CairoMakie
CairoMakie.activate!(; type="svg")

# We create some random data (sorted for plotting reasons)
N = 100
x = range(-10, 10; length=N)
kernel = with_lengthscale(SqExponentialKernel(), 2.0)
gp = GP(kernel)
lik = NegativeBinomialLikelihood(NBParamFailure(15))
lf = LatentGP(gp, lik, 1e-6)
f, y = rand(lf(x));
# We plot the sampled data
fig = Figure(; size=(800, 450))
ax = Axis(fig[1, 1]; xlabel="x")
scatter!(ax, x, y; label="Data")
lines!(ax, x, f; color=:red, label="Latent GP")
leg = Legend(fig[1, 2], ax; merge=true)
fig
# ## CAVI Updates
# We write our CAVI algorithmm
function u_posterior(fz, m, S)
    return posterior(SparseVariationalApproximation(Centered(), fz, MvNormal(m, S)))
end

function cavi!(fz::AbstractGPs.FiniteGP, x, y, m, S, qΩ; niter=10)
    K = ApproximateGPs._chol_cov(fz)
    for _ in 1:niter
        post_u = u_posterior(fz, m, S)
        post_fs = marginals(post_u(x))
        aux_posterior!(qΩ, lik, y, post_fs)
        S .= inv(Symmetric(inv(K) + Diagonal(only(expected_auglik_precision(lik, qΩ, y)))))
        m .= S * (only(expected_auglik_potential(lik, qΩ, y)) + K \ mean(fz))
    end
    return m, S
end;
# Now we just initialize the variational parameters
m = zeros(N)
S = Matrix{Float64}(I(N))
qΩ = init_aux_posterior(lik, N)
fz = gp(x, 1e-8);
# And visualize the current posterior, as its mean and a ribbon of one standard deviation
function plot_gp!(ax, x, gp; color, label)
    μ, σ² = mean_and_var(gp(x))
    σ = sqrt.(σ²)
    band!(ax, x, μ .- σ, μ .+ σ; color=(color, 0.3), label)
    return lines!(ax, x, μ; color, linewidth=2, label)
end

x_te = -10:0.01:10
plot_gp!(ax, x_te, u_posterior(fz, m, S); color=:blue, label="Initial VI Posterior")
delete!(leg)
leg = Legend(fig[1, 2], ax; merge=true)
fig
# We run CAVI for 3-4 iterations
cavi!(fz, x, y, m, S, qΩ; niter=4);
# And visualize the obtained variational posterior
plot_gp!(ax, x_te, u_posterior(fz, m, S); color=:darkgreen, label="Final VI Posterior")
delete!(leg)
leg = Legend(fig[1, 2], ax; merge=true)
fig
# ## ELBO
# How can one compute the Augmented ELBO?
# Again AugmentedGPLikelihoods provides helper functions
# to not have to compute everything yourself
function aug_elbo(lik, u_post, x, y)
    qf = marginals(u_post(x))
    qΩ = aux_posterior(lik, y, qf)
    return expected_logtilt(lik, qΩ, y, qf) - aux_kldivergence(lik, qΩ, y) -
           kldivergence(u_post.approx.q, u_post.approx.fz)     # approx.fz is the prior and approx.q is the posterior 
end

aug_elbo(lik, u_posterior(fz, m, S), x, y)
# ## Gibbs Sampling
# We create our Gibbs sampling algorithm (we could do something fancier with
# AbstractMCMC)
function gibbs_sample(fz, f, Ω; nsamples=200)
    K = ApproximateGPs._chol_cov(fz)
    Σ = zeros(length(f), length(f))
    μ = zeros(length(f))
    return map(1:nsamples) do _
        aux_sample!(Ω, lik, y, f)
        Σ .= inv(Symmetric(inv(K) + Diagonal(only(auglik_precision(lik, Ω, y)))))
        μ .= Σ * (only(auglik_potential(lik, Ω, y)) + K \ mean(fz))
        rand!(MvNormal(μ, Σ), f)
        return copy(f)
    end
end;
# We initialize our random variables
f = randn(N)
Ω = init_aux_variables(lik, N);
# Run the sampling for default number of iterations (200)
fs = gibbs_sample(fz, f, Ω);
# And visualize the samples overlapped to the variational posterior
# that we found earlier.
for f in fs
    lines!(ax, x, f; color=(:black, 0.07))
end
fig
