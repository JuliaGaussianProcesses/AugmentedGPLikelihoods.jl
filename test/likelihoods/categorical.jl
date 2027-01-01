@testset "Categorical" begin
    Nclass = 3
    n = 10
    bij_lik = CategoricalLikelihood(
        BijectiveSimplexLink(LogisticSoftMaxLink(zeros(Nclass)))
    )
    @test_skip test_auglik(
        bij_lik;
        n,
        f=[randn(n) for _ in 1:AGPL.nlatent(bij_lik)],
        qf=[Normal.(randn(n), 1.0) for _ in 1:AGPL.nlatent(bij_lik)],
    )
    nonbij_lik = CategoricalLikelihood(LogisticSoftMaxLink(zeros(Nclass)))
    @test_skip test_auglik(
        nonbij_lik,
        n,
        f=[randn(n) for _ in 1:AGPL.nlatent(nonbij_lik)],
        qf=[Normal.(randn(n), 1.0) for _ in 1:AGPL.nlatent(nonbij_lik)],
    )

    @testset "In-place updates" for lik in (bij_lik, nonbij_lik)
        rng = MersenneTwister(42)
        nl = AGPL.nlatent(lik)
        y = nestedview([i == mod1(j, Nclass) for i in 1:nl, j in 1:n])
        f = nestedview(randn(rng, nl, n))
        qf = [Normal.(fᵢ, 1.0) for fᵢ in f]

        Ω = init_aux_variables(rng, lik, n)
        ω₀ = copy(flatview(Ω.ω))
        @test aux_sample!(rng, Ω, lik, y, f) === Ω
        @test flatview(Ω.ω) != ω₀

        φ = only(aux_posterior(lik, y, qf).inds)
        @test flatview(φ.y) == flatview(y)
        @test flatview(φ.c) ≈ sqrt.(abs2.(flatview(f)) .+ 1)
        @test all(>(0), flatview(φ.p))
    end
end
