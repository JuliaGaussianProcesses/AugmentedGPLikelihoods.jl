@testset "ntdist" begin
    rng = MersenneTwister(42)
    q = Normal()
    d = NTDist(q)
    n = 10
    ds = [NTDist(q) for _ in 1:n]
    @test d isa SpecialDistributions.AbstractNTDist
    @test rand(rng, Float64, d) isa NamedTuple
    @test rand(rng, d) isa NamedTuple
    @test rand(rng, d, n) isa StructArray
    @test length(rand(rng, d, n)) == 10
    @test dist(d) == q
    @test mean(d) isa NamedTuple
    @test mean(ds) isa StructArray

    x = ntrand(d)
    @test keys(x) == (:ω,)
    @test logdensity_def(d, x) isa Real

    d2 = NTDist{:γ}(q)
    x = ntrand(d2)
    @test keys(x) == (:γ,)

    @test ntrand(q) isa NamedTuple
    @test ntmean(q) isa NamedTuple

    @test tvrand(rng, ds) isa StructArray
    @test tvmean(ds) isa StructArray

    @test kldivergence(d, d) == 0
end
