@testset "Aqua" begin
    # The deprecated `NegBinomialLikelihood` constructors extend a GPLikelihoods type.
    # TODO: drop the exemption together with these deprecations.
    Aqua.test_all(
        AugmentedGPLikelihoods; piracies=(treat_as_own=[NegativeBinomialLikelihood],)
    )
end
