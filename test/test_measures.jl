# This file is a part of MGVI.jl, licensed under the MIT License (MIT).

using Test
using MGVI

using Distributions
using PDMats
using AutoDiffOperators
using MatrixShapedOperators: MatrixShapedOperator
using MeasureBase: MeasureBase, asmeasure, productmeasure
import ForwardDiff, Zygote

Test.@testset "test_measures" begin
    _dense_blockdiag(As...) = cat(As...; dims = (1, 2))
    _fisher_matrix(d) = Matrix(MGVI.fisher_information(d))

    function test_same_parametrization(m, d)
        @test @inferred(MGVI.flat_params(m)) == MGVI.flat_params(d)
        @test _fisher_matrix(m) == _fisher_matrix(d)
        @test @inferred(MGVI.euclidean_coords(m)) == MGVI.euclidean_coords(d)
    end

    @testset "asmeasure of distributions" begin
        normals = [Normal(0.1, 0.2) Normal(0.1, 0.3); Normal(0.2, 0.2) Normal(0.3, 0.3)]
        for d in (
            Normal(0.1, 0.2), Exponential(0.3), Poisson(5.75),
            MvNormal([0.2, 0.3], PDiagMat([0.5, 1.5])), MvNormal([0.2, 0.3], ScalMat(2, 0.7)),
            product_distribution(Poisson.([1.5, 2.5, 4.0])), product_distribution(normals),
        )
            test_same_parametrization(asmeasure(d), d)
        end

        d = MvNormal([0.2, 0.3], [2.0 0.1; 0.1 4.5])
        @test MGVI.flat_params(asmeasure(d)) == MGVI.flat_params(d)
        @test _fisher_matrix(asmeasure(d)) == _fisher_matrix(d)
    end

    @testset "products" begin
        ds = (a = Normal(0.1, 0.2), b = MvNormal([0.2, 0.3], PDiagMat([0.5, 1.5])), c = Poisson(2.5))
        nested = productmeasure((x = ds.a, y = productmeasure((ds.b, ds.c))))
        for m in (productmeasure(ds), productmeasure(values(ds)), nested)
            @test @inferred(MGVI.flat_params(m)) == vcat(map(MGVI.flat_params, values(ds))...)
            @test _fisher_matrix(m) ≈ _dense_blockdiag(map(_fisher_matrix, values(ds))...)
            @test @inferred(MGVI.euclidean_coords(m)) == vcat(map(MGVI.euclidean_coords, values(ds))...)
        end

        ps = Poisson.([1.5, 2.5, 4.0])
        test_same_parametrization(productmeasure(ps), product_distribution(ps))
    end

    # The Fisher information of a model in its parameters, which equals the
    # Hessian of the KL divergence between model outputs at equal parameters:
    function parameter_metric(model, p)
        J = ForwardDiff.jacobian(MGVI.flat_params ∘ model, p)
        J' * _fisher_matrix(model(p)) * J
    end

    function test_zygote_jacobian(model, p)
        f_flat = MGVI.flat_params ∘ model
        _, J = with_jacobian(f_flat, p, MatrixShapedOperator, ADSelector(Zygote))
        @test Matrix(J) ≈ ForwardDiff.jacobian(f_flat, p)
    end

    @testset "forward model" begin
        x_a = collect(0.1:0.1:1.2)
        x_b = collect(0.2:0.2:1.6)
        normals(p) = Normal.(p[1] .+ p[2] .* x_a, exp(p[3]))
        poissons(p) = Poisson.(exp.(p[1] .+ p[2] .* x_b))
        model = p -> productmeasure((a = product_distribution(normals(p)), b = product_distribution(poissons(p))))
        p = [0.3, -0.2, 0.4]

        kl = q -> sum(kldivergence.(normals(p), normals(q))) + sum(kldivergence.(poissons(p), poissons(q)))
        @test parameter_metric(model, p) ≈ ForwardDiff.hessian(kl, p)
        test_zygote_jacobian(model, p)
    end

    @testset "powers" begin
        model = p -> productmeasure((a = asmeasure(Normal(p[1], p[2]))^4, b = Poisson(exp(p[1]))))
        p = [0.3, 0.7]
        @test length(MGVI.flat_params(model(p))) == 3

        kl = q -> 4 * kldivergence(Normal(p[1], p[2]), Normal(q[1], q[2])) +
            kldivergence(Poisson(exp(p[1])), Poisson(exp(q[1])))
        @test parameter_metric(model, p) ≈ ForwardDiff.hessian(kl, p)
        test_zygote_jacobian(model, p)
        F = Matrix(MGVI.rowgram_factor(MGVI.fisher_information(model(p))))
        @test F * F' ≈ _fisher_matrix(model(p))

        m32 = asmeasure(Normal(0.3f0, 0.7f0))^4
        @test eltype(_fisher_matrix(m32)) == eltype(MGVI.euclidean_coords(m32)) == Float32

        # The Fisher geometry of the exponential distribution is flat:
        d = asmeasure(Exponential(0.8))^(2, 3)
        C = ForwardDiff.jacobian(θ -> MGVI.euclidean_coords(asmeasure(Exponential(θ[1]))^(2, 3)), [0.8])
        @test C' * C ≈ _fisher_matrix(d)
    end

    @testset "measures without parameters" begin
        model = p -> productmeasure((
            a = Normal(p[1], p[2]), b = MeasureBase.Dirac(42),
            c = MeasureBase.StdNormal(), d = MeasureBase.StdExponential()^3,
        ))
        p = [0.3f0, 0.7f0]
        m = model(p)
        test_same_parametrization(m, Normal(p...))
        @test eltype(MGVI.flat_params(m)) == eltype(_fisher_matrix(m)) == Float32
        test_zygote_jacobian(model, p)
    end
end
