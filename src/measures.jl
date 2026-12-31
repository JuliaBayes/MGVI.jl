# This file is a part of MGVI.jl, licensed under the MIT License (MIT).

# MeasureBase measures as forward-model output.

# A measure that wraps a distribution has the parameters and the Fisher
# information of that distribution:

const _DistributionMeasure = MeasureBase.AsMeasure{<:Distribution}

flat_params(m::_DistributionMeasure) = flat_params(Distribution(m))
fisher_information(m::_DistributionMeasure) = fisher_information(Distribution(m))
euclidean_coords(m::_DistributionMeasure) = euclidean_coords(Distribution(m))


# A product measure concatenates the parameters of its marginals, so its
# Fisher information is block-diagonal:

_marginal_values(m::AbstractProductMeasure) = _component_values(marginals(m))
_component_values(xs::Union{Tuple,NamedTuple}) = values(xs)
_component_values(xs::AbstractArray) = vec(xs)

flat_params(m::AbstractProductMeasure) = flat_params(_marginal_values(m))

fisher_information(m::AbstractProductMeasure) =
    _blockdiag_fisher(map(fisher_information, _marginal_values(m)))

_blockdiag_fisher(blocks::Tuple) = blockdiag_operator(blocks...)
_blockdiag_fisher(blocks::AbstractVector) = blockdiag_operator(blocks)

euclidean_coords(m::AbstractProductMeasure) =
    _concat_coords(map(euclidean_coords, _marginal_values(m)))

_concat_coords(xs::Tuple) = vcat(xs...)
_concat_coords(xs::AbstractVector) = _flatten_vec_of_vec(xs)


# The independent copies of the base measure of a power measure share their
# parameters, so their Fisher information adds up:

_n_copies(m::PowerMeasure) = prod(pwr_size(m))

flat_params(m::PowerMeasure) = flat_params(pwr_base(m))

fisher_information(m::PowerMeasure) = _n_copies(m) * fisher_information(pwr_base(m))

euclidean_coords(m::PowerMeasure) = sqrt(_n_copies(m)) * euclidean_coords(pwr_base(m))
