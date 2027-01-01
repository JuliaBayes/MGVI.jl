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

_map_marginals(f, m::AbstractProductMeasure) = _component_values(map(f, marginals(m)))
_component_values(xs::Union{Tuple,NamedTuple}) = values(xs)
_component_values(xs::AbstractArray) = vec(xs)

flat_params(m::AbstractProductMeasure) = _concat_vectors(_map_marginals(flat_params, m))

fisher_information(m::AbstractProductMeasure) =
    _blockdiag_fisher(_map_marginals(fisher_information, m))

euclidean_coords(m::AbstractProductMeasure) =
    _concat_vectors(_map_marginals(euclidean_coords, m))

_concat_vectors(xs::Tuple) = vcat(xs...)
_concat_vectors(xs::AbstractVector) = _flatten_vec_of_vec(xs)

_blockdiag_fisher(blocks::Tuple) = blockdiag_operator(blocks...)
_blockdiag_fisher(blocks::AbstractVector) = blockdiag_operator(blocks)


# `Dirac` and the standard measures have no parameters. Empty results with
# `Bool` elements keep the number type of what they are combined with:

const _ParameterFreeMeasure = Union{MeasureBase.Dirac,MeasureBase.StdMeasure}

flat_params(::_ParameterFreeMeasure) = SVector{0,Bool}()

fisher_information(::_ParameterFreeMeasure) =
    rowgram_operator(diagonal_operator(SVector{0,Bool}()))

euclidean_coords(::_ParameterFreeMeasure) = SVector{0,Bool}()


# The independent copies of the base measure of a power measure share their
# parameters, so their Fisher information adds up:

_n_copies(m::PowerMeasure) = prod(pwr_size(m))

flat_params(m::PowerMeasure) = flat_params(pwr_base(m))

fisher_information(m::PowerMeasure) = _n_copies(m) * fisher_information(pwr_base(m))

function euclidean_coords(m::PowerMeasure)
    coords = euclidean_coords(pwr_base(m))
    sqrt(convert(float(eltype(coords)), _n_copies(m))) * coords
end
