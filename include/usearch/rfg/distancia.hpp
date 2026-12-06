#pragma once

#include <usearch/index_plugins.hpp>

namespace unum {
namespace usearch {

/** Usa el despachador SIMD de USearch para calcular L2 cuadrada entre vectores f32. */
inline distance_punned_t distancia_l2_cuadrada(metric_punned_t const& metrica, f32_t const* primero,
                                                f32_t const* segundo) noexcept {
    return metrica(reinterpret_cast<byte_t const*>(primero), reinterpret_cast<byte_t const*>(segundo));
}

} // namespace usearch
} // namespace unum
