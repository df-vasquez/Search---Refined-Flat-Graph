#pragma once

#include <usearch/index.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace unum {
namespace usearch {

/** Parámetros del índice RFG estático para vectores f32 y distancia L2 cuadrada. */
struct configuracion_rfg_t {
    std::size_t conectividad = 32;
    std::size_t candidatos_maximos = 100;
    std::size_t expansion_busqueda = default_expansion_search();
    std::size_t cantidad_proyecciones = 12;
    std::size_t ventana_proyeccion = 2;
    std::size_t pasadas_refinamiento = 2;
    std::size_t cantidad_centroides = 64;
    std::size_t muestra_centroides = 8192;
    std::size_t iteraciones_centroides = 3;
    std::size_t ejemplares_por_centro = 8;
    std::size_t puntos_entrada = 4;
    std::size_t puntos_respaldo = 4;
    std::uint32_t semilla = 42;
    float alfa = 1.2f;

    error_t validar() const noexcept {
        if (conectividad < 2)
            return "La conectividad RFG debe ser al menos 2";
        if (!candidatos_maximos)
            return "El grupo de candidatos RFG debe ser positivo";
        if (!expansion_busqueda)
            return "La expansión de búsqueda RFG debe ser positiva";
        if (!cantidad_proyecciones || !ventana_proyeccion)
            return "Las proyecciones y su ventana deben ser positivas";
        if (!pasadas_refinamiento)
            return "Las pasadas de refinamiento deben ser positivas";
        if (!cantidad_centroides || !muestra_centroides || !iteraciones_centroides || !ejemplares_por_centro)
            return "La configuración de centroides debe ser positiva";
        if (!puntos_entrada)
            return "La cantidad de puntos de entrada debe ser positiva";
        if (!puntos_respaldo)
            return "La cantidad de puntos de respaldo debe ser positiva";
        if (!(alfa > 0) || !std::isfinite(alfa))
            return "Alfa debe ser finito y positivo";
        if (cantidad_proyecciones > std::numeric_limits<std::size_t>::max() / ventana_proyeccion / 2)
            return "Los parámetros de proyección son demasiado grandes";
        return {};
    }
};

using index_rfg_config_t = configuracion_rfg_t;

} // namespace usearch
} // namespace unum
