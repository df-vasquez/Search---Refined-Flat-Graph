#pragma once

#include <usearch/rfg/indice.hpp>

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace unum {
namespace usearch {

template <typename key_at>
void indice_rfg_gt<key_at>::construir_centroides_(std::mt19937& generador) {
    std::size_t const cantidad_centroides = (std::min)(configuracion_.cantidad_centroides, size());
    std::size_t const cantidad_muestra =
        (std::min)(size(), (std::max)(cantidad_centroides, configuracion_.muestra_centroides));
    std::size_t const cantidad_dimensiones = dimensiones();
    checked_size_result_t total_centroides = checked_mul(cantidad_centroides, cantidad_dimensiones);
    if (!total_centroides)
        throw std::bad_alloc();
    checked_size_result_t total_representantes =
        checked_mul(cantidad_centroides, configuracion_.ejemplares_por_centro);
    if (!total_representantes)
        throw std::bad_alloc();

    std::vector<std::uint32_t> muestra(size());
    std::iota(muestra.begin(), muestra.end(), 0);
    std::shuffle(muestra.begin(), muestra.end(), generador);
    muestra.resize(cantidad_muestra);

    centroides_.resize(total_centroides.value);
    representantes_centroides_.resize(total_representantes.value);
    for (std::size_t centro = 0; centro < cantidad_centroides; ++centro) {
        std::uint32_t const punto = muestra[centro * cantidad_muestra / cantidad_centroides];
        std::fill_n(representantes_centroides_.data() +
                        centro * configuracion_.ejemplares_por_centro,
                    configuracion_.ejemplares_por_centro, punto);
        std::copy_n(vectores_.data() + static_cast<std::size_t>(punto) * cantidad_dimensiones,
                    cantidad_dimensiones, centroides_.data() + centro * cantidad_dimensiones);
    }

    std::vector<f32_t> sumas(total_centroides.value);
    std::vector<std::size_t> cantidades(cantidad_centroides);
    for (std::size_t iteracion = 0; iteracion < configuracion_.iteraciones_centroides; ++iteracion) {
        std::fill(sumas.begin(), sumas.end(), 0);
        std::fill(cantidades.begin(), cantidades.end(), 0);
        for (std::uint32_t punto : muestra) {
            f32_t const* vector = vectores_.data() + static_cast<std::size_t>(punto) * cantidad_dimensiones;
            std::size_t centro_cercano = 0;
            distance_t distancia_cercana = std::numeric_limits<distance_t>::max();
            for (std::size_t centro = 0; centro < cantidad_centroides; ++centro) {
                distance_t const distancia =
                    distancia_(vector, centroides_.data() + centro * cantidad_dimensiones);
                if (distancia < distancia_cercana) {
                    distancia_cercana = distancia;
                    centro_cercano = centro;
                }
            }
            ++cantidades[centro_cercano];
            f32_t* suma = sumas.data() + centro_cercano * cantidad_dimensiones;
            for (std::size_t dimension = 0; dimension < cantidad_dimensiones; ++dimension)
                suma[dimension] += vector[dimension];
        }
        for (std::size_t centro = 0; centro < cantidad_centroides; ++centro) {
            if (!cantidades[centro])
                continue;
            f32_t* centroide = centroides_.data() + centro * cantidad_dimensiones;
            f32_t const* suma = sumas.data() + centro * cantidad_dimensiones;
            f32_t const cantidad = static_cast<f32_t>(cantidades[centro]);
            for (std::size_t dimension = 0; dimension < cantidad_dimensiones; ++dimension)
                centroide[dimension] = suma[dimension] / cantidad;
        }
    }

    std::vector<distance_t> mejores_distancias(total_representantes.value,
                                                std::numeric_limits<distance_t>::max());
    for (std::uint32_t punto : muestra) {
        f32_t const* vector = vectores_.data() + static_cast<std::size_t>(punto) * cantidad_dimensiones;
        std::size_t centro_cercano = 0;
        distance_t distancia_cercana = std::numeric_limits<distance_t>::max();
        for (std::size_t centro = 0; centro < cantidad_centroides; ++centro) {
            distance_t const distancia =
                distancia_(vector, centroides_.data() + centro * cantidad_dimensiones);
            if (distancia < distancia_cercana) {
                distancia_cercana = distancia;
                centro_cercano = centro;
            }
        }
        std::size_t const inicio = centro_cercano * configuracion_.ejemplares_por_centro;
        std::size_t posicion = configuracion_.ejemplares_por_centro - 1;
        if (distancia_cercana >= mejores_distancias[inicio + posicion])
            continue;
        while (posicion > 0 && distancia_cercana < mejores_distancias[inicio + posicion - 1]) {
            mejores_distancias[inicio + posicion] = mejores_distancias[inicio + posicion - 1];
            representantes_centroides_[inicio + posicion] = representantes_centroides_[inicio + posicion - 1];
            --posicion;
        }
        mejores_distancias[inicio + posicion] = distancia_cercana;
        representantes_centroides_[inicio + posicion] = punto;
    }
}

} // namespace usearch
} // namespace unum
