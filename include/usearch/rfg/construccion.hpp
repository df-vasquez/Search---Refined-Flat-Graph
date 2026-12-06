#pragma once

#include <usearch/rfg/indice.hpp>

namespace unum {
namespace usearch {

template <typename key_at>
error_t indice_rfg_gt<key_at>::build(std::function<void(char const*, std::size_t, std::size_t)> progreso) {
    limpiar_grafo_();
    std::size_t const cantidad = size();
    if (!cantidad)
        return "No se puede construir un índice RFG vacío";
    if (cantidad > std::numeric_limits<std::uint32_t>::max())
        return "RFG admite como máximo UINT32_MAX elementos";

    std::size_t const hilos = (std::max<std::size_t>)(1, limites_.threads_add);
    executor_stl_t ejecutor(hilos);
    std::mt19937 generador(configuracion_.semilla);
    std::normal_distribution<f32_t> normal(0, 1);
    try {
        std::vector<std::vector<std::uint32_t>> adyacencia(cantidad);
        std::size_t const capacidad_semilla =
            configuracion_.cantidad_proyecciones * configuracion_.ventana_proyeccion * 2;
        for (auto& lista : adyacencia)
            lista.reserve(capacidad_semilla);
        std::vector<f32_t> proyeccion(dimensiones());
        std::vector<std::pair<f64_t, std::uint32_t>> proyectados(cantidad);

        for (std::size_t p = 0; p < configuracion_.cantidad_proyecciones; ++p) {
            for (f32_t& peso : proyeccion)
                peso = normal(generador);
            paralelizar_(ejecutor, cantidad, [&](std::size_t, std::size_t i) {
                f64_t valor = 0;
                f32_t const* vector = vectores_.data() + i * dimensiones();
                for (std::size_t d = 0; d < dimensiones(); ++d)
                    valor += static_cast<f64_t>(vector[d]) * proyeccion[d];
                proyectados[i] = {valor, static_cast<std::uint32_t>(i)};
            });
            std::sort(proyectados.begin(), proyectados.end());
            for (std::size_t i = 0; i < cantidad; ++i) {
                std::uint32_t const posicion = proyectados[i].second;
                for (std::size_t desfase = 1; desfase <= configuracion_.ventana_proyeccion; ++desfase) {
                    if (i >= desfase)
                        adyacencia[posicion].push_back(proyectados[i - desfase].second);
                    if (i + desfase < cantidad)
                        adyacencia[posicion].push_back(proyectados[i + desfase].second);
                }
            }
            if (progreso)
                progreso("proyecciones", p + 1, configuracion_.cantidad_proyecciones);
        }

        auto podar_candidatos = [&](std::size_t posicion, std::vector<std::uint32_t>& candidatos,
                                    std::size_t limite) {
            std::sort(candidatos.begin(), candidatos.end());
            candidatos.erase(std::remove(candidatos.begin(), candidatos.end(),
                                          static_cast<std::uint32_t>(posicion)), candidatos.end());
            candidatos.erase(std::unique(candidatos.begin(), candidatos.end()), candidatos.end());
            if (candidatos.size() <= limite) {
                if (candidatos.capacity() > limite) {
                    std::vector<std::uint32_t> compactados(candidatos.begin(), candidatos.end());
                    candidatos.swap(compactados);
                }
                return;
            }
            std::vector<candidato_rfg_t> candidatos_ordenados;
            candidatos_ordenados.reserve(candidatos.size());
            for (std::uint32_t candidato : candidatos)
                candidatos_ordenados.push_back(
                    {distancia_(static_cast<std::uint32_t>(posicion), candidato), candidato});
            std::size_t const conservados = (std::min)(limite, candidatos_ordenados.size());
            std::partial_sort(candidatos_ordenados.begin(), candidatos_ordenados.begin() + conservados, candidatos_ordenados.end(), orden_candidato_rfg_t{});
            std::vector<std::uint32_t> seleccionados;
            seleccionados.reserve(conservados);
            for (std::size_t i = 0; i < conservados; ++i)
                seleccionados.push_back(candidatos_ordenados[i].posicion);
            candidatos.swap(seleccionados);
        };

        paralelizar_(ejecutor, cantidad, [&](std::size_t, std::size_t i) {
            podar_candidatos(i, adyacencia[i], configuracion_.candidatos_maximos);
        });
        if (progreso)
            progreso("poda inicial", 1, 1);

        for (std::size_t pasada = 0; pasada < configuracion_.pasadas_refinamiento; ++pasada) {
            std::vector<std::vector<std::uint32_t>> inversa(cantidad);
            for (std::size_t i = 0; i < cantidad; ++i)
                for (std::uint32_t vecino : adyacencia[i])
                    inversa[vecino].push_back(static_cast<std::uint32_t>(i));

            std::vector<std::vector<std::uint32_t>> refinados(cantidad);
            paralelizar_(ejecutor, cantidad, [&](std::size_t, std::size_t i) {
                std::vector<std::uint32_t> frontera = adyacencia[i];
                frontera.insert(frontera.end(), inversa[i].begin(), inversa[i].end());
                podar_candidatos(i, frontera, configuracion_.candidatos_maximos);
                std::vector<std::uint32_t> grupo = frontera;
                for (std::uint32_t vecino : frontera) {
                    for (std::uint32_t candidato : adyacencia[vecino])
                        if (candidato != i)
                            grupo.push_back(candidato);
                    for (std::uint32_t candidato : inversa[vecino])
                        if (candidato != i)
                            grupo.push_back(candidato);
                }
                podar_candidatos(i, grupo, configuracion_.candidatos_maximos);
                refinados[i] = std::move(grupo);
            });
            adyacencia = std::move(refinados);
            if (progreso)
                progreso("refinamiento", pasada + 1, configuracion_.pasadas_refinamiento);
        }

        std::vector<std::vector<std::uint32_t>> adyacencia_podada(cantidad);
        paralelizar_(ejecutor, cantidad, [&](std::size_t, std::size_t i) {
            auto& candidatos = adyacencia[i];
            std::sort(candidatos.begin(), candidatos.end(), [&](std::uint32_t primero, std::uint32_t segundo) {
                distance_t const distancia_primero = distancia_(static_cast<std::uint32_t>(i), primero);
                distance_t const distancia_segundo = distancia_(static_cast<std::uint32_t>(i), segundo);
                return distancia_primero < distancia_segundo ||
                       (distancia_primero == distancia_segundo && primero < segundo);
            });
            std::vector<std::uint32_t> seleccionados;
            seleccionados.reserve(configuracion_.conectividad);
            for (std::uint32_t candidato : candidatos) {
                distance_t const distancia_nodo = distancia_(static_cast<std::uint32_t>(i), candidato);
                bool conservar = true;
                for (std::uint32_t elegido : seleccionados)
                    if (distancia_(candidato, elegido) < configuracion_.alfa * distancia_nodo) {
                        conservar = false;
                        break;
                    }
                if (conservar) {
                    seleccionados.push_back(candidato);
                    if (seleccionados.size() == configuracion_.conectividad)
                        break;
                }
            }
            if (seleccionados.size() < configuracion_.conectividad / 2) {
                for (std::uint32_t candidato : candidatos) {
                    if (std::find(seleccionados.begin(), seleccionados.end(), candidato) == seleccionados.end())
                        seleccionados.push_back(candidato);
                    if (seleccionados.size() == configuracion_.conectividad)
                        break;
                }
            }
            adyacencia_podada[i] = std::move(seleccionados);
        });
        if (progreso)
            progreso("poda robusta", 1, 1);

        for (std::size_t i = 0; i < cantidad; ++i)
            for (std::uint32_t vecino : adyacencia_podada[i])
                if (adyacencia_podada[vecino].size() < configuracion_.conectividad + 12 &&
                    std::find(adyacencia_podada[vecino].begin(), adyacencia_podada[vecino].end(),
                              static_cast<std::uint32_t>(i)) == adyacencia_podada[vecino].end())
                    adyacencia_podada[vecino].push_back(static_cast<std::uint32_t>(i));

        desplazamientos_.assign(cantidad + 1, 0);
        for (std::size_t i = 0; i < cantidad; ++i)
            desplazamientos_[i + 1] = desplazamientos_[i] + adyacencia_podada[i].size();
        vecinos_.resize(desplazamientos_[cantidad]);
        for (std::size_t i = 0; i < cantidad; ++i)
            std::copy(adyacencia_podada[i].begin(), adyacencia_podada[i].end(),
                      vecinos_.begin() + desplazamientos_[i]);

        std::size_t const tamano_muestra = (std::min<std::size_t>)(cantidad, 32);
        std::vector<std::uint32_t> muestra;
        muestra.reserve(tamano_muestra);
        std::uniform_int_distribution<std::uint32_t> elegir(0, static_cast<std::uint32_t>(cantidad - 1));
        while (muestra.size() < tamano_muestra) {
            std::uint32_t const candidato = elegir(generador);
            if (std::find(muestra.begin(), muestra.end(), candidato) == muestra.end())
                muestra.push_back(candidato);
        }
        puntos_entrada_ = std::move(muestra);
        construir_centroides_(generador);

        contextos_busqueda_.clear();
        std::size_t const cantidad_contextos = (std::max<std::size_t>)(1, limites_.threads_search);
        contextos_busqueda_.reserve(cantidad_contextos);
        for (std::size_t i = 0; i < cantidad_contextos; ++i) {
            std::unique_ptr<contexto_busqueda_t> contexto(new contexto_busqueda_t);
            contexto->visitado_token.resize(cantidad, 0);
            contexto->candidatos_entrada.reserve(puntos_entrada_.size() + centroides_.size() / dimensiones());
            contexto->frontera.reserve((std::min)(cantidad, configuracion_.expansion_busqueda));
            contexto->mejores.reserve((std::min)(cantidad, configuracion_.expansion_busqueda));
            contextos_busqueda_.push_back(std::move(contexto));
        }
        construido_ = true;
        if (progreso)
            progreso("finalización", 1, 1);
        return {};
    }
    catch (std::bad_alloc const&) {
        limpiar_grafo_();
        return "Memoria insuficiente al construir el índice RFG";
    }

}

} // namespace usearch
} // namespace unum
