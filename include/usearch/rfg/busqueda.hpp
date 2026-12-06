#pragma once

#include <usearch/rfg/indice.hpp>

namespace unum {
namespace usearch {

template <typename key_at>
typename indice_rfg_gt<key_at>::search_result_t indice_rfg_gt<key_at>::search(
    f32_t const* consulta, std::size_t cantidad_solicitada, std::size_t hilo, bool exacta) const {
    search_result_t resultado;
    resultado.matches.reserve((std::min)(cantidad_solicitada, size()));
    search_into(consulta, cantidad_solicitada, resultado, hilo, exacta);
    return resultado;
}

template <typename key_at>
typename indice_rfg_gt<key_at>::search_result_t& indice_rfg_gt<key_at>::search_into(
    f32_t const* consulta, std::size_t cantidad_solicitada, search_result_t& resultado, std::size_t hilo, bool exacta) const {
    resultado.matches.clear();
    resultado.count = 0;
    resultado.visited_members = 0;
    resultado.computed_distances = 0;
    resultado.error.release();
    if (!consulta)
        resultado.error = "El puntero de consulta RFG es nulo";
    if (resultado.error)
        return resultado;
    if (!construido_)
        resultado.error = "El grafo RFG no está construido";
    if (resultado.error)
        return resultado;
    if (!cantidad_solicitada || !size())
        return resultado;

    contexto_busqueda_t* contexto = nullptr;
    std::unique_lock<std::mutex> bloqueo_contexto;
    if (hilo == any_thread()) {
        for (auto const& candidato : contextos_busqueda_) {
            std::unique_lock<std::mutex> bloqueo_candidato(candidato->mutex, std::try_to_lock);
            if (bloqueo_candidato.owns_lock()) {
                contexto = candidato.get();
                bloqueo_contexto = std::move(bloqueo_candidato);
                break;
            }
        }
        if (!contexto)
            resultado.error = "Todos los contextos de búsqueda RFG están ocupados";
    }
    else {
        if (hilo >= contextos_busqueda_.size())
            resultado.error = "El hilo de búsqueda RFG está fuera de rango";
        else {
            contexto = contextos_busqueda_[hilo].get();
            bloqueo_contexto = std::unique_lock<std::mutex>(contexto->mutex, std::try_to_lock);
            if (!bloqueo_contexto.owns_lock())
                resultado.error = "El contexto de búsqueda RFG ya está ocupado";
        }
    }
    if (resultado.error)
        return resultado;

    try {
        std::size_t const cantidad_requerida = (std::min)(cantidad_solicitada, size());
        std::size_t const expansion =
            exacta ? cantidad_requerida : (std::min)(size(), (std::max)(cantidad_requerida, configuracion_.expansion_busqueda));
        contexto->frontera.clear();
        contexto->mejores.clear();
        contexto->candidatos_entrada.clear();
        if (++contexto->generacion_token == 0) {
            std::fill(contexto->visitado_token.begin(), contexto->visitado_token.end(), 0);
            contexto->generacion_token = 1;
        }

        auto ofrecer = [&](std::uint32_t posicion, distance_t distancia, bool distancia_contada = false) {
            if (contexto->visitado_token[posicion] == contexto->generacion_token)
                return;
            contexto->visitado_token[posicion] = contexto->generacion_token;
            if (!distancia_contada)
                ++resultado.computed_distances;
            candidato_rfg_t const candidato{distancia, posicion};
            if (contexto->mejores.size() < expansion || orden_candidato_rfg_t{}(candidato, contexto->mejores.front())) {
                if (!exacta) {
                    contexto->frontera.push_back(candidato);
                    std::push_heap(contexto->frontera.begin(), contexto->frontera.end(),
                                   orden_cercano_rfg_t{});
                }
                contexto->mejores.push_back(candidato);
                std::push_heap(contexto->mejores.begin(), contexto->mejores.end(), orden_candidato_rfg_t{});
                if (contexto->mejores.size() > expansion) {
                    std::pop_heap(contexto->mejores.begin(), contexto->mejores.end(), orden_candidato_rfg_t{});
                    contexto->mejores.pop_back();
                }
            }
        };

        if (exacta) {
            for (std::size_t i = 0; i < size(); ++i)
                ofrecer(static_cast<std::uint32_t>(i),
                        distancia_(consulta, vectores_.data() + i * dimensiones()));
            resultado.visited_members = size();
        }
        else {
            std::size_t const cantidad_centroides = centroides_.size() / dimensiones();
            for (std::size_t centro = 0; centro < cantidad_centroides; ++centro)
                contexto->candidatos_entrada.push_back(
                    {distancia_(consulta, centroides_.data() + centro * dimensiones()),
                     static_cast<std::uint32_t>(centro)});
            resultado.computed_distances += cantidad_centroides;
            std::size_t const entradas_centroides =
                (std::min)(cantidad_centroides, configuracion_.puntos_entrada);
            auto const fin_centroides = contexto->candidatos_entrada.begin() + entradas_centroides;
            if (entradas_centroides < cantidad_centroides)
                std::nth_element(contexto->candidatos_entrada.begin(), fin_centroides,
                                 contexto->candidatos_entrada.end(), orden_candidato_rfg_t{});
            std::sort(contexto->candidatos_entrada.begin(), fin_centroides, orden_candidato_rfg_t{});
            for (std::size_t i = 0; i < entradas_centroides; ++i) {
                std::size_t const inicio =
                    static_cast<std::size_t>(contexto->candidatos_entrada[i].posicion) *
                    configuracion_.ejemplares_por_centro;
                for (std::size_t ejemplar = 0; ejemplar < configuracion_.ejemplares_por_centro; ++ejemplar) {
                    std::uint32_t const posicion = representantes_centroides_[inicio + ejemplar];
                    if (contexto->visitado_token[posicion] == contexto->generacion_token)
                        continue;
                    f32_t const* vector_vecino =
                        vectores_.data() + static_cast<std::size_t>(posicion) * dimensiones();
                    distance_t const distancia = distancia_(consulta, vector_vecino);
                    ++resultado.computed_distances;
                    ofrecer(posicion, distancia, true);
                }
            }

            contexto->candidatos_entrada.clear();
            for (std::uint32_t posicion : puntos_entrada_)
                contexto->candidatos_entrada.push_back(
                    {distancia_(consulta, vectores_.data() + static_cast<std::size_t>(posicion) * dimensiones()),
                     posicion});
            resultado.computed_distances += puntos_entrada_.size();
            std::size_t const entradas_respaldo = (std::min)(puntos_entrada_.size(), configuracion_.puntos_respaldo);
            auto const fin_respaldo = contexto->candidatos_entrada.begin() + entradas_respaldo;
            if (entradas_respaldo < contexto->candidatos_entrada.size())
                std::nth_element(contexto->candidatos_entrada.begin(), fin_respaldo,
                                 contexto->candidatos_entrada.end(), orden_candidato_rfg_t{});
            std::sort(contexto->candidatos_entrada.begin(), fin_respaldo, orden_candidato_rfg_t{});
            for (std::size_t i = 0; i < entradas_respaldo; ++i)
                ofrecer(contexto->candidatos_entrada[i].posicion, contexto->candidatos_entrada[i].distancia, true);

            if (contexto->mejores.empty())
                return resultado;
            distance_t radio = contexto->mejores.front().distancia;
            while (!contexto->frontera.empty()) {
                std::pop_heap(contexto->frontera.begin(), contexto->frontera.end(), orden_cercano_rfg_t{});
                candidato_rfg_t const candidato = contexto->frontera.back();
                contexto->frontera.pop_back();
                ++resultado.visited_members;
                // La frontera es un min-heap: ningún elemento restante mejora el top-k.
                if (contexto->mejores.size() >= expansion && candidato.distancia > radio)
                    break;

                for (std::size_t arista = desplazamientos_[candidato.posicion];
                     arista < desplazamientos_[candidato.posicion + 1]; ++arista) {
                    std::uint32_t const vecino = vecinos_[arista];
                    if (contexto->visitado_token[vecino] == contexto->generacion_token)
                        continue;
                    f32_t const* vector_vecino =
                        vectores_.data() + static_cast<std::size_t>(vecino) * dimensiones();
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(vector_vecino, 0, 1);
                    if (arista + 4 < desplazamientos_[candidato.posicion + 1])
                        __builtin_prefetch(vecinos_.data() + arista + 4, 0, 1);
#endif
                    distance_t const distancia = distancia_(consulta, vector_vecino);
                    ofrecer(vecino, distancia);
                    if (contexto->mejores.size() == expansion)
                        radio = contexto->mejores.front().distancia;
                }
            }
        }

        std::size_t const cantidad_resultados = (std::min)(cantidad_requerida, contexto->mejores.size());
        if (resultado.matches.capacity() < cantidad_resultados) {
            resultado.error = "El buffer de salida RFG no reservó espacio suficiente";
            return resultado;
        }
        if (cantidad_resultados)
            std::partial_sort(contexto->mejores.begin(), contexto->mejores.begin() + cantidad_resultados,
                              contexto->mejores.end(),
                              orden_candidato_rfg_t{});
        for (std::size_t i = 0; i < cantidad_resultados; ++i) {
            candidato_rfg_t const& candidato = contexto->mejores[i];
            resultado.matches.push_back({{claves_[candidato.posicion], candidato.posicion}, candidato.distancia});
        }
        resultado.count = cantidad_resultados;
        return resultado;
    }
    catch (std::bad_alloc const&) {
        resultado.error = "Memoria insuficiente durante la búsqueda RFG";
        return resultado;
    }

}

} // namespace usearch
} // namespace unum
