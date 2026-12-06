/**
 * @file test_rfg.cpp
 * @brief Pruebas unitarias en español para el índice RFG (Refined Flat Graph) integrado en USearch.
 */

#include <atomic>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <vector>

#include <usearch/index_rfg.hpp>

using namespace unum::usearch;

int main() {
    constexpr std::size_t cantidad = 48;
    constexpr std::size_t dimensiones = 8;
    metric_punned_t metrica(dimensiones, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    configuracion_rfg_t configuracion;
    configuracion.conectividad = 8;
    configuracion.candidatos_maximos = 16;
    configuracion.expansion_busqueda = cantidad;
    configuracion.cantidad_proyecciones = 4;
    configuracion.ventana_proyeccion = 2;
    configuracion.pasadas_refinamiento = 1;
    configuracion.puntos_entrada = 4;

    auto creado = index_rfg_t::make(metrica, configuracion, index_limits_t{cantidad, 4});
    if (!creado) {
        std::fprintf(stderr, "Fallo al crear RFG: %s\n", creado.error.what());
        creado.error.release();
        return 1;
    }
    index_rfg_t indice = std::move(creado.index);
    std::vector<std::vector<float>> vectores(cantidad, std::vector<float>(dimensiones));
    for (std::size_t i = 0; i < cantidad; ++i)
        for (std::size_t d = 0; d < dimensiones; ++d)
            vectores[i][d] = static_cast<float>((i * (d + 3) + d * d) % 29);

    auto antes_de_construir = indice.search(vectores[0].data(), 3);
    if (antes_de_construir) {
        std::fprintf(stderr, "La búsqueda en RFG tuvo éxito inesperadamente antes de construir el índice\n");
        return 1;
    }
    antes_de_construir.error.release();

    for (std::size_t i = 0; i < cantidad; ++i) {
        auto agregado = indice.add(i, vectores[i].data());
        if (!agregado) {
            std::fprintf(stderr, "Fallo al agregar vector RFG en la fila %zu\n", i);
            agregado.error.release();
            return 1;
        }
    }
    auto duplicado = indice.add(0, vectores[0].data());
    if (duplicado) {
        std::fprintf(stderr, "RFG aceptó una clave duplicada incorrectamente\n");
        return 1;
    }
    duplicado.error.release();

    error_t error_construccion = indice.build();
    if (error_construccion) {
        std::fprintf(stderr, "Fallo al construir RFG: %s\n", error_construccion.what());
        error_construccion.release();
        return 1;
    }
    if (indice.size() != cantidad)
        return 1;

    auto aproximado = indice.search(vectores[13].data(), 5);
    if (!aproximado || aproximado.size() != 5 || aproximado.computed_distances < cantidad) {
        std::fprintf(stderr, "La búsqueda aproximada en RFG devolvió un resultado inválido\n");
        if (aproximado.error)
            aproximado.error.release();
        return 1;
    }
    for (std::size_t i = 1; i < aproximado.size(); ++i)
        if (aproximado[i - 1].distance > aproximado[i].distance)
            return 1;

    index_rfg_t::search_result_t reutilizable;
    reutilizable.matches.reserve(5);
    std::size_t capacidad_resultados = reutilizable.matches.capacity();
    indice.search_into(vectores[13].data(), 5, reutilizable);
    if (!reutilizable || reutilizable.size() != 5 || reutilizable.matches.capacity() != capacidad_resultados)
        return 1;
    indice.search_into(vectores[14].data(), 5, reutilizable);
    if (!reutilizable || reutilizable.size() != 5 || reutilizable.matches.capacity() != capacidad_resultados)
        return 1;

    auto exacto = indice.search(vectores[13].data(), cantidad, index_rfg_t::any_thread(), true);
    if (!exacto || exacto.size() != cantidad || exacto[0].member.key != 13) {
        std::fprintf(stderr, "La búsqueda exacta en RFG devolvió un resultado inválido\n");
        if (exacto.error)
            exacto.error.release();
        return 1;
    }
    for (std::size_t i = 1; i < exacto.size(); ++i)
        if (exacto[i - 1].distance > exacto[i].distance)
            return 1;

    std::atomic_bool fallo_busqueda_concurrente{false};
    std::vector<std::thread> hilos_busqueda;
    for (std::size_t hilo = 0; hilo < 4; ++hilo)
        hilos_busqueda.emplace_back([&, hilo] {
            for (std::size_t consulta = 0; consulta < 16; ++consulta) {
                auto resultado = indice.search(vectores[(consulta * 7) % cantidad].data(), 3, hilo);
                if (!resultado) {
                    fallo_busqueda_concurrente.store(true, std::memory_order_relaxed);
                    resultado.error.release();
                }
                else if (resultado.size() != 3)
                    fallo_busqueda_concurrente.store(true, std::memory_order_relaxed);
            }
        });
    for (std::thread& hilo : hilos_busqueda)
        hilo.join();
    if (fallo_busqueda_concurrente.load(std::memory_order_relaxed))
        return 1;

    std::vector<float> nuevo_vector(dimensiones, 1.5f);
    auto resultado_agregado = indice.add(cantidad, nuevo_vector.data());
    if (!resultado_agregado) {
        resultado_agregado.error.release();
        return 1;
    }
    auto obsoleto = indice.search(nuevo_vector.data(), 1);
    if (obsoleto) {
        std::fprintf(stderr, "La búsqueda en RFG tuvo éxito inesperadamente tras invalidar el grafo\n");
        return 1;
    }
    obsoleto.error.release();
    error_construccion = indice.build();
    if (error_construccion) {
        std::fprintf(stderr, "Fallo al reconstruir RFG: %s\n", error_construccion.what());
        error_construccion.release();
        return 1;
    }
    auto reconstruido = indice.search(nuevo_vector.data(), 1);
    if (!reconstruido || reconstruido[0].member.key != cantidad) {
        std::fprintf(stderr, "La reconstrucción de RFG devolvió un vecino cercano inválido\n");
        if (reconstruido.error)
            reconstruido.error.release();
        return 1;
    }

    metric_punned_t no_soportada(dimensiones, metric_kind_t::cos_k, scalar_kind_t::f32_k);
    auto metrica_rechazada = index_rfg_t::make(no_soportada, configuracion);
    if (metrica_rechazada) {
        std::fprintf(stderr, "RFG aceptó una métrica no soportada incorrectamente\n");
        return 1;
    }
    metrica_rechazada.error.release();
    return 0;
}
