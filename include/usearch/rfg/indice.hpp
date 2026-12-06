/** Índice RFG por lotes, basado en un grafo plano de una sola capa. */
#pragma once

#include <usearch/index.hpp>
#include <usearch/rfg/configuracion.hpp>
#include <usearch/rfg/distancia.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>

namespace unum {
namespace usearch {

/** Índice estático RFG para vectores f32 con distancia L2 cuadrada. */
template <typename key_at = default_key_t> class indice_rfg_gt {
    static_assert(std::is_integral<key_at>::value, "Las claves RFG deben ser enteras");

  public:
    using key_t = key_at;
    using distance_t = distance_punned_t;
    using metric_t = metric_punned_t;

    struct add_result_t {
        std::size_t slot = 0;
        error_t error;
        explicit operator bool() const noexcept { return !error; }
        add_result_t failed(error_t message) noexcept {
            error = std::move(message);
            return std::move(*this);
        }
    };

    struct match_t {
        member_gt<key_t> member;
        distance_t distance;
    };

    struct search_result_t {
        std::vector<match_t> matches;
        std::size_t count = 0;
        std::size_t visited_members = 0;
        std::size_t computed_distances = 0;
        error_t error;

        explicit operator bool() const noexcept { return !error; }
        std::size_t size() const noexcept { return count; }
        bool empty() const noexcept { return !count; }
        match_t const& operator[](std::size_t i) const noexcept { return matches[i]; }
        match_t const& front() const noexcept { return matches.front(); }
        match_t const& back() const noexcept { return matches.back(); }
        search_result_t failed(error_t message) noexcept {
            error = std::move(message);
            return std::move(*this);
        }
    };

    struct state_result_t {
        indice_rfg_gt index;
        error_t error;
        explicit operator bool() const noexcept { return !error; }
        state_result_t failed(error_t message) noexcept {
            error = std::move(message);
            return std::move(*this);
        }
        operator indice_rfg_gt&&() && {
            if (error)
                usearch_raise_runtime_error(error.what());
            return std::move(index);
        }
    };

  private:
    struct candidato_rfg_t {
        distance_t distancia;
        std::uint32_t posicion;
    };

    struct orden_candidato_rfg_t {
        bool operator()(candidato_rfg_t const& a, candidato_rfg_t const& b) const noexcept {
            return a.distancia < b.distancia || (a.distancia == b.distancia && a.posicion < b.posicion);
        }
    };

    struct orden_cercano_rfg_t {
        bool operator()(candidato_rfg_t const& a, candidato_rfg_t const& b) const noexcept {
            return orden_candidato_rfg_t{}(b, a);
        }
    };

    struct contexto_busqueda_t {
        std::mutex mutex;
        std::vector<std::uint32_t> visitado_token;
        std::uint32_t generacion_token = 0;
        std::vector<candidato_rfg_t> candidatos_entrada;
        std::vector<candidato_rfg_t> frontera;
        std::vector<candidato_rfg_t> mejores;
    };

    metric_t metrica_;
    configuracion_rfg_t configuracion_;
    index_limits_t limites_{unreserved};
    std::vector<f32_t> vectores_;
    std::vector<key_t> claves_;
    std::unordered_map<key_t, std::uint32_t> posicion_por_clave_;
    std::vector<std::size_t> desplazamientos_;
    std::vector<std::uint32_t> vecinos_;
    std::vector<std::uint32_t> puntos_entrada_;
    std::vector<f32_t> centroides_;
    std::vector<std::uint32_t> representantes_centroides_;
    std::vector<std::unique_ptr<contexto_busqueda_t>> contextos_busqueda_;
    mutable std::mutex mutex_insercion_;
    bool construido_ = false;

    distance_t distancia_(f32_t const* primero, f32_t const* segundo) const noexcept {
        return distancia_l2_cuadrada(metrica_, primero, segundo);
    }

    distance_t distancia_(std::uint32_t primero, std::uint32_t segundo) const noexcept {
        std::size_t const cantidad_dimensiones = metrica_.dimensions();
        return distancia_(vectores_.data() + static_cast<std::size_t>(primero) * cantidad_dimensiones,
                          vectores_.data() + static_cast<std::size_t>(segundo) * cantidad_dimensiones);
    }

    template <typename funcion_t>
    static void paralelizar_(executor_stl_t& ejecutor, std::size_t tareas, funcion_t&& funcion) {
        std::atomic_bool fallo{false};
        std::exception_ptr excepcion;
        std::mutex mutex_excepcion;
        ejecutor.fixed(tareas, [&](std::size_t hilo, std::size_t tarea) {
            if (fallo.load(std::memory_order_relaxed))
                return;
            try {
                funcion(hilo, tarea);
            }
            catch (...) {
                std::lock_guard<std::mutex> bloqueo(mutex_excepcion);
                if (!excepcion)
                    excepcion = std::current_exception();
                fallo.store(true, std::memory_order_relaxed);
            }
        });
        if (excepcion)
            std::rethrow_exception(excepcion);
    }

    void limpiar_grafo_() noexcept {
        std::vector<std::size_t>().swap(desplazamientos_);
        std::vector<std::uint32_t>().swap(vecinos_);
        std::vector<std::uint32_t>().swap(puntos_entrada_);
        std::vector<f32_t>().swap(centroides_);
        std::vector<std::uint32_t>().swap(representantes_centroides_);
        std::vector<std::unique_ptr<contexto_busqueda_t>>().swap(contextos_busqueda_);
        construido_ = false;
    }

  public:
    indice_rfg_gt() = default;
    indice_rfg_gt(indice_rfg_gt&& other) noexcept
        : metrica_(other.metrica_), configuracion_(other.configuracion_), limites_(other.limites_),
          vectores_(std::move(other.vectores_)),
          claves_(std::move(other.claves_)), posicion_por_clave_(std::move(other.posicion_por_clave_)),
          desplazamientos_(std::move(other.desplazamientos_)), vecinos_(std::move(other.vecinos_)),
          puntos_entrada_(std::move(other.puntos_entrada_)), centroides_(std::move(other.centroides_)),
          representantes_centroides_(std::move(other.representantes_centroides_)),
          contextos_busqueda_(std::move(other.contextos_busqueda_)),
          construido_(exchange(other.construido_, false)) {}
    indice_rfg_gt& operator=(indice_rfg_gt&& other) noexcept {
        if (this == &other)
            return *this;
        metrica_ = other.metrica_;
        configuracion_ = other.configuracion_;
        limites_ = other.limites_;
        vectores_ = std::move(other.vectores_);
        claves_ = std::move(other.claves_);
        posicion_por_clave_ = std::move(other.posicion_por_clave_);
        desplazamientos_ = std::move(other.desplazamientos_);
        vecinos_ = std::move(other.vecinos_);
        puntos_entrada_ = std::move(other.puntos_entrada_);
        centroides_ = std::move(other.centroides_);
        representantes_centroides_ = std::move(other.representantes_centroides_);
        contextos_busqueda_ = std::move(other.contextos_busqueda_);
        construido_ = exchange(other.construido_, false);
        return *this;
    }
    indice_rfg_gt(indice_rfg_gt const&) = delete;
    indice_rfg_gt& operator=(indice_rfg_gt const&) = delete;

    static state_result_t make(metric_t metric, configuracion_rfg_t configuracion = {},
                               index_limits_t limits = index_limits_t{}) {
        state_result_t result;
        if (metric.missing())
            return result.failed("La métrica RFG no está inicializada");
        if (!metric.dimensions())
            return result.failed("Las dimensiones RFG deben ser positivas");
        if (metric.metric_kind() != metric_kind_t::l2sq_k || metric.scalar_kind() != scalar_kind_t::f32_k)
            return result.failed("RFG solo admite vectores f32 con distancia L2 cuadrada");
        error_t error_configuracion = configuracion.validar();
        if (error_configuracion)
            return result.failed(std::move(error_configuracion));

        result.index.metrica_ = metric;
        result.index.configuracion_ = configuracion;
        result.index.limites_ = limits.with_thread_defaults();
        if (!result.index.try_reserve(limits))
            return result.failed("No se pudo reservar memoria para el índice RFG");
        return result;
    }

    explicit operator bool() const noexcept { return bool(metrica_); }
    std::size_t size() const noexcept { return claves_.size(); }
    std::size_t dimensiones() const noexcept { return metrica_.dimensions(); }
    std::size_t dimensions() const noexcept { return dimensiones(); }
    double average_degree() const noexcept {
        return desplazamientos_.empty() || !size() ? 0.0 : static_cast<double>(vecinos_.size()) / size();
    }
    std::size_t expansion_search() const noexcept { return configuracion_.expansion_busqueda; }
    void change_expansion_search(std::size_t expansion) noexcept {
        if (expansion)
            configuracion_.expansion_busqueda = expansion;
    }
    configuracion_rfg_t const& config() const noexcept { return configuracion_; }
    metric_t const& metric() const noexcept { return metrica_; }

    bool try_reserve(index_limits_t limits) noexcept {
        limits = limits.with_thread_defaults();
        if (limits.members > std::numeric_limits<std::uint32_t>::max())
            return false;
        checked_size_result_t scalar_count = checked_mul(limits.members, dimensions());
        if (!scalar_count)
            return false;
        try {
            vectores_.reserve(scalar_count.value);
            claves_.reserve(limits.members);
            posicion_por_clave_.reserve(limits.members);
        }
        catch (std::bad_alloc const&) {
            return false;
        }
        limites_.members = (std::max)(limites_.members, limits.members);
        limites_.threads_add = limits.threads_add;
        limites_.threads_search = limits.threads_search;
        return true;
    }

    void reserve(index_limits_t limits) {
        if (!try_reserve(limits))
            usearch_raise_runtime_error("No se pudo reservar memoria para el índice RFG");
    }

    add_result_t add(key_t key, f32_t const* vector, std::size_t = any_thread()) {
        if (!vector)
            return add_result_t{}.failed("El vector RFG es nulo");
        std::lock_guard<std::mutex> lock(mutex_insercion_);
        if (posicion_por_clave_.find(key) != posicion_por_clave_.end())
            return add_result_t{}.failed("Las claves duplicadas no se permiten en RFG");
        if (claves_.size() >= std::numeric_limits<std::uint32_t>::max())
            return add_result_t{}.failed("RFG admite como máximo UINT32_MAX elementos");

        if (claves_.size() == vectores_.capacity() / dimensions()) {
            std::size_t const next_capacity = claves_.empty() ? 64 : claves_.size() * 2;
            if (!try_reserve(index_limits_t{next_capacity, limites_.threads_add}))
                return add_result_t{}.failed("No se pudo ampliar el almacenamiento RFG");
        }

        std::uint32_t const slot = static_cast<std::uint32_t>(claves_.size());
        try {
            posicion_por_clave_.emplace(key, slot);
            vectores_.insert(vectores_.end(), vector, vector + dimensions());
            claves_.push_back(key);
        }
        catch (std::bad_alloc const&) {
            posicion_por_clave_.erase(key);
            return add_result_t{}.failed("Memoria insuficiente al agregar un vector RFG");
        }
        limpiar_grafo_();
        return add_result_t{slot, {}};
    }

    /** Construye el grafo después de insertar el lote completo. */
    error_t build(std::function<void(char const*, std::size_t, std::size_t)> progreso = {});
    void construir_centroides_(std::mt19937& generador);

    search_result_t search(f32_t const* query, std::size_t wanted, std::size_t thread = any_thread(),
                           bool exact = false) const;
    /** Reutiliza el vector de salida; el llamador debe reservar al menos `wanted` resultados. */
    search_result_t& search_into(f32_t const* query, std::size_t wanted, search_result_t& salida,
                                 std::size_t thread = any_thread(), bool exact = false) const;

    std::size_t memory_usage() const noexcept {
        std::size_t result = vectores_.capacity() * sizeof(f32_t) + claves_.capacity() * sizeof(key_t) +
                             desplazamientos_.capacity() * sizeof(std::size_t) +
                             vecinos_.capacity() * sizeof(std::uint32_t) +
                             puntos_entrada_.capacity() * sizeof(std::uint32_t) +
                             centroides_.capacity() * sizeof(f32_t) +
                             representantes_centroides_.capacity() * sizeof(std::uint32_t) +
                             posicion_por_clave_.bucket_count() * sizeof(void*) +
                             posicion_por_clave_.size() * (sizeof(key_t) + sizeof(std::uint32_t) + 2 * sizeof(void*));
        for (auto const& context : contextos_busqueda_)
            result += context->visitado_token.capacity() * sizeof(std::uint32_t) +
                      (context->candidatos_entrada.capacity() + context->frontera.capacity() +
                       context->mejores.capacity()) *
                          sizeof(candidato_rfg_t);
        return result;
    }

    static constexpr std::size_t any_thread() { return (std::numeric_limits<std::size_t>::max)(); }
};

template <typename key_at = default_key_t> using index_rfg_gt = indice_rfg_gt<key_at>;
using index_rfg_t = indice_rfg_gt<>;

} // namespace usearch
} // namespace unum

#include <usearch/rfg/construccion.hpp>
#include <usearch/rfg/busqueda.hpp>
#include <usearch/rfg/enrutamiento.hpp>
