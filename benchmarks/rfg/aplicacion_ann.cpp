#include <hdf5.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <usearch/index_dense.hpp>
#ifdef USEARCH_RFG_ENGINE
#include <usearch/index_rfg.hpp>
#endif

namespace {

using reloj_t = std::chrono::steady_clock;
using namespace unum::usearch;

#ifdef USEARCH_RFG_ENGINE
constexpr char motor[] = "RFG";
constexpr char ruta_resultados[] = "resultados_rfg.txt";
#else
constexpr char motor[] = "HNSW";
constexpr char ruta_resultados[] = "resultados_hnsw.txt";
#endif

struct datos_t {
    std::size_t cantidad = 0;
    std::size_t dimensiones = 0;
    std::size_t consultas_disponibles = 0;
    std::size_t vecinos_disponibles = 0;
    std::vector<f32_t> base;
    std::vector<f32_t> consultas;
    std::vector<std::int32_t> vecinos_reales;
};

struct opciones_t {
    std::string conjunto = "sift";
    std::string archivo;
    std::size_t consulta_id = std::numeric_limits<std::size_t>::max();
    std::size_t k = 75;
    std::size_t hilos = 0;
    std::uint32_t semilla = 42;
};

struct resultado_consulta_t {
    std::size_t id = 0;
    std::vector<std::uint32_t> ids;
    std::vector<f32_t> distancias;
    double milisegundos = 0;
    std::string error;
};

class recurso_hdf5_t {
    hid_t id_ = H5I_INVALID_HID;
    herr_t (*cerrar_)(hid_t) = nullptr;

  public:
    recurso_hdf5_t(hid_t id, herr_t (*cerrar)(hid_t)) : id_(id), cerrar_(cerrar) {}
    ~recurso_hdf5_t() {
        if (id_ >= 0)
            cerrar_(id_);
    }
    recurso_hdf5_t(recurso_hdf5_t const&) = delete;
    recurso_hdf5_t& operator=(recurso_hdf5_t const&) = delete;
    explicit operator bool() const { return id_ >= 0; }
    hid_t get() const { return id_; }
};

bool leer_matriz(hid_t archivo, char const* nombre, hid_t tipo_memoria, void* destino,
                 std::size_t& filas, std::size_t& columnas) {
    recurso_hdf5_t conjunto(H5Dopen2(archivo, nombre, H5P_DEFAULT), H5Dclose);
    if (!conjunto) {
        std::cerr << "No se pudo abrir el conjunto HDF5 '" << nombre << "'.\n";
        return false;
    }
    recurso_hdf5_t espacio(H5Dget_space(conjunto.get()), H5Sclose);
    hsize_t dimensiones[2] = {};
    if (!espacio || H5Sget_simple_extent_ndims(espacio.get()) != 2 ||
        H5Sget_simple_extent_dims(espacio.get(), dimensiones, nullptr) < 0 ||
        dimensiones[0] > std::numeric_limits<std::size_t>::max() ||
        dimensiones[1] > std::numeric_limits<std::size_t>::max()) {
        std::cerr << "Dimensiones inválidas en el conjunto HDF5 '" << nombre << "'.\n";
        return false;
    }
    filas = static_cast<std::size_t>(dimensiones[0]);
    columnas = static_cast<std::size_t>(dimensiones[1]);
    if (!filas || !columnas || filas > std::numeric_limits<std::size_t>::max() / columnas ||
        H5Dread(conjunto.get(), tipo_memoria, H5S_ALL, H5S_ALL, H5P_DEFAULT, destino) < 0) {
        std::cerr << "No se pudieron leer los datos HDF5 de '" << nombre << "'.\n";
        return false;
    }
    return true;
}

bool cargar_datos(opciones_t const& opciones, datos_t& datos) {
    std::string ruta = opciones.archivo;
    if (ruta.empty())
        ruta = opciones.conjunto == "sift" ? "sift-128-euclidean.hdf5" : "fashion-mnist-784-euclidean.hdf5";
    recurso_hdf5_t archivo(H5Fopen(ruta.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
    if (!archivo) {
        std::cerr << "No se pudo abrir '" << ruta << "'. Indica --data con el archivo HDF5 correcto.\n";
        return false;
    }

    std::size_t filas_base = 0, dim_base = 0, filas_test = 0, dim_test = 0;
    std::size_t filas_vecinos = 0, columnas_vecinos = 0;
    recurso_hdf5_t base(H5Dopen2(archivo.get(), "train", H5P_DEFAULT), H5Dclose);
    recurso_hdf5_t test(H5Dopen2(archivo.get(), "test", H5P_DEFAULT), H5Dclose);
    recurso_hdf5_t vecinos(H5Dopen2(archivo.get(), "neighbors", H5P_DEFAULT), H5Dclose);
    if (!base || !test || !vecinos) {
        std::cerr << "El HDF5 debe contener los conjuntos train, test y neighbors.\n";
        return false;
    }

    auto dimensiones_de = [](hid_t conjunto, std::size_t& filas, std::size_t& columnas) {
        recurso_hdf5_t espacio(H5Dget_space(conjunto), H5Sclose);
        hsize_t forma[2] = {};
        if (!espacio || H5Sget_simple_extent_ndims(espacio.get()) != 2 ||
            H5Sget_simple_extent_dims(espacio.get(), forma, nullptr) < 0 ||
            forma[0] > std::numeric_limits<std::size_t>::max() ||
            forma[1] > std::numeric_limits<std::size_t>::max())
            return false;
        filas = static_cast<std::size_t>(forma[0]);
        columnas = static_cast<std::size_t>(forma[1]);
        return filas && columnas && filas <= std::numeric_limits<std::size_t>::max() / columnas;
    };
    if (!dimensiones_de(base.get(), filas_base, dim_base) ||
        !dimensiones_de(test.get(), filas_test, dim_test) ||
        !dimensiones_de(vecinos.get(), filas_vecinos, columnas_vecinos) ||
        dim_base != dim_test || filas_test != filas_vecinos) {
        std::cerr << "Las dimensiones de train, test y neighbors no son compatibles.\n";
        return false;
    }
    if ((opciones.conjunto == "sift" && (filas_base != 1'000'000 || dim_base != 128)) ||
        (opciones.conjunto == "mnist" && (filas_base != 60'000 || dim_base != 784))) {
        std::cerr << "El archivo no corresponde al conjunto seleccionado: " << opciones.conjunto << ".\n";
        return false;
    }

    datos.cantidad = filas_base;
    datos.dimensiones = dim_base;
    datos.consultas_disponibles = filas_test;
    datos.vecinos_disponibles = columnas_vecinos;
    datos.base.resize(filas_base * dim_base);
    datos.consultas.resize(filas_test * dim_test);
    datos.vecinos_reales.resize(filas_vecinos * columnas_vecinos);

    std::size_t filas_leidas = 0, columnas_leidas = 0;
    if (!leer_matriz(archivo.get(), "train", H5T_NATIVE_FLOAT, datos.base.data(), filas_leidas, columnas_leidas) ||
        !leer_matriz(archivo.get(), "test", H5T_NATIVE_FLOAT, datos.consultas.data(), filas_leidas, columnas_leidas) ||
        !leer_matriz(archivo.get(), "neighbors", H5T_NATIVE_INT32, datos.vecinos_reales.data(), filas_leidas,
                     columnas_leidas))
        return false;
    for (std::int32_t id : datos.vecinos_reales)
        if (id < 0 || static_cast<std::size_t>(id) >= datos.cantidad) {
            std::cerr << "El conjunto neighbors contiene un identificador fuera de train.\n";
            return false;
        }
    return true;
}

bool leer_numero(char const* texto, std::size_t& numero) {
    if (!texto || texto[0] < '0' || texto[0] > '9')
        return false;
    errno = 0;
    char* fin = nullptr;
    unsigned long long valor = std::strtoull(texto, &fin, 10);
    if (errno || fin == texto || *fin || valor > std::numeric_limits<std::size_t>::max())
        return false;
    numero = static_cast<std::size_t>(valor);
    return true;
}

bool analizar_argumentos(int argc, char** argv, opciones_t& opciones) {
    for (int i = 1; i < argc; ++i) {
        std::string argumento(argv[i]);
        auto siguiente = [&](char const* nombre) -> char const* {
            if (i + 1 >= argc) {
                std::cerr << "Falta el valor para " << nombre << ".\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (argumento == "--help" || argumento == "-h") {
            std::cout << "Uso: " << argv[0]
                      << " [--dataset sift|mnist] [--data archivo.hdf5] [--query_id id] [--k vecinos]"
                         " [--threads hilos] [--seed semilla]\n"
                         "Sin --query_id, ejecuta 75 consultas distintas con k=75.\n";
            std::exit(0);
        }
        else if (argumento == "--dataset") {
            char const* valor = siguiente("--dataset");
            if (!valor)
                return false;
            opciones.conjunto = valor;
        }
        else if (argumento == "--data") {
            char const* valor = siguiente("--data");
            if (!valor)
                return false;
            opciones.archivo = valor;
        }
        else if (argumento == "--query_id" || argumento == "--k" || argumento == "--threads" ||
                 argumento == "--seed") {
            char const* valor = siguiente(argumento.c_str());
            std::size_t numero = 0;
            if (!valor || !leer_numero(valor, numero)) {
                std::cerr << "Valor numérico no válido para " << argumento << ".\n";
                return false;
            }
            if (argumento == "--query_id")
                opciones.consulta_id = numero;
            else if (argumento == "--k")
                opciones.k = numero;
            else if (argumento == "--threads")
                opciones.hilos = numero;
            else if (numero > std::numeric_limits<std::uint32_t>::max()) {
                std::cerr << "--seed excede el rango permitido.\n";
                return false;
            }
            else
                opciones.semilla = static_cast<std::uint32_t>(numero);
        }
        else {
            std::cerr << "Argumento desconocido: " << argumento << ". Usa --help.\n";
            return false;
        }
    }
    if (opciones.conjunto != "sift" && opciones.conjunto != "mnist") {
        std::cerr << "--dataset debe ser sift o mnist.\n";
        return false;
    }
    if (!opciones.k || opciones.hilos > 64) {
        std::cerr << "--k debe ser positivo y --threads debe estar entre 1 y 64 (0 usa el valor automático).\n";
        return false;
    }
    return true;
}

std::vector<std::size_t> elegir_consultas(datos_t const& datos, opciones_t const& opciones) {
    if (opciones.consulta_id != std::numeric_limits<std::size_t>::max())
        return {opciones.consulta_id};
    std::vector<std::size_t> ids(datos.consultas_disponibles);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 generador(opciones.semilla);
    std::shuffle(ids.begin(), ids.end(), generador);
    ids.resize(75);
    return ids;
}

template <typename indice_t>
bool ejecutar_busquedas(indice_t& indice, datos_t const& datos, std::vector<std::size_t> const& ids_consulta,
                        std::size_t k, std::size_t hilos, std::vector<resultado_consulta_t>& resultados) {
    resultados.resize(ids_consulta.size());
#ifdef USEARCH_RFG_ENGINE
    std::vector<typename indice_t::search_result_t> buffers_busqueda(ids_consulta.size());
    for (auto& buffer : buffers_busqueda)
        buffer.matches.reserve(k);
#endif
    executor_stl_t ejecutor(hilos);
    ejecutor.fixed(ids_consulta.size(), [&](std::size_t hilo, std::size_t tarea) {
        resultado_consulta_t& salida = resultados[tarea];
        salida.id = ids_consulta[tarea];
        auto inicio = reloj_t::now();
#ifdef USEARCH_RFG_ENGINE
        auto& hallados = indice.search_into(datos.consultas.data() + salida.id * datos.dimensiones, k,
                                            buffers_busqueda[tarea], hilo);
#else
        auto hallados = indice.search(datos.consultas.data() + salida.id * datos.dimensiones, k, hilo);
#endif
        salida.milisegundos = std::chrono::duration<double, std::milli>(reloj_t::now() - inicio).count();
        if (!hallados) {
            salida.error = hallados.error.what();
            hallados.error.release();
            return;
        }
        if (hallados.size() != k) {
            salida.error = "El índice no devolvió exactamente k vecinos.";
            return;
        }
        salida.ids.reserve(k);
        salida.distancias.reserve(k);
        for (std::size_t i = 0; i < k; ++i) {
            std::size_t id = static_cast<std::size_t>(hallados[i].member.key);
            if (id >= datos.cantidad) {
                salida.error = "El índice devolvió un identificador fuera de rango.";
                return;
            }
            if (std::find(salida.ids.begin(), salida.ids.end(), static_cast<std::uint32_t>(id)) !=
                salida.ids.end()) {
                salida.error = "El índice devolvió vecinos repetidos.";
                return;
            }
            salida.ids.push_back(static_cast<std::uint32_t>(id));
            salida.distancias.push_back(static_cast<f32_t>(hallados[i].distance));
        }
    });
    for (resultado_consulta_t const& resultado : resultados)
        if (!resultado.error.empty()) {
            std::cerr << "Falló la consulta " << resultado.id << ": " << resultado.error << '\n';
            return false;
        }
    return true;
}

double calcular_recall(datos_t const& datos, std::vector<resultado_consulta_t> const& resultados, std::size_t k) {
    std::size_t aciertos = 0;
    for (resultado_consulta_t const& resultado : resultados) {
        std::int32_t const* reales =
            datos.vecinos_reales.data() + resultado.id * datos.vecinos_disponibles;
        for (std::uint32_t id : resultado.ids)
            if (std::find(reales, reales + k, static_cast<std::int32_t>(id)) != reales + k)
                ++aciertos;
    }
    return static_cast<double>(aciertos) / (resultados.size() * k);
}

bool exportar_resultados(opciones_t const& opciones, std::vector<resultado_consulta_t> const& resultados,
                         double tiempo_indizado, double tiempo_promedio, double recall) {
    std::ofstream archivo(ruta_resultados);
    if (!archivo) {
        std::cerr << "No se pudo crear " << ruta_resultados << ".\n";
        return false;
    }
    archivo << "motor=" << motor << "\ndataset=" << opciones.conjunto << "\nk=" << opciones.k
            << "\nconsultas=" << resultados.size() << "\nsemilla=" << opciones.semilla
            << "\ntiempo_indizado_s=" << tiempo_indizado
            << "\ntiempo_promedio_consulta_ms=" << tiempo_promedio << "\nrecall@" << opciones.k << '=' << recall
            << '\n';
    for (resultado_consulta_t const& resultado : resultados) {
        archivo << "\nconsulta_id=" << resultado.id << " tiempo_ms=" << resultado.milisegundos << '\n';
        for (std::size_t i = 0; i < resultado.ids.size(); ++i)
            archivo << i + 1 << ' ' << resultado.ids[i] << ' ' << resultado.distancias[i] << '\n';
    }
    return static_cast<bool>(archivo);
}

} // namespace

int main(int argc, char** argv) {
    opciones_t opciones;
    if (!analizar_argumentos(argc, argv, opciones))
        return 2;
    datos_t datos;
    if (!cargar_datos(opciones, datos))
        return 1;
    if (opciones.k > datos.vecinos_disponibles || opciones.k > datos.cantidad) {
        std::cerr << "k supera la cantidad disponible de vecinos reales o vectores base.\n";
        return 2;
    }
    if (opciones.consulta_id != std::numeric_limits<std::size_t>::max() &&
        opciones.consulta_id >= datos.consultas_disponibles) {
        std::cerr << "query_id está fuera del rango [0, " << datos.consultas_disponibles - 1 << "].\n";
        return 2;
    }
    std::size_t hilos = opciones.hilos;
    if (!hilos)
        hilos = (std::min<std::size_t>)(4, (std::max<std::size_t>)(1, std::thread::hardware_concurrency()));
    std::vector<std::size_t> ids_consulta = elegir_consultas(datos, opciones);
    if (ids_consulta.size() != 1 && ids_consulta.size() != 75) {
        std::cerr << "No hay suficientes consultas para el benchmark de 75 casos.\n";
        return 2;
    }

    metric_punned_t metrica(datos.dimensiones, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    double tiempo_indizado = 0;
    std::vector<resultado_consulta_t> resultados;
#ifdef USEARCH_RFG_ENGINE
    configuracion_rfg_t configuracion;
    configuracion.conectividad = opciones.conjunto == "sift" ? 64 : 12;
    configuracion.candidatos_maximos = 64;
    std::size_t const expansion_objetivo =
        opciones.conjunto == "sift" ? opciones.k * 4 : opciones.k * 2;
    configuracion.expansion_busqueda =
        (std::min)(datos.cantidad, (std::max)(opciones.k, expansion_objetivo));
    configuracion.cantidad_proyecciones = 16;
    configuracion.ventana_proyeccion = 2;
    configuracion.pasadas_refinamiento = 2;
    configuracion.puntos_entrada = opciones.conjunto == "sift" ? 16 : 8;
    configuracion.puntos_respaldo = 4;
    configuracion.alfa = 1.0f;
    auto creado = index_rfg_t::make(metrica, configuracion, index_limits_t{datos.cantidad, hilos});
    if (!creado) {
        std::cerr << "No se pudo crear RFG: " << creado.error.what() << '\n';
        creado.error.release();
        return 1;
    }
    index_rfg_t indice = std::move(creado.index);
    auto inicio_indizado = reloj_t::now();
    for (std::size_t fila = 0; fila < datos.cantidad; ++fila) {
        auto agregado = indice.add(fila, datos.base.data() + fila * datos.dimensiones);
        if (!agregado) {
            std::cerr << "Falló la inserción RFG en " << fila << ": " << agregado.error.what() << '\n';
            agregado.error.release();
            return 1;
        }
    }
    error_t error_construccion = indice.build();
    if (error_construccion) {
        std::cerr << "Falló la construcción RFG: " << error_construccion.what() << '\n';
        error_construccion.release();
        return 1;
    }
    tiempo_indizado = std::chrono::duration<double>(reloj_t::now() - inicio_indizado).count();
#else
    index_dense_config_t configuracion(16, 128, 128);
    index_dense_t indice = index_dense_t::make(metrica, configuracion);
    indice.reserve(index_limits_t{datos.cantidad, hilos});
    executor_stl_t ejecutor(hilos);
    std::vector<std::string> errores_insercion(datos.cantidad);
    auto inicio_indizado = reloj_t::now();
    ejecutor.fixed(datos.cantidad, [&](std::size_t hilo, std::size_t fila) {
        auto agregado = indice.add(fila, datos.base.data() + fila * datos.dimensiones, hilo);
        if (!agregado) {
            errores_insercion[fila] = agregado.error.what();
            agregado.error.release();
        }
    });
    for (std::size_t fila = 0; fila < errores_insercion.size(); ++fila)
        if (!errores_insercion[fila].empty()) {
            std::cerr << "Falló la inserción HNSW en " << fila << ": " << errores_insercion[fila] << '\n';
            return 1;
        }
    tiempo_indizado = std::chrono::duration<double>(reloj_t::now() - inicio_indizado).count();
#endif

    if (!ejecutar_busquedas(indice, datos, ids_consulta, opciones.k, hilos, resultados))
        return 1;
    double suma_milisegundos = 0;
    for (resultado_consulta_t const& resultado : resultados)
        suma_milisegundos += resultado.milisegundos;
    double tiempo_promedio = suma_milisegundos / resultados.size();
    double recall = calcular_recall(datos, resultados, opciones.k);
    if (!exportar_resultados(opciones, resultados, tiempo_indizado, tiempo_promedio, recall))
        return 1;
    std::cout << "Dataset: " << (opciones.conjunto == "mnist" ? "Fashion-MNIST" : "SIFT-1M")
              << " | Motor: " << motor << " | k: " << opciones.k << " | Consultas: " << resultados.size()
              << " | Hilos: " << hilos << '\n'
              << "Tiempo de indizado: " << tiempo_indizado << " s | Tiempo promedio de consulta: "
              << tiempo_promedio << " ms | Recall@" << opciones.k << ": " << recall << '\n'
              << "Resultados: " << ruta_resultados << '\n';
    return 0;
}
