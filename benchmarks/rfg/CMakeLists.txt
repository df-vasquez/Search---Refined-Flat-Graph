cmake_minimum_required(VERSION 3.16)
project(usearch_rfg_apps LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(USEARCH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_package(HDF5 REQUIRED COMPONENTS C)
find_package(Threads REQUIRED)

function(configurar_aplicacion nombre)
    target_include_directories(${nombre} PRIVATE
        "${USEARCH_ROOT}/include"
        "${USEARCH_ROOT}/stringzilla/include"
        ${HDF5_INCLUDE_DIRS}
    )
    target_compile_definitions(${nombre} PRIVATE USEARCH_USE_OPENMP=0 USEARCH_USE_NUMKONG=0)
    target_compile_options(${nombre} PRIVATE -O3 -Wall -Wextra -Wpedantic -Wno-unused-parameter)
    target_link_libraries(${nombre} PRIVATE ${HDF5_LIBRARIES} Threads::Threads)
endfunction()

add_executable(usearch_hnsw aplicacion_ann.cpp)
configurar_aplicacion(usearch_hnsw)

add_executable(usearch_rfg aplicacion_ann.cpp)
target_compile_definitions(usearch_rfg PRIVATE USEARCH_RFG_ENGINE=1)
configurar_aplicacion(usearch_rfg)

add_executable(test_rfg test_rfg.cpp)
target_include_directories(test_rfg PRIVATE
    "${USEARCH_ROOT}/include"
    "${USEARCH_ROOT}/stringzilla/include"
)
target_compile_definitions(test_rfg PRIVATE USEARCH_USE_OPENMP=0 USEARCH_USE_NUMKONG=0)
target_compile_options(test_rfg PRIVATE -O2 -Wall -Wextra -Wpedantic -Wno-unused-parameter)
target_link_libraries(test_rfg PRIVATE Threads::Threads)

enable_testing()
add_test(NAME test_rfg COMMAND test_rfg)
