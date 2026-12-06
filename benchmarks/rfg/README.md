# Aplicaciones C++ para comparar HNSW y RFG

Las aplicaciones `usearch_hnsw` y `usearch_rfg` leen directamente los
conjuntos HDF5 del proyecto y ejecutan sus índices sin scripts de preparación.
Se admiten los conjuntos:

- `sift-128-euclidean.hdf5`: SIFT-1M, 1 000 000 vectores de 128 dimensiones.
- `fashion-mnist-784-euclidean.hdf5`: Fashion-MNIST, 60 000 vectores de 784 dimensiones.

Cada archivo debe contener las matrices `train`, `test` y `neighbors` con
distancia euclídea. Los ficheros de datos no se incluyen en el repositorio.
En un clon nuevo, inicializa el submódulo `stringzilla` con
`git clone --recurse-submodules` o `git submodule update --init --recursive`.
En macOS, instala CMake y HDF5 con `brew install cmake hdf5`, descarga los
conjuntos en la raíz y compila:

```sh
curl -L -o sift-128-euclidean.hdf5 https://ann-benchmarks.com/sift-128-euclidean.hdf5
curl -L -o fashion-mnist-784-euclidean.hdf5 https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5
make compilar
```

Sin `--query_id`, cada ejecutable selecciona 75 filas de `test` sin reemplazo,
con semilla 42, y calcula Recall@75 con `neighbors`. Para una consulta puntual,
`--query_id` indica la fila de `test`, no el identificador de un vector de
`train`. `--k` selecciona el número de resultados y `--threads` el paralelismo
de consultas. Cada motor guarda las respuestas en `resultados_hnsw.txt` o
`resultados_rfg.txt` en el directorio desde donde se ejecuta.

RFG es una implementación experimental estática para vectores `f32` con
distancia L2 cuadrada. La calidad y latencia dependen de los datos y de los
parámetros: no se garantiza que supere a HNSW. Los dos ejecutables imprimen
los resultados medidos sin alterar las métricas.
