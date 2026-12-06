BUILD_DIR ?= build_rfg_apps
PARALELO ?= 4

.PHONY: ayuda compilar probar benchmark-sift benchmark-mnist consulta-sift consulta-mnist limpiar

ayuda:
	@printf '%s\n' \
		'RFG y USearch (HNSW)' \
		'  make compilar                         Compila ambos ejecutables C++' \
		'  make probar                           Ejecuta la prueba unitaria de RFG' \
		'  make benchmark-sift                   Ejecuta 75 consultas en SIFT-1M' \
		'  make benchmark-mnist                  Ejecuta 75 consultas en Fashion-MNIST' \
		'  make consulta-sift QUERY_ID=42 K=75   Consulta un caso en SIFT-1M' \
		'  make consulta-mnist QUERY_ID=42 K=75  Consulta un caso en Fashion-MNIST' \
		'  make limpiar                           Limpia los productos de compilación'

compilar:
	cmake -S benchmarks/rfg -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD_DIR) --target usearch_hnsw usearch_rfg test_rfg --parallel $(PARALELO)

probar: compilar
	ctest --test-dir $(BUILD_DIR) -R '^test_rfg$$' --output-on-failure

benchmark-sift: compilar
	./$(BUILD_DIR)/usearch_hnsw --dataset sift --threads $(PARALELO)
	./$(BUILD_DIR)/usearch_rfg --dataset sift --threads $(PARALELO)

benchmark-mnist: compilar
	./$(BUILD_DIR)/usearch_hnsw --dataset mnist --threads $(PARALELO)
	./$(BUILD_DIR)/usearch_rfg --dataset mnist --threads $(PARALELO)

consulta-sift: compilar
	./$(BUILD_DIR)/usearch_hnsw --dataset sift --query_id $(QUERY_ID) --k $(K) --threads $(PARALELO)
	./$(BUILD_DIR)/usearch_rfg --dataset sift --query_id $(QUERY_ID) --k $(K) --threads $(PARALELO)

consulta-mnist: compilar
	./$(BUILD_DIR)/usearch_hnsw --dataset mnist --query_id $(QUERY_ID) --k $(K) --threads $(PARALELO)
	./$(BUILD_DIR)/usearch_rfg --dataset mnist --query_id $(QUERY_ID) --k $(K) --threads $(PARALELO)

limpiar:
	cmake --build $(BUILD_DIR) --target clean
