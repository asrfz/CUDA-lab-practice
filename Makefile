NVCC ?= nvcc
CUDA_ARCH ?= native
NVCCFLAGS ?= -O3 -std=c++17

all: matmul

matmul: src/matmul.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(CUDA_ARCH) $< -lcublas -o $@

bench: matmul
	./scripts/run_benchmarks.sh

profile: matmul
	./scripts/profile.sh

clean:
	rm -f matmul
	rm -f results/*.csv results/*.ncu-rep

.PHONY: all bench profile clean
