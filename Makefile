# This Makefile contains commands to compile the project using MPI, OpenMP, and CUDA.
# It also provides commands to clean old compiled files.

# make       -> CPU program
# make cuda  -> GPU program (needs an NVIDIA GPU and nvcc)

all: wavefront_app

wavefront_app: wavefront.cpp
	mpicxx -O3 -march=native -fopenmp -Wall -DOMPI_SKIP_MPICXX wavefront.cpp -o wavefront_app

cuda: wavefront_app_gpu

wavefront_app_gpu: wavefront.cpp gpu.h
	nvcc -x cu -O3 -Xcompiler -fopenmp wavefront.cpp -o wavefront_app_gpu -lgomp

test: wavefront_app
	bash run_all.sh test

clean:
	rm -f wavefront_app wavefront_app_gpu

