Project Description

This project implements the Smith-Waterman algorithm using parallel programming. It uses MPI, OpenMP, and CUDA to perform calculations using the CPU and GPU.

Project Files

wavefront.cpp

Contains the main C++ code and the implementation of the Smith-Waterman algorithm.

gpu.h

Contains GPU-related declarations and functions used for CUDA processing.

Makefile

Contains commands used to compile the project and clean old compiled files.

run_all.sh

Runs the project experiments automatically and saves the results.

plot.py

Reads the experiment results and creates graphs.

README.md

Explains the project and describes what each file does.

Results Folder

The results folder stores the data collected during the experiments. It contains two folders: logs and plots.

Logs folder

Contains the numerical results and information collected during the experiments.

hardware.txt – Contains information about the computer hardware.

memory.txt – Contains memory test results.

pingpong.csv – Contains MPI communication test results.

runs.csv – Contains the experiment results.

Plots folder

Contains graphs created using plot.py.

1_openmp_speedup.png – Shows OpenMP performance.

1b_openmp_tile.png – Shows the effect of different tile sizes.

2_pingpong.png – Shows MPI communication performance.

3_model.png – Shows the performance model.

4_mpi_scaling.png – Shows MPI performance with different numbers of processes.

Technologies Used

The project uses C++, MPI, OpenMP, CUDA, Python, and Bash. These technologies help run parallel calculations, perform experiments, collect results, and create graphs.


This project shows how parallel programming can be used with CPU and GPU to improve the performance of the Smith-Waterman algorithm.
