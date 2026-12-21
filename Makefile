CC = gcc
MPICC = mpicc
CFLAGS = -O3 -std=c99 -Wall -Wextra -Wno-unused-function
all: bin/baseline bin/profile bin/cg_pthread bin/cg_openmp bin/cg_mpi
bin:
	mkdir -p bin
bin/cg_pthread: src/shared.c src/common.h | bin
	$(CC) $(CFLAGS) -DUSE_PTHREAD $< -o $@ -pthread -lm
bin/cg_openmp: src/shared.c src/common.h | bin
	$(CC) $(CFLAGS) $< -o $@ -fopenmp -lm
bin/cg_mpi: src/mpi.c src/common.h src/halo.h | bin
	$(MPICC) $(CFLAGS) $< -o $@ -lm
clean:
	rm -rf bin
.PHONY: all clean
bin/baseline: src/baseline.c src/common.h | bin
	$(MPICC) $(CFLAGS) $< -o $@ -lm
bin/profile: src/mpi_profile.c src/common.h | bin
	$(MPICC) $(CFLAGS) $< -o $@ -lm
